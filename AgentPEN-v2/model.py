"""AgentPEN reconstruction. See README for interpretation of attention and equation 7."""

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    length: int = 5
    text_dim: int = 1024
    width: int = 128
    heads: int = 4
    encoder: int = 150
    latent: int = 150
    decoder: int = 50
    residual: bool = True
    history_posterior: bool = True
    final_prior: bool = True

    def __post_init__(self):
        if self.length < 2 or self.heads < 1 or self.width % self.heads:
            raise ValueError("Need length >= 2 and heads dividing the model width")


class InformationFusion(nn.Module):
    """Price queries, frozen text features as keys and values (eqs. 2–4)."""

    def __init__(self, c):
        super().__init__()
        self.price = nn.Linear(3, c.width)
        self.text = nn.Linear(c.text_dim, c.width)
        self.attention = nn.MultiheadAttention(c.width, c.heads, batch_first=True)
        self.residual = c.residual
        self.text_norm = nn.LayerNorm(c.width)
        self.context_norm = nn.LayerNorm(c.width)
        self.register_buffer("center", torch.zeros(3))
        self.register_buffer("scale", torch.ones(3))

    @torch.no_grad()
    def fit(self, training_prices, valid):
        x = training_prices[valid]
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-6))

    def forward(self, price, news, mask, valid):
        if mask.shape != news.shape[:2] or mask.ndim != 2 or mask.shape[1] == 0:
            raise ValueError("Expected at least one padded news slot and a [batch,K] mask")
        mask = mask.bool()
        p = self.price(((price - self.center) / self.scale).masked_fill(~valid[..., None], 0))
        text = self.text_norm(self.text(news.masked_fill(~mask[..., None], 0)))
        # Prevent softmax(-inf,...,-inf). Empty rows fall back to price features.
        empty = ~mask.any(1)
        pad = ~mask
        pad[:, 0] &= ~empty
        context, weights = self.attention(
            p, text, text, key_padding_mask=pad, need_weights=True, average_attn_weights=True
        )
        if self.residual:
            context = context + p
        fused = self.context_norm(torch.where(empty[:, None, None], p, context))
        return fused.masked_fill(~valid[..., None], 0), weights.masked_fill(~mask[:, None, :], 0)


class Gaussian(nn.Module):
    """Diagonal Gaussian. The two affine maps are independent."""

    def __init__(self, size, dim):
        super().__init__()
        self.hidden = nn.Linear(size, dim)
        self.mu = nn.Linear(dim, dim)
        self.logvar = nn.Linear(dim, dim)

    def forward(self, inputs):
        h = self.hidden(inputs).tanh()
        return self.mu(h), self.logvar(h).clamp(-15.0, 12.0)


def draw(params, sample):
    mean, logvar = params
    if sample:
        return mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
    return mean


def gaussian_kl(q, p):
    """KL(q||p), summed over latent dimensions, per example."""
    qm, ql = q
    pm, pl = p
    return 0.5 * (pl - ql + torch.exp(ql - pl) + (qm - pm).square() * torch.exp(-pl) - 1).sum(-1)


class DeepRecurrentGeneration(nn.Module):
    """Conditional recurrent VAE with the zh recurrence from StockNet/PEN."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.encoder = nn.GRU(c.width, c.encoder, batch_first=True)
        size = c.latent + c.width + c.encoder
        self.prior = Gaussian(size, c.latent)
        self.posterior = Gaussian(size + 2, c.latent)
        self.decode = nn.Linear(c.width + c.encoder + 2 * c.latent, c.decoder)
        self.aux = nn.Linear(c.decoder, 2)

    def forward(self, fused, history, target, sample, valid):
        batch, length, _ = fused.shape
        h, _ = self.encoder(fused)
        prev = fused.new_zeros(batch, self.c.latent)
        if sample:
            prev = torch.randn_like(prev)
        states, divergences = [], []
        for t in range(length):
            x = torch.cat((prev, fused[:, t], h[:, t]), -1)
            prior = self.prior(x)
            zp = draw(prior, sample)
            # Historical y_t is observed at the forecast origin T. y_T is
            # strictly training-only, and only conditions the final posterior.
            observed = history[:, t] if t < length - 1 else target
            if self.c.final_prior and t == length - 1:
                # Eq. 7 variant: set q_T=p_T, so KL_T=0 even in training.
                zq = zp
                if target is not None:
                    divergences.append(zp.new_zeros(batch))
            elif observed is None or (target is None and not self.c.history_posterior):
                zq = zp
            else:
                onehot = F.one_hot(observed.long(), 2).to(fused.dtype)
                post = self.posterior(torch.cat((x, onehot), -1))
                zq = draw(post, sample)
                if target is not None:
                    divergences.append(gaussian_kl(post, prior))
            # Eq. 12 specifies both z's for history. The final decoder shares
            # the weights and at inference uses the prior in both slots.
            state = self.decode(torch.cat((fused[:, t], h[:, t], zp, zq), -1)).tanh()
            states.append(state)
            prev = torch.where(valid[:, t, None], zq, prev)
        states = torch.stack(states, 1)
        kl = torch.stack(divergences, 1) if divergences else None
        return states, self.aux(states[:, :-1]), kl


class TemporalAttention(nn.Module):
    """Information/dependency scores and weighted movement probabilities, eqs. 13–14."""

    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.w = nn.Linear(dim, 1, bias=False)
        self.final = nn.Linear(dim + 2, 2)

    def forward(self, states, aux, valid):
        past, last = states[:, :-1], states[:, -1]
        q = (self.q(past).tanh() * last[:, None]).sum(-1)
        k = self.w(self.k(past).tanh()).squeeze(-1)
        weights = (q * k).masked_fill(~valid[:, :-1], -torch.inf).softmax(1)
        context = (weights[..., None] * aux.softmax(-1)).sum(1)
        return self.final(torch.cat((context, last), 1)), weights


class AgentPEN(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        self.fusion = InformationFusion(self.config)
        self.drg = DeepRecurrentGeneration(self.config)
        self.tap = TemporalAttention(self.config.decoder)

    def forward(self, price, news, mask, *, valid=None, target=None, sample=None):
        """price[b,L,3], news[b,K,1024], mask[b,K]. Never pass target in eval."""
        c = self.config
        if price.ndim != 3 or price.shape[1:] != (c.length, 3):
            raise ValueError("Incorrect price shape")
        if news.ndim != 3 or news.shape[0] != len(price) or news.shape[-1] != c.text_dim:
            raise ValueError("Incorrect text shape")
        if target is not None and (not self.training or target.shape != (len(price),)):
            raise ValueError("Only training accepts a target of shape [batch]")
        if valid is None:
            valid = torch.ones_like(price[:, :, 0], dtype=torch.bool)
        if valid.shape != price.shape[:2] or not valid[:, -2:].all():
            raise ValueError("Need at least two valid days ending at T")
        history = (price[:, 1:, 0] > 0).long()
        fused, att = self.fusion(price, news, mask, valid)
        states, aux, kl = self.drg(
            fused, history, target, self.training if sample is None else sample, valid
        )
        logits, time = self.tap(states, aux, valid)
        return dict(
            logits=logits,
            aux_logits=aux,
            kl=kl,
            history=history,
            time_attention=time,
            news_attention=att,
        )

    @torch.no_grad()
    def predict(self, price, news, mask, draws=0, *, valid=None):
        """Deterministic conditional means by default, or MC probability averages."""
        if self.training or draws < 0:
            raise ValueError("Call model.eval() and use draws >= 0")
        values = []
        for _ in range(max(1, draws)):
            out = self(price, news, mask, valid=valid, sample=draws > 0)
            values.append(
                (out["logits"].softmax(-1), out["time_attention"], out["news_attention"])
            )
        return tuple(torch.stack(xs).mean(0) for xs in zip(*values))


def objective(out, target, step, aux_weight=0.005, kl_rate=0.005):
    """Negative weighted ELBO, eqs. 18–19. Anneal per optimizer step."""
    if out["kl"] is None:
        raise ValueError("Training requires the full posterior")
    if step < 0 or kl_rate < 0 or aux_weight < 0:
        raise ValueError("Invalid weight or optimizer step")
    beta = min(1.0, step * kl_rate)
    daily = F.cross_entropy(out["aux_logits"].transpose(1, 2), out["history"], reduction="none")
    main = F.cross_entropy(out["logits"], target.long(), reduction="none")
    nll = torch.cat((daily, main[:, None]), 1)
    weights = torch.cat((aux_weight * out["time_attention"], torch.ones_like(main[:, None])), 1)
    loss = ((nll + beta * out["kl"]) * weights).mean()
    return loss, dict(beta=beta, main_ce=main.mean().detach(), kl=out["kl"].mean().detach())
