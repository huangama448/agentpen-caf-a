"""骨干文本利用增强对照（StockNet 样本，只看验证集，测试集不计算）。

配置（全部：价格按训练集标准化、按验证 AUC 选模、类别权重、原有逐日辅助任务 0.5）：
  S0 原骨干（仅价格标准化，作参照）
  S1 修尺度：价格/文本投影后各自 LayerNorm，日期嵌入小初始化（std 0.02）
  S2 S1 + 标题级辅助任务：每条标题仅用文本表示预测其所属历史交易日涨跌（只用 auxiliary_mask=1 的步）
  S3 S1 + 每条标题的零样本情绪 P0（p_up − p_down）作为额外文本特征
  S4 S1 + 辅助任务 + P0
每个配置另跑"文本置空"版本（GTE 与 P0 同时置零）。另在同一模型上做"打乱标题"评估：验证集内把窗口新闻整体随机换给其他样本。
文本依赖度 = 验证 AUC(完整) − 验证 AUC(置空)；打乱下降 = 验证 AUC(完整) − 验证 AUC(打乱)。
"""
import sys, json, time
sys.path.insert(0, "code")
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from models.backbone import AgentPENLite
from models.daily_auxiliary import DailyDirectionAuxiliary

EMB, IDX, CX, OUT = sys.argv[1:5]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
s = pd.read_parquet("a/artifacts_stocknet_v1/US/samples.parquet")
emb = np.load(EMB, mmap_mode="r")
idx = pd.read_parquet(IDX) if IDX.endswith("parquet") else pd.read_csv(IDX)
row = dict(zip(idx.hid, idx["row"] if "row" in idx else range(len(idx))))
cx = pd.read_parquet(CX, columns=["hid", "p0_up", "p0_down"])
sent = dict(zip(cx.hid, cx.p0_up - cx.p0_down))

H = np.stack(s.hids.map(lambda h: np.array([row.get(x, -1) if x else -1 for x in h])).values)
M = np.stack(s["mask"].values).astype(bool) & (H >= 0)
SE = np.stack(s.hids.map(lambda h: np.array([sent.get(x, 0.0) if x else 0.0 for x in h], np.float32)).values)
used = np.unique(H[M]); remap = {r: i for i, r in enumerate(used)}
E = torch.tensor(np.asarray(emb[used], dtype=np.float32))
Hi = np.where(M, np.vectorize(lambda r: remap.get(r, 0))(H), 0)
P = np.stack(s.price_feat.map(lambda v: np.asarray(v, np.float32)).values).reshape(-1, 5, 3)
TM = np.stack(s.time_mask.values).astype(bool)
AY = np.stack(s.auxiliary_y.values).astype(np.int64); AM = np.stack(s.auxiliary_mask.values).astype(bool)
D = np.stack(s.day_idx.values).astype(np.int64); Y = s.y.values.astype(np.int64)
sp = {k: np.where(s.split.values == k)[0] for k in ("train", "val")}
mu = P[sp["train"]][TM[sp["train"]]].mean(0); sd = P[sp["train"]][TM[sp["train"]]].std(0)
# 标题级辅助目标：标题所属步 d 的历史涨跌，仅当该步 auxiliary_mask=1
HY = np.take_along_axis(AY, D, 1); HM = M & np.take_along_axis(AM, D, 1)
print("样本", len(s), "标题级辅助目标覆盖比例", round(HM.sum() / M.sum(), 3), flush=True)

T = lambda a, dt=None: torch.tensor(a, dtype=dt) if dt else torch.tensor(a)
data = dict(P=T(P), H=T(Hi), M=T(M), D=T(D), TM=T(TM), AY=T(AY), AM=T(AM), Y=T(Y), SE=T(SE), HY=T(HY), HM=T(HM))
data = {k: v.to(dev) for k, v in data.items()}; E = E.to(dev)
mu_t, sd_t = T(mu).to(dev), T(sd).to(dev)


class Backbone(AgentPENLite):
    def __init__(self, ln=False, use_sent=False):
        super().__init__()
        self.ln, self.use_sent = ln, use_sent
        if ln:
            self.price_norm = nn.LayerNorm(self.hidden_dim); self.text_norm = nn.LayerNorm(self.hidden_dim)
            nn.init.normal_(self.day_embedding.weight, std=0.02)
        if use_sent:
            self.sent_projection = nn.Linear(1, self.hidden_dim)
        self.head_text = nn.Linear(self.hidden_dim, 2)
        self.sent = None; self.text_rep = None

    def encode_inputs(self, price, embeddings, day_idx, mask):
        valid = mask.bool()
        e = embeddings.masked_fill(~valid.unsqueeze(-1), 0)
        days = day_idx.long().masked_fill(~valid, 0)
        pe = self.price_projection(price.float())
        te = self.text_projection(e.float())
        if self.use_sent:
            te = te + self.sent_projection(self.sent.unsqueeze(-1))
        if self.ln:
            pe = self.price_norm(pe); te = self.text_norm(te)
        self.text_rep = te
        return pe, te + self.day_embedding(days), valid


def run(seed, ln=False, use_sent=False, head_aux=0.0, zero_text=False, epochs=60, patience=10):
    torch.manual_seed(seed); np.random.seed(seed)
    base = Backbone(ln, use_sent); model = DailyDirectionAuxiliary(base).to(dev)

    def fwd(ix, perm=None):
        hx = ix if perm is None else perm
        p = ((data["P"][ix] - mu_t) / sd_t).masked_fill(~data["TM"][ix].unsqueeze(-1), 0)
        e = E[data["H"][hx]]; se = data["SE"][hx]
        if zero_text:
            e = torch.zeros_like(e); se = torch.zeros_like(se)
        base.sent = se
        out = model(price=p, embeddings=e, day_idx=data["D"][hx], mask=data["M"][hx].long(), time_mask=data["TM"][ix])
        return out, p

    ytr = Y[sp["train"]]; cnt = np.bincount(ytr); w = (1 / cnt) / (1 / cnt).mean()
    crit = nn.CrossEntropyLoss(weight=T(w, torch.float32).to(dev))
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    def predict(shuffle=False):
        model.eval(); out = []; hv = []; hy = []
        ix_all = sp["val"]
        perm_all = np.random.default_rng(123).permutation(ix_all) if shuffle else None
        with torch.no_grad():
            for i in range(0, len(ix_all), 2048):
                ix = T(ix_all[i:i + 2048]).to(dev)
                pm = None if perm_all is None else T(perm_all[i:i + 2048]).to(dev)
                lg, _ = fwd(ix, pm); out.append(torch.softmax(lg, -1)[:, 1].cpu())
                if not shuffle:
                    hm = data["HM"][ix]
                    hv.append(torch.softmax(base.head_text(base.text_rep), -1)[..., 1][hm].cpu()); hy.append(data["HY"][ix][hm].cpu())
        pv = torch.cat(out).numpy()
        hauc = roc_auc_score(torch.cat(hy).numpy(), torch.cat(hv).numpy()) if hv else np.nan
        return pv, hauc

    best, bad, hist = -1e9, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = sp["train"][torch.randperm(len(sp["train"]), generator=g).numpy()]
        for i in range(0, len(perm), 512):
            ix = T(perm[i:i + 512]).to(dev)
            logits, p = fwd(ix)
            loss = crit(logits, data["Y"][ix]) + 0.5 * model.auxiliary_loss(p, auxiliary_y=data["AY"][ix], auxiliary_mask=data["AM"][ix])
            if head_aux:
                hm = data["HM"][ix]
                if hm.any():
                    loss = loss + head_aux * F.cross_entropy(base.head_text(base.text_rep)[hm], data["HY"][ix][hm])
            opt.zero_grad(); loss.backward(); opt.step()
        pv, _ = predict(); score = roc_auc_score(Y[sp["val"]], pv); hist.append(score)
        if score > best:
            best, bad, best_ep = score, 0, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    pv, hauc = predict(); ps, _ = predict(shuffle=True); yv = Y[sp["val"]]
    return dict(seed=seed, best_ep=best_ep, val_auc=roc_auc_score(yv, pv), val_auc_shuffle=roc_auc_score(yv, ps),
                head_auc=hauc, p_sd=float(pv.std()), up_pred=float((pv > .5).mean()), hist=hist)


CONF = {
    "S0 原骨干（价格标准化）": dict(),
    "S1 修尺度": dict(ln=True),
    "S2 S1+标题级辅助": dict(ln=True, head_aux=0.5),
    "S3 S1+P0 情绪特征": dict(ln=True, use_sent=True),
    "S4 S1+辅助+P0": dict(ln=True, head_aux=0.5, use_sent=True),
}
res = {}
for name, kw in CONF.items():
    for zt in (False, True):
        t0 = time.time(); r = [run(sd, zero_text=zt, **kw) for sd in (0, 1, 2)]
        key = name + (" ·文本置空" if zt else ""); res[key] = r; df = pd.DataFrame(r)
        print(f"{key:24s} 验证AUC {df.val_auc.mean():.4f}±{df.val_auc.std():.4f} 打乱后 {df.val_auc_shuffle.mean():.4f} "
              f"标题辅助AUC {df.head_auc.mean():.4f} p_sd {df.p_sd.mean():.4f} 预测涨 {df.up_pred.mean():.2f} "
              f"轮次 {list(df.best_ep)} {time.time()-t0:.0f}s", flush=True)
json.dump(res, open(OUT, "w"), indent=1, default=float, ensure_ascii=False)
