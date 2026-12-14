"""骨干排查对照实验：复用 A/C 的 AgentPENLite 与辅助头，只改输入尺度、选模方式和类别权重。

用法：python harness.py <embedding.npy> <hid_index.parquet|csv> <输出json>
"""
import sys, json, time
sys.path.insert(0, "code")
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import roc_auc_score, matthews_corrcoef
from models.backbone import AgentPENLite
from models.daily_auxiliary import DailyDirectionAuxiliary

EMB, IDX, OUT = sys.argv[1:4]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
s = pd.read_parquet("a/artifacts_stocknet_v1/US/samples.parquet")
emb = np.load(EMB, mmap_mode="r")
idx = pd.read_parquet(IDX) if IDX.endswith("parquet") else pd.read_csv(IDX)
row = dict(zip(idx.hid, idx["row"] if "row" in idx else range(len(idx))))

H = np.stack(s.hids.map(lambda h: np.array([row.get(x, -1) if x else -1 for x in h])).values)
M = np.stack(s["mask"].values).astype(bool) & (H >= 0)
used = np.unique(H[M]); remap = {r: i for i, r in enumerate(used)}
E = torch.tensor(np.asarray(emb[used], dtype=np.float32))
Hi = np.where(M, np.vectorize(lambda r: remap.get(r, 0))(H), 0)
P = np.stack(s.price_feat.map(lambda v: np.asarray(v, np.float32)).values).reshape(-1, 5, 3)
TM = np.stack(s.time_mask.values).astype(bool)
AY = np.stack(s.auxiliary_y.values).astype(np.int64); AM = np.stack(s.auxiliary_mask.values).astype(bool)
D = np.stack(s.day_idx.values).astype(np.int64); Y = s.y.values.astype(np.int64)
sp = {k: np.where(s.split.values == k)[0] for k in ("train", "val", "test")}
mu = P[sp["train"]][TM[sp["train"]]].mean(0); sd = P[sp["train"]][TM[sp["train"]]].std(0)

T = lambda a, dt=None: torch.tensor(a, dtype=dt) if dt else torch.tensor(a)
data = dict(P=T(P), H=T(Hi), M=T(M), D=T(D), TM=T(TM), AY=T(AY), AM=T(AM), Y=T(Y))
data = {k: v.to(dev) for k, v in data.items()}; E = E.to(dev)


def run(seed, std_price=False, scale_text=1.0, day_init=None, lr=1e-4, select="mcc", weights=True,
        zero_text=False, aux=0.5, epochs=60, patience=10):
    torch.manual_seed(seed); np.random.seed(seed)
    base = AgentPENLite()
    if day_init is not None:
        nn.init.normal_(base.day_embedding.weight, std=day_init)
    model = (DailyDirectionAuxiliary(base) if aux else base).to(dev)
    pm, ps = T(mu).to(dev), T(sd).to(dev)

    def fwd(ix, train):
        p = data["P"][ix]; tm = data["TM"][ix]
        if std_price:
            p = ((p - pm) / ps).masked_fill(~tm.unsqueeze(-1), 0)
        e = E[data["H"][ix]] * scale_text
        if zero_text:
            e = torch.zeros_like(e)
        return model(price=p, embeddings=e, day_idx=data["D"][ix], mask=data["M"][ix].long(), time_mask=tm), p

    ytr = Y[sp["train"]]; cnt = np.bincount(ytr); w = (1 / cnt) / (1 / cnt).mean()
    crit = nn.CrossEntropyLoss(weight=T(w, torch.float32).to(dev) if weights else None)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    def predict(k):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(sp[k]), 2048):
                ix = T(sp[k][i:i + 2048]).to(dev)
                out.append(torch.softmax(fwd(ix, False)[0], -1)[:, 1].cpu())
        return torch.cat(out).numpy()

    best, best_state, bad, hist = -1e9, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = sp["train"][torch.randperm(len(sp["train"]), generator=g).numpy()]
        for i in range(0, len(perm), 512):
            ix = T(perm[i:i + 512]).to(dev)
            logits, p = fwd(ix, True)
            loss = crit(logits, data["Y"][ix])
            if aux:
                loss = loss + aux * model.auxiliary_loss(p, auxiliary_y=data["AY"][ix], auxiliary_mask=data["AM"][ix])
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict("val"); yv = Y[sp["val"]]
        score = {"mcc": matthews_corrcoef(yv, pv > .5), "auc": roc_auc_score(yv, pv),
                 "loss": -float(np.mean(-(yv * np.log(pv + 1e-9) + (1 - yv) * np.log(1 - pv + 1e-9))))}[select]
        hist.append(score)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; best_ep = ep
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    pv, pt = predict("val"), predict("test"); yv, yt = Y[sp["val"]], Y[sp["test"]]
    thr = float(np.quantile(pv, 1 - Y[sp["train"]].mean()))  # 按训练集上涨比例定阈值（只用训练+验证信息）
    return dict(seed=seed, best_ep=best_ep, val_auc=roc_auc_score(yv, pv), test_auc=roc_auc_score(yt, pt),
                p_sd=float(pt.std()), test_up_pred=float((pt > .5).mean()),
                test_mcc=matthews_corrcoef(yt, pt > .5), test_acc=float(np.mean((pt > .5) == yt)),
                test_mcc_thr=matthews_corrcoef(yt, pt > thr), test_up_thr=float((pt > thr).mean()),
                test_acc_thr=float(np.mean((pt > thr) == yt)))


CONF = {
    "E0 原配置": {},
    "E1 价格标准化": dict(std_price=True),
    "E2 价格+文本尺度修正": dict(std_price=True, scale_text=32.0, day_init=0.02),
    "E3 E2+按验证AUC选模": dict(std_price=True, scale_text=32.0, day_init=0.02, select="auc"),
    "E4 E3+不加类别权重": dict(std_price=True, scale_text=32.0, day_init=0.02, select="auc", weights=False),
    "E5 E3但文本置零": dict(std_price=True, scale_text=32.0, day_init=0.02, select="auc", zero_text=True),
    "E6 E3+lr3e-4": dict(std_price=True, scale_text=32.0, day_init=0.02, select="auc", lr=3e-4),
}
res = {}
for name, kw in CONF.items():
    t0 = time.time(); r = [run(sd, **kw) for sd in (0, 1, 2)]
    res[name] = r; df = pd.DataFrame(r)
    print(f"{name:16s} valAUC {df.val_auc.mean():.4f} testAUC {df.test_auc.mean():.4f} p_sd {df.p_sd.mean():.4f} "
          f"预测涨@0.5 {df.test_up_pred.mean():.2f} MCC@0.5 {df.test_mcc.mean():+.4f} ACC {df.test_acc.mean():.4f} | "
          f"阈值校准后 涨 {df.test_up_thr.mean():.2f} MCC {df.test_mcc_thr.mean():+.4f} ACC {df.test_acc_thr.mean():.4f} "
          f"| 轮次 {list(df.best_ep)} {time.time()-t0:.0f}s", flush=True)
json.dump(res, open(OUT, "w"), indent=1, default=float, ensure_ascii=False)
