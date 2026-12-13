"""Replay A on validation, verify accelerated loading and measure sensitivity."""
from eval.train import *
from data.c_dataset import cached_loaders

def main():
    out = Path("results/C7")
    evidence = Path("artifacts/stage2/tuning_evidence/results")
    summary = {}
    for f in evidence.glob("*/val_predictions.csv"):
        frame = pd.read_csv(f)
        metrics = binary_metrics(frame.y, frame[["p_down", "p_up"]].values)
        saved = json.loads((f.parent/"metrics.json").read_text())["splits"]["val"]
        assert all(metrics[k] == saved[k] for k in metrics)
        summary[f.parent.name] = metrics
    assert len(summary) == 5
    folder = next(evidence.glob("*aux_tune_lr0.0001_s0"))
    cfg = json.loads((folder/"config.json").read_text())
    seed_everything(0)
    model = DailyDirectionAuxiliary(model_for(cfg))
    model.load_state_dict(torch.load(folder/"best.pt", map_location="cpu", weights_only=True)["model"])
    model.cuda().eval()
    store = MarketData(Path("artifacts/US"),"samples.parquet",use_news=True,use_complexity=True,
                       complexity_file="../../results/RANDOM_C/US/complexity.parquet")
    train,val = cached_loaders(store,"cuda",512,torch.Generator().manual_seed(0))
    for split, loader in [("train",train),("val",val)]:
        ref = DataLoader(store.split(split),batch_size=512,shuffle=split=="train",
                         generator=torch.Generator().manual_seed(0))
        a,b = next(iter(ref)), next(iter(loader))
        for key in a:
            if torch.is_tensor(a[key]):
                assert torch.equal(a[key],b[key].cpu()),key
            else:
                assert a[key] == b[key],key
    df = pd.read_csv(folder/"val_predictions.csv")
    assert df.sid.tolist()==store.samples.query("split=='val'").sid.tolist()
    batches = list(val)
    features = {k:torch.cat([b[k] for b in batches]) for k in ("price","embeddings","mask","day_idx")}
    y = torch.cat([b["y"] for b in batches]).numpy()
    assert np.array_equal(y,df.y)
    summary["val_up"]=float(y.mean())
    with torch.inference_mode():
        for mode in ("original","price","news","text_only"):
            for seed in range(1 if mode=="original" else 3):
                x = features.copy()
                rng = np.random.default_rng(seed)
                idx = rng.permutation(len(y))
                if mode=="price":
                    x["price"]=features["price"][idx]
                if mode=="news":
                    for key in ("embeddings","mask","day_idx"):
                        x[key]=features[key][idx]
                if mode=="text_only":
                    mask=x["mask"]
                    values=x["embeddings"][mask]
                    x["embeddings"]=x["embeddings"].clone()
                    x["embeddings"][mask]=values[rng.permutation(len(values))]
                p = torch.cat([model(**{k:v[i:i+512] for k,v in x.items()}).softmax(-1)
                               for i in range(0,len(y),512)]).cpu().numpy()
                summary[f"{mode}_{seed}"]=binary_metrics(y,p)
                if mode=="original":
                    summary["max_probability_difference"]=float(abs(p[:,1]-df.p_up).max())
                    summary["changed_predictions"]=int((p.argmax(1)!=df.prediction).sum())
                print(mode,seed,summary[f"{mode}_{seed}"]["mcc"],flush=True)
    write_json(out/"replay.json",summary)

if __name__=="__main__":
    main()
