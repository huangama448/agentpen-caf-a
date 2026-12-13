"""Local-only queue. US B2 serves both as full-text control and main baseline."""
from pathlib import Path
import gc,json,sys
from eval.train import run,torch,MarketData,pd,np,write_json,fingerprint,DEFAULTS
from data.contracts import validate_complexity,COLUMNS_C,Q1_COLUMNS

root=Path("results/C_local")
root.mkdir(exist_ok=True,parents=True)
cfg=json.loads(Path("results/AutoDL_C/inputs/A_config.json").read_text(encoding="utf-8-sig"))
for seed in range(3):
    prior=json.loads(Path(f"results/C7/US/B2_{seed}/config.json").read_text())
    for k in DEFAULTS:
        if k not in ("output_root","seed","complexity_file"):
            assert prior[k]==cfg[k],k
print("Matched A auxiliary config and C7",torch.cuda.get_device_name(),flush=True)
write_json(root/"frozen.json",cfg)
for market in ("US","CN"):
    d=Path("artifacts")/market
    dest=root/market
    dest.mkdir(exist_ok=True)
    names=(["B1","Zero","B2"] if market=="US" else ["B2"])+["B6","B7","CAF","A6","A7"]
    if all((dest/f"{name}_{s}/metrics.json").exists() for name in names for s in range(3)):continue
    print("Loading",market,flush=True)
    store=MarketData(d,"samples.parquet",use_news=True)
    if market=="CN":
        keep=np.flatnonzero(store.samples.split.ne("test").values)
        store.samples=store.samples.iloc[keep].reset_index(drop=True)
        for attr in ("price","slots","day_idx","mask","labels"):
            setattr(store,attr,getattr(store,attr)[keep])
        assert len(store.split("val"))==28447 and len(store.split("train"))==188685
    groups=[(names[:-5],"complexity.parquet"),(names[-5:-1],"complexity.parquet"),(["A7"],"complexity_rho0.parquet")]
    for group,file in groups:
        if group[0] in ("B6","A7"):
            frame=pd.read_parquet(d/file)
            validate_complexity(frame,store.headlines,file.startswith("complexity_rho0"))
            frame=frame.set_index("hid").loc[store.headlines.hid]
            base=frame[COLUMNS_C].to_numpy(np.float32)
            base[:,3]/=10
            store.direction=frame[Q1_COLUMNS].to_numpy(np.float32)
            del frame
        for seed in range(3):
            for name in group:
                out=dest/f"{name}_{seed}"
                if (out/"metrics.json").exists():continue
                model={"Zero":"B2","A6":"CAF","A7":"CAF"}.get(name,name)
                if model in ("B1","B2"):
                    store.complexity=store.direction=None
                else:
                    store.complexity=base
                if name=="A6":
                    rng=np.random.default_rng(seed)
                    store.complexity=base.copy()
                    for split in (["train","val","test"] if market=="US" else ["train","val"]):
                        rows=np.flatnonzero(store.headlines.split.to_numpy()==split)
                        store.complexity[rows]=base[rng.permutation(rows)]
                config=dict(cfg,market=market,seed=seed,model=model,experiment=name,output_root=dest.as_posix(),
                            cache_batches=True,zero_text=name=="Zero",shuffle_complexity=name=="A6",complexity_file=file)
                print("START",market,name,seed,flush=True)
                folder=run(config,validation_only=market=="CN" or name in ("B1","Zero"),prepared=store)
                folder.rename(out)
                print("DONE",out,(out/"metrics.json").read_text(),flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    store.close()
    del store,base
    gc.collect()
print("QUEUE COMPLETE",flush=True)
