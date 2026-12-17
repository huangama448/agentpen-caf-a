"""One entry per seed. No seed, threshold or model is selected on test data."""

import argparse, json, csv, statistics
from pathlib import Path
from train import HERE, MARKETS, write

REFERENCE = {
    "CMIN-US": {"acc": 0.5809, "mcc": 0.1296, "dev": 586, "test": 862},
    "CMIN-CN": {"acc": 0.5709, "mcc": 0.1282, "dev": 821, "test": 1040},
}


def folder_summary(root, seeds):
    out = {}
    rows = []
    for ds in MARKETS:
        group = []
        for seed in seeds:
            base = root / ds / f"seed_{seed}"
            info = json.loads((base / "fit.json").read_text())
            res = json.loads((base / "result.json").read_text())
            assert info["dataset"] == ds and info["seed"] == seed
            r = dict(
                dataset=ds,
                seed=seed,
                epoch=info["best"]["epoch"],
                steps=info["best"]["steps"],
                eligible=info["eligible"],
                seconds=info["fit_s"],
            )
            for part in ["dev", "test"]:
                r.update({part + "_" + k: i for k, i in res[part].items()})
            assert res["dev"] == info["best"]["dev"]
            group.append(r)
            rows.append(r)
        stats = {}
        for k in ["acc", "mcc", "auc", "ce", "called_up"]:
            values = [r["test_" + k] for r in group]
            stats[k] = dict(
                mean=statistics.mean(values),
                sample_sd=statistics.stdev(values) if len(values) > 1 else None,
                lo=min(values),
                hi=max(values),
            )
        out[ds] = dict(
            seeds=list(seeds),
            n=group[0]["test_n"],
            true_up=group[0]["test_up"],
            dev_n=group[0]["dev_n"],
            metrics=stats,
            single_class=sum(r["test_called_up"] in (0, r["test_n"]) for r in group),
            near_single_class=sum(
                min(r["test_called_up"], r["test_n"] - r["test_called_up"]) < 0.01 * r["test_n"]
                for r in group
            ),
            fit_seconds=round(sum(r["seconds"] for r in group), 3),
            reference=REFERENCE[ds],
        )
    return out, rows


def export(root, seeds, output):
    summary, rows = folder_summary(root, seeds)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "by_seed.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write(output / "summary.json", summary)
    s = [
        "# 两组 CMIN 测试结果",
        "",
        "按种子分别评估，下表为算术均值 ± 样本标准差。测试集使用固定 0.5 阈值，各种子独立预测，不做集成。",
        "",
        "| 市场 | 测试数 | 准确率 | MCC | AUC | 单类预测次数 | 近单类次数（含单类） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, info in summary.items():

        def fmt(k):
            a = info["metrics"][k]
            e = ".2%" if k == "acc" else ".4f"
            return format(a["mean"], e) + (
                " ± " + format(a["sample_sd"], e) if a["sample_sd"] is not None else ""
            )

        s.append(
            f"| {ds} | {info['n']} | {fmt('acc')} | {fmt('mcc')} | {fmt('auc')} | {info['single_class']}/{len(seeds)} | {info['near_single_class']}/{len(seeds)} |"
        )
    s.extend(
        [
            "",
            "当预测中较少的那一类占比不足 1% 时，计为近单类。MCC 在分母为零时按 0 记录。",
            "",
            "## 各次运行",
            "",
            "入选轮次只看验证集。每个市场均列出全部随机种子。",
            "",
            "| 市场 | 种子 | 入选轮次 | 验证 MCC | 测试准确率 | 测试 MCC | 测试 AUC | 预测涨 / 实际涨 | 训练与验证用时（秒） |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        s.append(
            f"| {r['dataset']} | {r['seed']} | {r['epoch']} | {r['dev_mcc']:.4f} | {r['test_acc']:.2%} | {r['test_mcc']:.4f} | {r['test_auc']:.4f} | {r['test_called_up']} / {r['test_up']} | {r['seconds']:.1f} |"
        )
    s.extend(
        [
            "",
            "## 与论文的可比性",
            "",
            "按[论文表 1、表 2 和第 5.2 节](https://jmlr.org/papers/volume27/25-2175/25-2175.pdf#page=16)列出参考值。论文使用的验证和测试样本与本次诊断索引不同。",
            "",
            "| 市场 | 本次验证 / 测试 | 论文验证 / 测试 | 论文准确率 | 论文 MCC | 本次准确率与参考值之差 | 本次 MCC 与参考值之差 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ds, r in summary.items():
        ref = r["reference"]
        s.append(
            f"| {ds} | {r['dev_n']} / {r['n']} | {ref['dev']} / {ref['test']} | {ref['acc']:.2%} | {ref['mcc']:.4f} | {(r['metrics']['acc']['mean']-ref['acc'])*100:+.2f} 个百分点 | {r['metrics']['mcc']['mean']-ref['mcc']:+.4f} |"
        )
    s.extend(
        [
            "",
            "差值仅供定位差距。索引筛选利用了未来实现收益和标签汇总，无法据此宣称严格复现论文数值或推广到未筛选样本。详见 [运行说明](README.md) 和 [逐次明细](by_seed.csv)。",
            "",
        ]
    )
    if not (output / "README.md").is_file():
        import os

        rel = os.path.relpath(HERE / "README.md", output)
        s = [line.replace("(README.md)", f"({rel})") for line in s]
    (output / "RESULTS.md").write_text("\n".join(s))
    print("\n".join(s[:8]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--output", type=Path, default=HERE)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    args = ap.parse_args()
    export(args.runs, args.seeds, args.output)
