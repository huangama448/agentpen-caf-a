"""Generate a local Chinese research note and a self-contained HTML view of the verified results."""

from pathlib import Path
import json, os, html, math
import numpy as np
import pandas as pd
import markdown

os.chdir(Path(__file__).resolve().parent)
ref = json.loads(Path("paper.json").read_text())
ds = list(ref)
arms = ["joint", "price", "text", "swapped"]
labels = ["完整", "仅价格", "仅文本", "错配重训"]
branches = {
    "主实验": "results",
    "跨窗口记忆": "memory/results",
    "价格残差": "residual",
    "事后反推": "retrospective/results",
}


def read(branch, name):
    return pd.read_csv(Path(branches[branch]) / f"{name}.csv")


def value(v, k=3):
    return "—" if pd.isna(v) else f"{v:.{k}f}"


def pc(v, k=2):
    return f"{100*v:.{k}f}%"


def interval(r, field="loss_gain"):
    return f"{r[field]:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]"


def row(df, **kv):
    for k, v in kv.items():
        df = df[df[k] == v]
    assert len(df) == 1
    return df.iloc[0]


def m(d, a="joint", b="主实验"):
    return row(read(b, "metrics"), dataset=d, arm=a, split="test")


def tbl(labels, rows):
    line = lambda col: "| " + " | ".join(map(str, col)) + " |"
    return "\n".join(
        [line(labels), line(["---"] + ["---:"] * (len(labels) - 1))]
        + [line(r) for r in rows]
    )


bands = ["0", "1–3", "4–6", "7–8", "9–10"]
best = pd.read_csv("inverse/best.csv")
bins = pd.read_csv("audit/daily_caps.csv")
allscore = pd.read_csv("audit/score_histograms.csv")
topic = pd.read_csv("control/summary.csv")
rep = read("主实验", "representation")
frozen = pd.read_csv("control/frozen_readout.csv")
text = []
add = text.append


def panel(d, b="主实验"):
    return row(read(b, "same_day"), dataset=d)


def gain(d, a="price", b="主实验"):
    return row(read(b, "paired_gains"), dataset=d, against=a)


def raw(d):
    return bins[(bins.dataset == d) & (bins.per_day == "all")]


def joint(d):
    return row(best, dataset=d, profile="mapped_joint")


def keys(d, base="data"):
    return pd.read_csv(f"{base}/{d}_keys.csv", keep_default_na=False)


def summary():
    r = []
    for d in ds:
        a = m(d)
        r.append(
            [
                d,
                int(a.n),
                pc(a.acc),
                value(a.mcc, 4),
                value(a.auc),
                pc(m(d, "price").acc),
                pc(m(d, "text").acc),
                pc(m(d, "swapped").acc),
                f"{ref[d]['reference'][0]:.2f}%",
            ]
        )
    return tbl(
        [
            "测试集",
            "样本",
            "完整 ACC",
            "MCC",
            "AUC",
            "仅价格",
            "仅文本",
            "错配",
            "论文 ACC",
        ],
        r,
    )


def controls():
    a = []
    for d in ds:
        t = row(topic, dataset=d, subset="unseen_vectors")
        p = row(rep, dataset=d, subset="no_train_vectors")
        a.append(
            [
                d,
                int(t.n),
                value(t.auc),
                value(t.swapped_auc),
                int(p.n),
                pc(p.mean_gte, 1),
                pc(p.random_repr, 1),
                pc(p.fitted_repr, 1),
            ]
        )
    return tbl(
        [
            "数据集",
            "关键词 n",
            "正确 AUC",
            "错配 AUC",
            "识股 n",
            "原始 GTE",
            "随机网络",
            "涨跌网络",
        ],
        a,
    )


def buckets():
    rows = []
    for d in ds:
        a = joint(d)
        near = pd.read_csv(f"inverse/{d}_near.csv")
        for i, (_, s) in enumerate(raw(d).iterrows()):
            lo, hi = near[f"share{i}"].agg(["min", "max"])
            n = int(a[f"n{i}"])
            rows.append(
                [
                    d,
                    bands[i],
                    value(s.paper_pct, 2),
                    int(s.expected_n),
                    value(s.mean_abs_pct),
                    n,
                    value(a[f"abs{i}"]),
                    f"{100*lo:.2f}–{100*hi:.2f}",
                ]
            )
    return tbl(
        [
            "数据集",
            "最高分",
            "论文均值 %",
            "主样本数",
            "主均值 %",
            "反推数",
            "反推均值 %",
            "近优占比范围 %",
        ],
        rows,
    )


def divide():
    out = []
    for d in ds:
        k = keys(d)
        r = keys(d, "retrospective")
        for j, s in enumerate(["train", "dev", "test"]):

            def count(c):
                y = c[c.split == s].y
                return [int(y.sum()), int((y == 0).sum())]

            def fmt(x):
                return f"{sum(x):,} ({x[0]:,} / {x[1]:,})"

            out.append(
                [
                    d,
                    ["训练", "验证", "测试"][j],
                    fmt(ref[d]["counts"][j]),
                    fmt(count(k)),
                    fmt(count(r)),
                ]
            )
    return tbl(["数据集", "分期", "论文", "主实验", "事后反推"], out)


def diagnostic():
    lines = []
    for b in branches:
        for d in ds:
            z = m(d, b=b)
            u = panel(d, b)
            lines.append(
                [
                    b,
                    d,
                    pc(z.acc),
                    value(z.mcc, 4),
                    pc(m(d, "price", b).acc),
                    pc(m(d, "swapped", b).acc),
                    value(gain(d, "price", b).loss_gain, 4),
                    value(u.bonferroni_p, 4),
                    "通过" if bool(u.incremental_evidence) else "未通过",
                ]
            )
    return tbl(
        [
            "方案",
            "数据集",
            "完整 ACC",
            "MCC",
            "仅价格",
            "错配重训",
            "对价格增益",
            "置换 p",
            "联合标准",
        ],
        lines,
    )


def validate():
    s = []
    for b, path in branches.items():
        r = read(b, "replay")
        assert len(r) == 12 and not r.changed.any() and r.max_error.max() < 1e-5
        lines = Path(path + "/epochs.log").read_text().splitlines()
        starts = lambda tag: [i for i, z in enumerate(lines) if z.startswith(tag + " ")]
        assert (
            len(starts("DEV")) == 144
            and len(starts("LOCKED")) == len(starts("EVALUATED")) == 12
        )
        assert max(starts("LOCKED")) < min(starts("EVALUATED"))
        s.append(
            [
                b,
                len(r),
                int(r.n.sum()),
                f"{r.max_error.max():.2e}",
                int(r.changed.sum()),
                f"{r.fit_s.sum()/60:.1f}",
            ]
        )
    return tbl(
        ["版本", "模型数", "重放行数", "最大概率误差", "方向差异", "训练分钟合计"], s
    )


def histograms():
    q = allscore[allscore.scope == "all_valid_feed"]
    return tbl(
        ["数据集"] + list(range(11)),
        [[d] + [f"{int(n):,}" for n in q[q.dataset == d].n] for d in ds],
    )


def perstock():
    out = []
    for d in ds:
        p = panel(d)
        k = keys(d)
        t = k[k.split == "test"]
        v = row(read("主实验", "older_text"), dataset=d)
        out.append(
            [
                d,
                pc(t.y.mean()),
                pc(m(d).called_up / m(d).n),
                int(p.eligible),
                pc(p.mean_abs_p_change),
                pc(p.mean_flip),
                f"{p.bonferroni_p:.4f}",
                int(v.eligible),
                interval(v, "gain"),
            ]
        )
    return tbl(
        [
            "数据集",
            "实际涨",
            "判涨",
            "同日 n",
            "概率变化",
            "翻转率",
            "校正 p",
            "旧闻 n",
            "新比旧增益与 95% 区间",
        ],
        out,
    )


def readable():
    lines = []
    for d in ds:
        for t, l in [("topic", "关键词"), ("large_move", "大波动"), ("up", "涨跌")]:
            subset = frozen[(frozen.dataset == d) & (frozen.task == t)]
            lines.append(
                [d, l, int(subset.n.iloc[0])]
                + [
                    value(row(subset, features=f).auc)
                    for f in ["pretrained", "initial", "direction", "keyword_control"]
                ]
            )
    return tbl(
        [
            "数据集",
            "读出目标",
            "测试 n",
            "平均 GTE",
            "随机网络",
            "涨跌网络",
            "关键词网络",
        ],
        lines,
    )


def countgain():
    lines = []
    for d in ds:
        a = gain(d)
        b = gain(d, "swapped")
        lines.append(
            [d, int(a.dates), interval(a), interval(b), int(a.corrected), int(a.broken)]
        )
    return tbl(
        ["数据集", "交易日", "相对仅价格", "相对错配重训", "纠正价格组", "新增错误"],
        lines,
    )


def memory():
    out = []
    for d in ds:
        p = json.loads(Path(f"memory/{d}.json").read_text())
        out.append(
            [
                d,
                int(p["older_slots"]),
                f"{p['different_test']} / {p['splits'][-1]}",
                pc(m(d).acc),
                pc(m(d, b="跨窗口记忆").acc),
                pc(m(d, b="价格残差").acc),
            ]
        )
    return tbl(
        ["数据集", "全期旧闻槽位", "测试输入改变", "主实验", "跨窗版", "价格残差版"],
        out,
    )


def get_plot_data(d):
    a = joint(d)
    return dict(
        dataset=d,
        bands=bands,
        paper=ref[d]["bars"],
        qcount=[int(v) for v in raw(d).expected_n],
        qmean=[None if pd.isna(v) else round(v, 3) for v in raw(d).mean_abs_pct],
        rcount=[int(a[f"n{i}"]) for i in range(5)],
        rmean=[round(a[f"abs{i}"], 3) for i in range(5)],
    )


PAPER = "https://jmlr.org/papers/volume27/25-2175/25-2175.pdf"
passed = [d for d in ds if bool(panel(d).incremental_evidence)]
add("# AgentPEN 学到了哪些文本信息？")
add(
    "**结论**　同一网络能从标题向量中识别财报相关词。给涨跌模型换一批新闻也会改变预测。"
    + (
        "主实验达到预设增量标准的市场为" + "、".join(passed) + "。"
        if passed
        else "但三套主实验都没有证明正确新闻能在价格基础上稳定改善次日方向预测。"
    )
    + "表 1 的分期计数及图 7 的条件均值仍未同时对齐。当前结果属于独立复现实验。"
)
add(
    "每套数据只跑种子 0。AutoDL 无卡主实验 12 个模型，另在本机跑 36 个方向对照及 3 个关键词正对照。主实验只用论文训练总量选择新闻条数门槛。事后反推使用了论文验证和测试统计，另列结果。原 Qwen 文件保留，未将次日涨跌写进评分。"
)
add("## 01　先验证新闻能否改善方向预测")
add(summary())
add(
    f"本次四个模型都在各自市场内的相同测试样本上评估。完整列使用价格和新闻。错配组保留日期和入选条数，把标题换给同时有数据的另一只股票，不能交换的组保留原配对。论文一列为[第 5.2 节]({PAPER}#page=18)报告的五种子平均值。对应 MCC 依次是 0.1178、0.1296、0.1282。样本也不完全相同，差值不能直接归因于模型。"
)
add(
    "**证据标准**　比较每条测试样本上的交叉熵，增益等于对照损失减完整模型损失，正数有利于完整模型。相对仅价格和错配重训的 95% 区间下限都要大于零，而且固定模型同日置换的三市场校正 p 要小于 0.05。区间以交易日为单位，连续五个观测日一组，自助抽样 5,000 次。它不包含不同种子、数据源或模型选择带来的不确定性。"
)
add(countgain())
add(
    "**固定模型再换新闻**　同日对照保持价格、输入截止日、预测日及新闻数量不动，计算可交换股票之间的全部配对。概率变化为预测上涨概率之差的绝对值均值。翻转率表示方向判定改变的比例。置换检验用 4,999 次组内重排。旧闻对照保持股票和条数不变，替换为早至少 10 个自然日、无共用向量的最近一组标题。新比旧增益为旧闻损失减当前损失。两个对照的样本范围不同。"
)
add(perstock())
add("### 近乎单边预测的原因")
add(
    "主实验两组美股的实际上涨率只略高于一半。默认以 0.5 为界，AgentPEN-US 的 465 个跌样本只识别出 11 个，CMIN-US 的 329 个跌样本只识别出 6 个。两组准确率都低于全部判涨。为区分分界线和排序能力，额外用验证集预测概率的中位数作阈值，完全不读验证标签或测试分布。"
)
calibration = []
for d in ds:
    row0 = row(read("主实验", "threshold"), dataset=d, arm="joint", policy="dev_median")
    calibration.append(
        [
            d,
            f"{row0.cut:.5f}",
            pc(row0.rate),
            pc(row0.acc),
            value(row0.mcc, 4),
            f"{int(row0.tn)} / {int(row0.tn+row0.fp)}",
            value(row0.auc, 4),
        ]
    )
add(
    tbl(
        ["数据集", "验证中位阈值", "测试判涨率", "准确率", "MCC", "正确判跌", "AUC"],
        calibration,
    )
)
add(
    "换分界线可以明显降低单向预测比例，但没有改变原始概率排序。三个市场的 AUC 仍接近 0.5，不能靠平衡输出比例证明抓住了新闻中的方向信息。对照仅用于诊断，主结果和模型权重不变。"
)

add("### 严格排除复用训练标题向量的窗口")
add(
    "直接沿用主实验锁定的测试概率，移除任何一个入选向量与训练集完全相同的窗口。表中“有重叠”按样本数计算，同一期内多次出现或近义改写不在排除范围。这个子集更难靠记住同一标题得到好成绩，但也可能偏向特定股票。"
)
newrows = []
for r in read("主实验", "novel").itertuples():
    newrows.append(
        [
            r.dataset,
            r.test_n,
            r.shared_train,
            r.novel_n,
            value(r.joint_auc),
            value(r.price_auc),
            pc(r.joint_acc),
            pc(r.price_acc),
            f"{r.price_gain:+.4f} [{r.price_lo:+.4f}, {r.price_hi:+.4f}]",
        ]
    )
add(
    tbl(
        [
            "数据集",
            "全部",
            "有重叠",
            "保留",
            "完整 AUC",
            "价格 AUC",
            "完整 ACC",
            "价格 ACC",
            "相对仅价格增益与 95% 区间",
        ],
        newrows,
    )
)
add("## 02　用表 1 与图 7 约束样本和评分")
add(
    f"[表 1，第 16 页]({PAPER}#page=16) 给出训练、验证、测试中上涨和下跌的样本数。[图 7，第 24 页]({PAPER}#page=24) 按测试窗口内本股全部候选新闻的最高相关度分组，再取次日绝对收益率均值。它描述波动幅度，没有披露各组人数或逐条评分。只有 12 个柱值标出数字，三处斜线保留为未知。图中均值不提供涨跌方向。"
)
add(
    "**一个无法靠改分消除的差距**　AgentPEN-US 主样本平均绝对收益为 1.0425%，低于图 7 五组中最小的 1.27%。假如收益定义相同、五组覆盖整个测试集，总体均值必定落在最小和最大组均值之间。即使考虑小数舍入，只改评分、保持这些样本和收益不变也无法满足图 7。"
)
add("### 样本重建")
add(
    "T 表示输入截止交易日，D 是下一条同股行情。主实验按 D 划分，新闻归入原文件日之后第一个交易日，输入取截至 T 的五个交易日。只按论文训练总数选本股未筛分数的标题数量下限，三个门槛依次为 40、113、110 条。完全保留达到门槛的样本，不按 D 日收益筛选。下表括号内依次为上涨和其余样本。"
)
add(divide())
add(
    "**筛选会改变研究对象。** 按主实验新闻量门槛，三个测试集只覆盖了 23、19、86 只股票。事后反推测试集分别覆盖 38、63、271 只。论文没有给出各期股票清单，无法由样本量接近判断股票构成也一致。两版之间同时改变了样本、新闻容量和入选机制，因此二者成绩差不能解释为单独改分的作用。"
)

add(
    "**联合搜索**　从 418,807 个完整行情窗口出发，比较 3,679,992 组规则与分数切点组合，其中存在等价组合。对照 T 或 D 分期、四种新闻日期归属、九种收益门槛、新闻密度、近期与过去 60 期的相对强度、按日保留全部或文件中前 5 条或第 1 条，以及 36 组单调切点。要求至少一条新闻，优先考察训练量为目标 0.5 到 1.6 倍的候选并补最近门槛。没有一组同时命中某个市场全部六项涨跌计数。这个结论只覆盖已搜索的候选。按规则和切点计数会包含不同参数映射到同一批输入的情况。"
)
add(
    "排序损失为两项之和。计数误差取每期涨跌人数绝对偏差之和除以该期论文人数，再对三期平均。图形误差取已标示柱值的平均绝对相对误差，缺组记 1，每组另加 0.2 × max(0, 1 − 人数 / 5)。权重是本次选择。调高图形误差权重后，AgentPEN-US 的最优窗口和门槛都会改变。"
)
add(
    tbl(
        ["市场", "分期与文件日", "新闻密度", "实际收益筛选", "原分四个上界"],
        [
            [
                "AgentPEN-US",
                "T，归入随后交易日，五组",
                "五组总数 ≥ 19",
                "≥ +0.5% 或 < −0.5%",
                "2 / 3 / 5 / 9",
            ],
            [
                "CMIN-US",
                "D，T 前五个自然日",
                "T 前一日 ≥ 12",
                "≥ +0.5% 或 < −0.5%",
                "2 / 3 / 6 / 8",
            ],
            [
                "CMIN-CN",
                "D，T 前五个自然日",
                "T 前一日 ≥ 过去均量的 4.4 倍",
                "无",
                "0 / 4 / 5 / 8",
            ],
        ],
    )
)
add(
    "这些是本轮损失最低的描述性候选，三者都只用每天文件顺序的第一条计算分数。四个上界切出五组，例如上界 2 / 3 / 5 / 9 对应 0–2、3、4–5、6–9、10。回溯训练将五组统一映射为 0、2、5、8、10，按至少 5 分和有效期选入，只取本股。A 股均量用该股此前最多 60 个交易观测日的同口径新闻数，至少 10 期，分母最低为 1。美股两组引用了实际收益，不能作为预测时可执行的筛选。"
)
add("### 窗口最高分与对应次日波动")
add("[[FIGURE]]")
add(buckets())
add(
    "按事后反推的固定候选标题统计，原本 ≥ 5 分与映射后 ≥ 5 分的记录数，AgentPEN-US 为 3,514 → 3,984，CMIN-US 为 2,064 → 2,738，CMIN-CN 为 2,823 → 2,823。计数包含同一标题在不同窗口的多次使用。映射只改变评分分档，持续时间和重复标题过滤仍会影响最终选入。详见 [样本核验](audit/alignment.csv)。"
)

add(
    "每一行的均值都是次日绝对收益率。横线表示论文未给数值或重建后该组无人。近优范围取各规则最优分档后，总损失不超过本市场最低值加 0.05 的候选。三套分别有 187、13、24 组。这个范围反映规则选择敏感度，不是统计置信区间。AgentPEN-US 的 7–8 分组占比可从约 45% 变到 95%。三个市场都无法由图中均值唯一倒推出评分分布。"
)
add("### 原始单条新闻分数")
add(histograms())
add(
    "上表按可用来源记录计数，包含股票与标题的重复关联。主实验中三个测试集窗口的最高分都不低于 7。CMIN-CN 有 1,808 / 1,832 个窗口最高分为 10。以现有主样本为条件，即使每个交易日均匀不放回抽最多 5 条，三个市场最高分为 0 的期望人数均为 0。单条得分有低分，取多条的最大值会掩盖这种差异。"
)
add("## 03　逐条对照原文案例")
add(
    f"[表 4，第 23 页]({PAPER}#page=23) 的苹果案例有 15 条标题。按标题片段和原文标的核对，文件日直接对应只有 2 条能匹配，归到严格晚于文件日的首个交易日能匹配 15 条。具体分数仅 1 条与论文相同，按 5 分门槛判断是否保留则 15 条一致。三个交易日组分别有 102、39、68 条来源记录。这 15 条里没有一条是原文件分组首条，只有一条位于前五。案例有可能是作者特意挑选的示例，仍不足以把“只取第一条”的最低损失规则认作实际实现。"
)
add(
    f"[表 5，第 26 页]({PAPER}#page=26) 举出 8 条跨日或跨股票的新闻。严格对应来源股票与交易日可找到 7 条。标为 BA 的标题片段只在 MSFT 的当日来源中找到。在这 7 条原来源匹配记录里，2 条因未列为影响苹果而落选，另 3 条在 Qwen 的持续时间解释下到 T 已过期。剩余 2 条虽有资格，排序后未进前 10。按标题片段跨来源复核，最终 10 条中依旧没有表内示例。这里把 Qwen 的持续时间数值当自然日使用，论文实际评分与候选池仍不明。"
)
add(memory())
add(
    "主实验按算法 1 的五日范围检索。跨窗版按表 5 与第 5.5.2 节放宽新闻记忆，允许仍然有效的历史标题参加前十排序。训练样本键和价格保持不变。价格残差版只在主实验注意力输出上加回价格投影。两个变化各自单独测试。"
)
add("## 04　网络学到的内容能否读出")
add(
    "**正对照**　用相同的十个新闻槽位和同一网络，屏蔽价格，另行训练模型判断标题是否含预先列出的财报、利润或营收相关词。该任务衡量文本特征能否通过训练传到输出，不衡量金融预测能力。表中关键词测试移除了与训练集共用非空标题向量的窗口。识股实验另要求训练集出现过该股票。识股列为最近类别中心准确率，价格输入已清空。"
)
add(controls())
add(
    "三个独立关键词模型在全部测试样本的同日置换检验中，校正后的 p 都是 0.0006。原始 GTE 与未训练网络也已经包含大量股票身份信息，因此不能用股票识别率来证明涨跌训练学会了投资信号。"
)
add(
    "**固定特征再检验**　分别冻结平均标题向量、随机初始化网络、涨跌网络和关键词网络。只用训练样本拟合相同的线性分类器，在无训练标题向量重叠的非空测试集报告 AUC。大波动指次日绝对收益超过本市场训练中位数。这些是另接分类器的读出结果，与原预测头区分。"
)
add(readable())
add(
    "三套数据中，涨跌网络都保留了一部分可用于识别财报词的特征，但原始 GTE 的关键词读出 AUC 更高。涨跌网络对大波动的读出 AUC 约 0.56–0.59，对方向只有约 0.51–0.53，与随机网络相近。不能据此把预训练就已存在的文本信息归功于涨跌任务的训练。"
)

add("## 05　所有版本和可复查范围")
add(diagnostic())
add(
    "例如，AgentPEN-US 价格残差版正确配对的置换 p 经三个市场校正后为 0.0408，但相对仅价格的交叉熵增益为 −0.00023，95% 区间 [−0.00185, +0.00141]。它没有通过联合标准。跨窗版 CMIN-CN 的配对置换 p 为 0.0420，正确配对在该项上表现较好，但相对仅价格的交叉熵增益为 −0.00543。补充实验的 p 没有跨所有版本再做校正，只用于定位问题。事后反推中 CMIN-US 有 822 / 840 次判涨，单看准确率容易忽略类别偏置。"
)
add(
    "**复现差距**　论文使用 GPT-3.5-turbo，当前使用已有 Qwen 评分，英文和中文分别用 gte-large 与 gte-large-zh。跨股新闻沿用来源股票评分。行情可用股票依次为 87、106、300 只，论文为 88、110、300 只。AgentPEN-US 从 213,588 条中剔除了 88,600 条发布时间落在 2023 或 2024 年的错位记录。该集直接沿用作者预处理行情的 movement、high_rel、low_rel，其中 39,143 / 45,227 条的 movement 不在另两列之间，可能存在归一化基准差异。CMIN 的最高和最低价按收盘复权比例换算。按文件日的核查无法替代逐条发布时间审计。"
)
add(
    "**优先核对的材料**　作者的股票与预测日清单、每个交易日候选新闻如何抽样及排序、逐目标股票的相关度与持续期、图 7 各组样本数和绝对收益口径。这些信息能够区分当前有相近拟合误差的规则。同一历史测试期已经用于以前的实验，仍需要独立时期确认新的发现。"
)
add(validate())
add(
    "重放行数为四个对照的验证及测试行之和，训练分钟是各模型报告的耗时之和，不含传输、向量处理及检验。"
)
add(
    "[操作说明](README.md) · [主实验逐模型指标](results/metrics.csv) · [成对差值](results/paired_gains.csv) · [同日置换](results/same_day.csv) · [旧闻替换](results/older_text.csv) · [分数分布](audit/score_histograms.csv) · [反推候选](inverse/best.csv) · [苹果案例](audit/table5.csv) · [关键词正对照](control/summary.csv)"
)
md = "\n\n".join(text) + "\n"
Path("RESULTS.md").write_text(
    md.replace(
        "[[FIGURE]]",
        "[分日抽取上限比较](audit/daily_caps.csv) · [近优规则与逐组占比](inverse/)",
    )
)


def chart(d):
    info = get_plot_data(d)
    rect = []

    def label(x, y, t, c="#394b5c", size=13, anchor="middle"):
        return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}">{html.escape(str(t))}</text>'

    palette = ["#305674", "#06837d", "#b56825"]
    rect.append(label(8, 20, "次日绝对收益率均值（%）", size=14, anchor="start"))
    for j, n in enumerate(["图 7", "主实验", "事后反推"]):
        x = 458 + j * 110
        rect += [
            f'<rect x="{x}" y="9" width="12" height="12" fill="{palette[j]}"/>',
            label(x + 18, 20, n, size=13, anchor="start"),
        ]
    for y in range(4):
        cy = 272 - 66 * y
        rect.append(f'<path d="M55 {cy}H805" stroke="#cfdbe0" stroke-dasharray="4,4"/>')
        rect.append(label(35, cy + 4, str(y)))
    for i in range(5):
        x = 130 + 150 * i
        for j, k in enumerate(["paper", "qmean", "rmean"]):
            v = info[k][i]
            a = x + 43 * (j - 1)
            if v is None:
                rect.append(label(a, 260, "—", "#87949b"))
            else:
                top = 272 - 66 * v
                rect += [
                    f'<rect x="{a-17}" y="{top:.2f}" width="34" height="{66*v:.2f}" rx="2" fill="{palette[j]}"><title>{d} · {bands[i]} 分 · {v:.3f}%</title></rect>',
                    label(a, top - 6, f"{v:.2f}", palette[j], 12),
                ]
        rect.append(label(x, 296, bands[i] + " 分", size=14))
        for j, k in enumerate(["qcount", "rcount"]):
            rect.append(label(x, 324 + 24 * j, info[k][i], palette[1 + j], 14))
    rect.append(label(5, 324, "主样本数", palette[1], 12, "start"))
    rect.append(label(5, 348, "反推数", palette[2], 12, "start"))
    return (
        f'<svg role="img" aria-label="{d} 的图 7 与两种样本重建对照" viewBox="0 0 820 365" xmlns="http://www.w3.org/2000/svg">'
        + "".join(rect)
        + "</svg>"
    )


switch = "".join(
    f'<input type="radio" id="pick{i}" name="set" {"checked" if i==0 else ""}><label for="pick{i}">{d}</label>'
    for i, d in enumerate(ds)
)
figure = (
    '<section class="compare"><header>测试窗口的最高相关度分组</header>'
    + switch
    + "".join(
        f'<figure class="plot chart{i}"><figcaption>{d}</figcaption>{chart(d)}</figure>'
        for i, d in enumerate(ds)
    )
    + "<small>切换市场查看数值。横线保留缺项。图中保留两位小数，完整数据见下表。</small></section>"
)
css = """
*{box-sizing:border-box}body{font:16px/1.85 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft Yahei",sans-serif;margin:auto;color:#243a45;background:#f6f7f4;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:0 auto;padding:48px clamp(18px,4.3vw,54px) 85px;background:white}
.kicker{display:flex;justify-content:space-between;align-items:center;color:#075c61;font-size:13px;font-weight:700;letter-spacing:.08em;border-bottom:2px solid #09696b;padding-bottom:13px}
h1,h2,h3{color:#122f41;line-height:1.44}h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.025em;margin:28px 0 20px}h1+p{background:#edf6f3;border-left:4px solid #218578;padding:18px 22px;font-size:18px}
h2{font-size:24px;margin-top:48px;padding-top:23px;border-top:1px solid #c7d5d7}h3{margin-top:31px;font-size:19px}p{margin:15px 0}strong{color:#064f50}
a{color:#006467;text-underline-offset:4px}nav{display:flex;gap:12px 24px;flex-wrap:wrap;font-size:14px;margin:14px 0 20px}nav a{text-decoration:none}
.scroll,figure{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.48;margin:6px 0 12px;white-space:nowrap}
th,td{padding:10px 9px;border-bottom:1px solid #dce5e5;text-align:right}th{background:#eaf0f2;color:#284655}tr:nth-child(even){background:#f8fafb}td:first-child,th:first-child{text-align:left!important;font-weight:600}tr:hover td{background:#e9f6f3}
.compare{border:1px solid #c5d6d9;padding:18px;border-radius:10px;margin:23px 0}header{font-weight:700;font-size:18px;margin-bottom:10px}
.compare input{position:absolute;opacity:0;width:1px;height:1px}.compare label{display:inline-block;color:#315067;cursor:pointer;font-size:14px;border:1px solid #c6d3d8;border-radius:6px;padding:5px 12px;margin:0 7px 8px 0}
.compare input:focus-visible+label{outline:3px solid #76c8d1}.compare input:checked+label{background:#153d55;color:white;border-color:#153d55}
.plot,figcaption{display:none}#pick0:checked~.chart0,#pick1:checked~.chart1,#pick2:checked~.chart2{display:block}
figure{margin:10px 0 0}svg{display:block;width:100%;min-width:680px;max-width:900px;margin:auto}small{color:#57727b;font-size:13px}
@media print{body,main{padding:0;background:white;font-size:11pt}nav,.compare label{display:none}table{font-size:8pt}td,th{padding:5px 3px}tr,figure{break-inside:avoid}h2,h3{break-after:avoid}.plot,figcaption{display:block!important}svg{min-width:0}a{color:inherit;text-decoration:none}.scroll,figure{overflow:visible}}
"""
page = (
    markdown.markdown(md, extensions=["tables"])
    .replace("<p>[[FIGURE]]</p>", figure)
    .replace("<table>", '<div class="scroll"><table>')
    .replace("</table>", "</table></div>")
)
nav = []
for i, s in enumerate(
    ["方向预测", "样本与评分", "原文案例", "文本检验", "版本核对"], 1
):
    page = page.replace("<h2>", f'<h2 id="part{i}">', 1)
    nav.append(f'<a href="#part{i}">0{i}　{s}</a>')
page = page.replace("</h1>", "</h1><nav>" + "".join(nav) + "</nav>")
assert (
    page.count("<svg ") == 3
    and page.count("<table>") == 14
    and "[[FIGURE]]" not in page
)
doc = (
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AgentPEN · 样本反推和新闻贡献检验</title><style>'
    + css
    + '</style><body><main><div class="kicker"><span>AgentPEN　/　复现实验</span><span>3 套数据　·　种子 0</span></div>'
    + page
    + "</main></body></html>"
)
Path("report.html").write_text(doc)
