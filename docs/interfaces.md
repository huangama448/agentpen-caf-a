# A/B/C 接口 v1.1（company 扩展，待三人确认）

## 2026-12-12 已接收的 B v2/C 补充契约

本地接收 B `99aca56` 和 C `86c7552` 后，核对其接口文档的共同补充：complexity 的十三列不变，无空值；called=0 时 q1_* 已直接填为 p0_*，两组概率行和容差 1e-3。`c=[s_hat_P,s_hat_Q,d_hat,relevance/10]`、`direction=q1_*`；called/source 是元数据，不作为模型门控输入。读法门控只读四维 c。旧方案及下文历史段落中的五维 [c;called]、Q1 可为空的约定已被该交付口径替代。A 的兼容加载器仍可接收 called 参数，C 的模型会忽略它；统一训练实际不传 called。

该补充来自已接收的 B/C 交付，不代替三方人工签认；与原方案的区别在报告中披露。B v2 与 C GTE 已通过本地接收检查，详细证据见 `logs/bc_import_manifest.json`、`logs/b_complexity_receipt.json`、`logs/c_embedding_receipt.json`。B 原始 Parquet 在 Arrow 19.0.0 下触发已知统计元数据兼容问题，本地兼容副本按 `logs/b_parquet_compatibility.json` 逐列/逐值/逐类型精确比对，原始数据保留；内容和 hid 没有改变。

依据《研究方案_作业版_复杂度感知融合.md》第 12.2 节，保留原字段名。本文是可审查的接口草案，不表示已取得 B/C 确认。

2026-12-10 按 B 的明确反馈，在标题表最后追加 company；原五列、hid、排序和样本引用保留。US company 取原始 news/raw CSV 的 name 字段，缺失时报错，不自动用 ticker 冒充；CN company 为源数据股票简称，与当前中文 ticker 相同。company 用于提示词，不参与标题去重或编号。此次扩展也须通知 C。

## 磁盘接口

日期为 `YYYY-MM-DD` 字符串；股票标识为字符串，中文按源文件目录名保留；CN 名称与价格文件名不一致时必须提供显式 JSON 映射。禁止猜映射、截断或擅自去掉股票代码字符。

| 文件 | 字段与类型 | 负责人 |
|---|---|---|
| `artifacts/{US,CN}/headlines.parquet` | hid、ticker、date、text、split、company 都为字符串；split 为 train/val/test | A |
| `artifacts/{US,CN}/samples.parquet` | sid、ticker、T、split 字符串；y int8；price_feat float32[15]；hids string[10]；day_idx int8[10]；mask int8[10] | A |
| `artifacts/{US,CN}/complexity.parquet` | hid, relevance, s_hat_P, s_hat_Q, d_hat, p0_up, p0_down, p0_unc, called, q1_up, q1_down, q1_unc, source | B |
| `artifacts/{US,CN}/emb/gte.npy` | float32 或 float16，形状 [标题数,1024]，训练时转 float32 | C |
| `artifacts/{US,CN}/emb/hid_index.json` | `{hid: 整数行号}`，完整双射，不能只有局部标题 | C |

price_feat 按时间由早到晚逐天展平，每天依次为收盘、最高、最低相对前收盘变化。mask=1 是真实标题，mask=0 是占位；占位 hid 必须为空串，day_idx=0。sid 固定为 `{market}_{ticker}_{T}`，临时、正式、各数据视图可据此配对。

标题 split 严格按标题自身 date：2018-01-01—2020-12-31 为 train，2021-01-01—2021-05-31 为 val，2021-06-01—2021-12-31 为 test。不要用映射交易日或样本 T 覆盖标题 split；样本 split 则按 T。

样本 hids/mask 为 Parquet 的原生 fixed_size_list，均长 10，不是字符串。pandas/pyarrow 转换时可能表现为 numpy 数组或 Python 列表，语义均为十个元素；可用 pyarrow.to_pylist() 取得 Python 列表。当前准备阶段只有 samples_tmp，正式 samples 要等 B 交相关分，仍使用同一固定长度保存规格。

## B 的两份早期交接

1. `complexity/{US|CN}_relevance.parquet`：hid, relevance, duration, affected, parse_ok。relevance 为 0—10 整数，覆盖全部 headlines；按方案两次解析失败后由 B 显式写 relevance=0，不允许 A 用缺失值自动充当 0。
2. `complexity/{US|CN}_p0.parquet`：hid, p0_up, p0_down, p0_unc。P0 归一化和为 1，字段与最终接口一致。

最终 complexity 的 source 只能为 probe/true；called 为 0/1。called=1 必须有合法独热 Q1；called=0 的 Q1 可以为空，加载时不使用。0 级路线可有按需思考；1 级路线 called 全为 0、方向用 P0，但仍须 B 提供真实探针输出。

## A 的辅助文件（不改变三份主接口）

- `prices.parquet`：原始复权价格、三维特征、前后交易日、下一日标签及有效标记。
- `samples_tmp.parquet`：临时不筛选样本，只做开发；不得作为正式成绩。
- `samples_b3.parquet`：固定正式 cohort，按日期最近十条；低相关新闻也进入 B3，CAF@B3 的 c 仍保留真实 relevance。
- `samples_b5.parquet`：正式前十条进一步置信度删除，保持正式 cohort。
- 对应 `*_audit.jsonl`：五个输入交易日、前收盘日期、标签日期、标题原日期和映射日期，按 sid 配对。
- `headline_quality_check_20.csv`、`price_manual_check_3x5.csv`：真实数据到位后生成；需人工检查，不会把“生成检查表”写成“人工检查通过”。

## C 接入共享骨干

`AgentPENLite.forward(price, embeddings, day_idx, mask)` 返回未 softmax 的 [B,2] logits；`return_details=True` 返回 `ModelOutput(logits, attention, fused)`。attention 为 [B,4,5,10]。

C 可继承 `AgentPENLite`，覆盖 `attend`，复用 `models.attention.SharedCrossAttention`：

```python
context, weights = self.attention(
    pe, ce, ce,
    key_padding_mask=~valid,  # 此处 True 表示忽略，与数据 mask 相反
    need_weights=need_weights,
    average_attn_weights=False,
    log_reliability=log_r,   # [B,4,1,10]；部件关闭时 None 或全零
    value_delta=delta_v,     # [B,10,128]；部件关闭时 None 或全零
)
```

value_delta 加在投影后的 V 上；log_r 加在缩放后的 QK 分数上。空新闻行的输出、权重均为零，包括 out_proj 的 bias。

## A-14 的可选独立运行适配

C 的最终入口仍为 `eval/train.py`。为不抢占该文件，A 提供 `eval/train_a.py`、`scripts/run_generality_a.py` 作为独立适配器。C 只需导出：

```python
# models/caf.py，实际 CAF 由 C 编写，不用空壳代替
def build_model(backbone, config):
    # 返回使用同一骨干参数与共享注意力的 nn.Module
    ...
```

模型 forward 接收四个骨干输入以及 `complexity` [B,10,4]、`direction` [B,10,3]、`called` [B,10]；return_details 与骨干相同。A-14 对两个市场各跑 seed=0,1,2。也可在 C 的统一框架执行同样配置，使用同一数据、同一 LR，保留运行记录。

## 交接状态

真实原始数据已到位，A 已推进真实 prepare 产物；最终数量与校验值以 `docs/real_data_handoff.md`、`logs/a_prepare_manifest.json` 为准。US 按用户决定保留 106 只，CN 保留 300 家；B/C 必须以本次 headlines 的完整 hid 集合计算缓存。B 的分数/P0/复杂度和 C 的 gte/CAF 尚未提供，因此尚无正式 samples 或实验成绩。交接包仅本地准备，未声称接收方已验收。先由本项目 `scripts/check_a_inputs.py` 预检，再由 C 的 `scripts/check_interface.py` 最终验收。
