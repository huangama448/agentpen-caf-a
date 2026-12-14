# A 的复杂度探针扩展实验

独立登记提交为 a1c067724856db03bc7e6c2472342876ba09a55d。服务器目录 A_probe_ext、for_A、CAF_project 并列。脚本读取 for_A 的精简矩阵及标签，读取 CAF_project 的 complexity/probe.py、results/probe_auroc_{US,CN}.csv 和 artifacts/{US,CN}/complexity.parquet。第 0 步还会只读核对两个市场 llm/main 下的 hidden_index、原始隐藏状态和 main、ext 两套 labels。无需下载原始隐藏状态。

在新的空输出目录运行以下命令。先核对 gate.json 的 pass，未通过即停止。仅使用 CPU。分步时将 all 依次换为 1、2、3、4。使用相同数据、相同代码中断续跑时只重启未完成的阶段。更换输入、方案或代码时请使用新目录，不要复用已有预测缓存。已交付结果用原始分数复算，不重新调参。

~~~bash
python scripts/probe_ext.py --input ../for_A --project ../CAF_project --output results/reproduction --experiment 0
python scripts/probe_ext.py --input ../for_A --project ../CAF_project --output results/reproduction --experiment all
~~~

## 怎样读结果

实验 1 看 table_retest.md。B 旧验证的 US D、CN D、CN flip 相对置信度差值分别约 +0.180、+0.045、−0.001。新集依次为 +0.1443、+0.0386、+0.0070。前两项区间完全大于零，第三项区间跨零。US 的新集 D 为 0.9026，较旧验证 0.9212 略低。CN 为 0.8925，旧验证为 0.8819。不同样本的点估计变化仅作描述。flip 用 D 探针评分。置信度基线列表示 1 减最大概率。

实验 2 主表中的 main 是原训练加原验证，val 仅为其中原验证行。每个种子的原始打分、配置及训练 hid 在 preds 下。实验 3 直接使用 L27 留存分数。实验 4 的误差线表示样本标准差，非置信区间，满样本 LR 只有一次确定性估计。子样本 MLP 的波动同时含抽样和初始化差异。所有比较使用同一批 hid。以未四舍五入的区间判定显著性。逐项比较无多重校正，结果针对复杂度可估计性，不能用于断言股价预测改善。
