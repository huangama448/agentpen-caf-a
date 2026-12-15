# A 探针对照的本地工作副本

本分支从已交付的 a/probe-ext 延续。项目根目录的当前 a/data-backbone 工作区保持原状。实际计算代码和结果在 deliverables/probe_work 中，分支同为 a/probe-ext。

新实验事前登记提交为 bef9e88。最终报告请同时读取 results/probe_ext/table_baselines.md、table_main_holm.md、failure_cases.md 和 control_diagnosis.md。若存在 ablation_status.md，以其中最终汇总为准。S5 的警报是实际观察结果，补齐诊断不代表控制通过。

默认项目路径为本副本的上两级目录，输入目录为同级 for_A。其他机器请用 --project 和 --input 显式指定路径。S1 要求输入目录含 Loughran-McDonald_MasterDictionary_1993-2021.csv，S3 读取项目 artifacts/{US,CN}/emb 的 gte.npy、hid_index.json。S5 与 A5 需要精简的 L27 矩阵及标签，均先校验原 MANIFEST。A6 的 D 使用包内已验证的原服务器分数。A6 的 flip 复用原保存预测。

例如在本副本根目录执行以下命令。

```powershell
python scripts/probe_ext.py --experiment S1 --project ../.. --input ../for_A
python scripts/probe_ext.py --experiment S3 --project ../.. --input ../for_A
python scripts/probe_ext.py --experiment S5 --project ../.. --input ../for_A
python scripts/probe_ext.py --experiment A6 --project ../.. --input ../for_A
python scripts/probe_ext.py --experiment report
```

S5 正常入口遇到预注册阈值会停止。complete_control_diagnostic.py 是警报排查后补齐固定种子的专用诊断脚本，保留所有结果和警报，不能用其完成状态代替控制验收。diagnose_control_mechanism.py 是警报后的探索性检查。

check_ablation_handoff.py 复核 16 份分数和实际 AUROC。--final 还检查全部控制打分、表格完整性，并在验证报告中保留失败控制状态。finalize_ablation.py 在诊断完成后生成最终交付包及 Git bundle。所有拟合仅在新集内部选参。
