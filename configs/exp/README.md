全组实验配置由 C 维护。A 的独立调度读取 ../base.yaml，真实 US 骨干调参后产生 ../a_selected_lr.json。C 将所选 LR 合入全组配置；CAF@B3 使用 samples_b3.parquet，与 B3 共用 LR、种子和样本。
