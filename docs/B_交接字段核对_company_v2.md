# 给 B/C：标题公司名补充与字段核对（company v2）

按 B 的反馈，在原有标题表最后追加 company，接口版本为 v1.1_company。请使用本次重新生成的标题表/数据包，旧版本不含 company。

| 要求 | 处理与核验 |
|---|---|
| hid、ticker、date、text、split | 保留五列及其原值、顺序，hid 不重新编号 |
| company（美股） | 从源 news/raw CSV 的 name 读取；逐条核对原有清洗结果，只补充公司名，不猜公司名称 |
| company（A 股） | 使用源数据股票简称，与当前中文 ticker 相同 |
| 标题 split | 以标题本身 date 划分：2018—2020 train；2021-01—05 val；2021-06—12 test |
| hids、mask | 原生 Parquet fixed_size_list，长度均为 10；不保存成 JSON 字符串 |
| 正式样本 | 当前尚无 samples.parquet；已有 samples_tmp.parquet。B 交相关分后才构造正式 cohort，不能把临时样本改名当正式样本 |

标题路径仍为 `artifacts/US/headlines.parquet`、`artifacts/CN/headlines.parquet`。字段顺序为：

```text
hid, ticker, date, text, split, company
```

US 670,123 行、CN 1,340,717 行；补充 company 不改变标题内容、hid、行顺序、价格、样本 hids/mask 或日期划分。原始五列全量一致和价格/样本文件 SHA256 未变的证据保存于 `logs/headline_company_upgrade.json`。

B 的提示词使用 company 写公司名称，同时保留 ticker 作股票标识。C 若仅按 text 编码，原有向量仍与原 hid 对齐；如加载器严格限定旧五列，须接受新增 company。B 如已用 ticker 代公司名生成输出，应将旧提示词版本与使用 company 的新版本分开记录。

```python
import pandas as pd
import pyarrow.parquet as pq

h = pd.read_parquet('artifacts/US/headlines.parquet')
print(h[['hid', 'ticker', 'company', 'date', 'split']].head())
table = pq.read_table('artifacts/US/samples_tmp.parquet', columns=['hids', 'mask'])
print(table.schema)
print(table.to_pylist()[0])
```

执行 `python scripts/check_a_inputs.py --phase prepare` 预检，再按全组流程确认接收。
