# 提示词示例（B-2 人工确认）

模型：`/root/autodl-tmp/models/Qwen3-4B`。下面每段是**实际送进模型的完整字符串**（已套对话模板），括号里是生成参数。
看三点：① 内容与方案附录 A 一致；② 中文译文通顺、没有歧义；③ 思考开关：不思考模式结尾应是空的 `<think></think>`。

## 英文（CMIN-US）

### A.1 相关性打分（7.2 节，不思考，贪心，max_tokens 128）

输入 token 数：284

```text
<|im_start|>system
As a stock trading news analyst, you are a helpful and precise assistant. Your task is to analyze the given text, including the correlation between the news and the given stock, the duration of the news impact, and the stocks that may be affected by the news. Output it in a standard parsable JSON format. Do not output extra information other than JSON.<|im_end|>
<|im_start|>user
[Stock Name]AAPL
[company]Apple Inc.
[News Content]Apple beats quarterly earnings estimates on strong iPhone sales
[Publish Time]2019-07-30
I need you to analyze the provided stock-related news from three aspects:
1. Correlation between the news and the given stock: Rate the correlation on a scale of 0 to 10, where a higher score indicates a stronger correlation between the news and the given stock.
2. Duration of the news impact: Rate the duration on a scale of 0 to 30, where a higher score indicates a longer potential duration of the news impact.
3. The potential stocks that may be affected by the news, separated by commas, must include AAPL itself.
(Please refrain from providing an analysis and simply provide the answer according to the following format.)
Fill the results into JSON:
{"Correlation": , "Duration": , "Affected stocks": }<|im_end|>
<|im_start|>assistant
<think>

</think>


```

**确认**：☐ 没问题　☐ 要改：

### A.2 方向提问 · 取首词概率与隐藏状态（7.3 节，只前向，末尾预填前缀）

输入 token 数：90

```text
<|im_start|>user
You are a financial analyst. Read the news headline about Apple Inc. (AAPL).
Headline: Apple beats quarterly earnings estimates on strong iPhone sales
Question: What is the most likely effect of this news on AAPL's stock price on the next trading day?
Answer in exactly this format:
Direction: <Up / Down / Uncertain>
Reason: <one sentence><|im_end|>
<|im_start|>assistant
<think>

</think>

Direction:
```

**确认**：☐ 没问题　☐ 要改：

### A.2 方向提问 · 不思考采样（7.4 节，N=10，{'temperature': 0.7, 'top_p': 0.8, 'max_tokens': 64}）

输入 token 数：88

```text
<|im_start|>user
You are a financial analyst. Read the news headline about Apple Inc. (AAPL).
Headline: Apple beats quarterly earnings estimates on strong iPhone sales
Question: What is the most likely effect of this news on AAPL's stock price on the next trading day?
Answer in exactly this format:
Direction: <Up / Down / Uncertain>
Reason: <one sentence><|im_end|>
<|im_start|>assistant
<think>

</think>


```

**确认**：☐ 没问题　☐ 要改：

### A.2 方向提问 · 思考采样（7.4 / 7.6 节，N=5，{'temperature': 0.6, 'top_p': 0.95, 'max_tokens': 768}）

输入 token 数：84

```text
<|im_start|>user
You are a financial analyst. Read the news headline about Apple Inc. (AAPL).
Headline: Apple beats quarterly earnings estimates on strong iPhone sales
Question: What is the most likely effect of this news on AAPL's stock price on the next trading day?
Answer in exactly this format:
Direction: <Up / Down / Uncertain>
Reason: <one sentence><|im_end|>
<|im_start|>assistant

```

**确认**：☐ 没问题　☐ 要改：

### A.3 记忆检验（10.7 节，不思考，贪心）

输入 token 数：64

```text
<|im_start|>user
Without any news, based only on your knowledge: did the stock AAPL close higher on the trading day after 2019-07-30 than on 2019-07-30? Answer Up or Down.<|im_end|>
<|im_start|>assistant
<think>

</think>


```

**确认**：☐ 没问题　☐ 要改：

## 中文（CMIN-CN）

### A.1 相关性打分（7.2 节，不思考，贪心，max_tokens 128）

输入 token 数：267

```text
<|im_start|>system
作为一名股票交易新闻分析师，你是一个乐于助人且严谨的助手。你的任务是分析给定文本，包括新闻与给定股票的相关性、新闻影响的持续时间，以及可能受该新闻影响的股票。请以标准可解析的 JSON 格式输出。除 JSON 外不要输出任何其他信息。<|im_end|>
<|im_start|>user
[股票名称]贵州茅台
[公司]贵州茅台
[新闻内容]贵州茅台三季度净利润同比增长超预期
[发布时间]2019-10-17
我需要你从三个方面分析所提供的股票相关新闻：
1. 新闻与给定股票的相关性：按 0 到 10 打分，分数越高表示新闻与该股票的相关性越强。
2. 新闻影响的持续时间：按 0 到 30 打分，分数越高表示新闻的潜在影响持续时间越长。
3. 可能受该新闻影响的股票，用逗号分隔，必须包含 贵州茅台 本身。
（请不要提供分析，只需按以下格式给出答案。）
将结果填入 JSON：
{"Correlation": , "Duration": , "Affected stocks": }<|im_end|>
<|im_start|>assistant
<think>

</think>


```

**确认**：☐ 没问题　☐ 要改：

### A.2 方向提问 · 取首词概率与隐藏状态（7.3 节，只前向，末尾预填前缀）

输入 token 数：77

```text
<|im_start|>user
你是一名金融分析师。阅读下面这条关于贵州茅台的新闻标题。
标题：贵州茅台三季度净利润同比增长超预期
问题：这条新闻对贵州茅台下一个交易日的股价最可能有什么影响？
严格按以下格式回答：
方向：<涨 / 跌 / 不确定>
理由：<一句话><|im_end|>
<|im_start|>assistant
<think>

</think>

方向：
```

**确认**：☐ 没问题　☐ 要改：

### A.2 方向提问 · 不思考采样（7.4 节，N=10，{'temperature': 0.7, 'top_p': 0.8, 'max_tokens': 64}）

输入 token 数：75

```text
<|im_start|>user
你是一名金融分析师。阅读下面这条关于贵州茅台的新闻标题。
标题：贵州茅台三季度净利润同比增长超预期
问题：这条新闻对贵州茅台下一个交易日的股价最可能有什么影响？
严格按以下格式回答：
方向：<涨 / 跌 / 不确定>
理由：<一句话><|im_end|>
<|im_start|>assistant
<think>

</think>


```

**确认**：☐ 没问题　☐ 要改：

### A.2 方向提问 · 思考采样（7.4 / 7.6 节，N=5，{'temperature': 0.6, 'top_p': 0.95, 'max_tokens': 768}）

输入 token 数：71

```text
<|im_start|>user
你是一名金融分析师。阅读下面这条关于贵州茅台的新闻标题。
标题：贵州茅台三季度净利润同比增长超预期
问题：这条新闻对贵州茅台下一个交易日的股价最可能有什么影响？
严格按以下格式回答：
方向：<涨 / 跌 / 不确定>
理由：<一句话><|im_end|>
<|im_start|>assistant

```

**确认**：☐ 没问题　☐ 要改：

### A.3 记忆检验（10.7 节，不思考，贪心）

输入 token 数：68

```text
<|im_start|>user
不看任何新闻，仅凭你已有的知识回答：股票贵州茅台在2019-10-17之后的下一个交易日收盘价是否高于2019-10-17的收盘价？只回答涨或跌。<|im_end|>
<|im_start|>assistant
<think>

</think>


```

**确认**：☐ 没问题　☐ 要改：

### 7.4 中文语义聚类裁判（不思考，贪心，max_tokens 4；正反顺序各问一次）

输入 token 数：44

```text
<|im_start|>user
这两个理由是否表达同一原因？只回答是或否。
理由一：三季度业绩超出市场预期。
理由二：净利润增速好于分析师预测。<|im_end|>
<|im_start|>assistant
<think>

</think>


```

**确认**：☐ 没问题　☐ 要改：
