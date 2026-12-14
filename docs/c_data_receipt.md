# C 接收 A 数据包

后续验收已完成：US 实读 670,123 条标题、100,819 个临时样本，CN 实读 1,340,717 条标题、261,953 个临时样本；标题接口与临时样本检查通过。两市场随机复杂度表已写入 Parquet 并回读通过。以下“待 PyArrow”为首次接收状态，当前以 c_verification.md 的后续验收为准。

两包已在本机接收并解压到项目 artifacts，保留原 hid、标题文本和行顺序。每包清单中的全部 23 个文件均通过字节数及 SHA256 校验；只解出对应市场的 8 个 artifacts 文件，没有用 ZIP 中的旧接口文档覆盖仓库最新版。

| 市场 | 标题文件字节数 | headlines.parquet SHA256 |
|---|---:|---|
| US | 29,563,323 | f35ecf1337faa29116ae43703b40244d483042c45e5a84356caaac3a94588ded |
| CN | 68,462,581 | 86be079dd5cdec37df01e93377ce9f5add1ea921b5dc000c3f8c9c9e8a7a02dc |

- US 包 SHA256：`8c39db517eb61765e7dac97f41f6a5f7775094a4afe434083256ed4870bc6916`。
- CN 包 SHA256：`f898562281131ed0886c7c17baaf57b6dfe14750deca98ed8b259d3a7a90e493`。
- 源数据提交：`3f571a53b81d8f3ea7b3afb9877bdbdbeae54c97`，CMIN-Dataset，MIT。
- A 文档声明标题数 US 670,123、CN 1,340,717；本次已验证文件身份，实际 Parquet 行数/模式/内容的接收验收仍待 PyArrow 环境执行，不以文件哈希代替内容检查。
- `samples_tmp.parquet` 为开发用临时样本，不是正式 cohort，不用于正式成绩。
- 详细机器记录为 `logs/a_received_C_US.json`、`logs/a_received_C_CN.json`，随大文件留在本地，不进 Git。

当前已有 RTX 5060 Laptop GPU 8GB，原有运行环境只有 CPU torch 且缺 PyArrow/Transformers。此前网络依赖安装被自动审批拒绝（未获授权的 Visual Studio 遥测连接），没有绕过或重试。已准备独立环境安装脚本供用户在普通终端运行，完成后再执行真实接口检查、C-4 随机表及 C-3 编码。

本次修改之后，现有离线环境的 20 项 C 核心测试再次通过；这仍是合成数据/模拟 Parquet 的测试，没有新增真实实验结论。Windows 安装脚本完成 PowerShell AST 语法检查；接收脚本已在上述两包实际运行成功。
