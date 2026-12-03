# 跨机器复现测试报告（Phase 2.5）

- 日期：2026-12-04；测试机：Windows 11，i7-13700H，16 GB，无 GPU
- 数据版本：`1.0.0`，数据包 `finground_index-v1.0.0.tar.gz`，113,032,987 字节，
  SHA-256 `de5417c1f60445dd5cfdbf4dbbe0d851384921a5b02bad1e5409b674e5fb8602`

> 本报告分两部分：
> - §1–§4：发布前使用**本地模拟发布服务器**（`http://127.0.0.1:8765`）完成的测试；
> - §5：数据包正式发布到 GitHub Release 之后，用**真实公开地址**重新做的验证。

## 1. 模拟“第一次获取项目”的环境

| 项 | 设置 |
|---|---|
| 代码 | 用 `git checkout-index` 把 Git 暂存区导出到一个新的临时目录（与克隆得到的文件完全相同，58 个文件） |
| Python 环境 | 新建 venv（Python 3.12.13），按 README 执行 `pip install -r requirements.txt` |
| 模型缓存 | `HF_HOME` 指向空目录，模型确实从 Hugging Face 重新下载 |
| 原始数据 | 没有：临时目录旁边没有 `FinGround_data`，也不使用开发目录中的任何索引路径 |
| 数据包 | 只能从模拟发布服务器下载 |

## 2. 结果

| 步骤 | 结果 |
|---|---|
| `pip install -r requirements.txt` | 成功，安装的版本与 `requirements-lock.txt` 一致 |
| `setup_data.py --url <模拟地址> --smoke-test --prefetch-models` | 成功，共 53 秒：下载 → 压缩包 SHA-256 正确 → 7 个文件逐个校验 → 索引加载（53,678 块 / 98 份文档，bge-small-en-v1.5，384 维）→ 两个模型下载完成 → 冒烟查询返回 `sec_PG_10-K_2023-06-30` |
| 再次运行 `setup_data.py` | 3 秒，提示 “already installed and complete; nothing to download” |
| `setup_data.py --verify-only` | OK |
| 是否重新解析或嵌入 | 否：`data/` 下只有 `index/` 和空的 `downloads/`，没有 `parsed/`、`chunks/` 或 `embed_cache/` |
| 检索对象加载 | 12.7 秒（模型已缓存），`data_source = release:1.0.0`；加载默认重排模型后进程内存约 2.6 GB |
| 自动化测试 | **44 passed，7 skipped**。跳过的 7 项需要原始财报或解析中间结果（解析和重建测试），并给出了明确原因；在开发机上全部 51 项通过 |

### 真实检索（默认配置：混合检索 + bge-reranker-base，top_k=5）

| 问题（过滤条件） | 期望数字出现的名次 | 第一名证据 | 定位 | 耗时 |
|---|---|---|---|---|
| Caterpillar Q2 2024 total sales and revenues（Caterpillar, 2024, 10-Q） | 1 | “Total sales and revenues for the second quarter of 2024 were $16.689 billion…” | `sec_CAT_10-Q_2024-06-30`，HTML 分段 46–47（印刷页 46–47），Item 2 | 10.2 s（首次查询，包含模型预热） |
| Boeing 2022 net cash from operating activities（Boeing, 2022） | 1 | “Net cash provided by operating activities was $3.5 billion during 2022…” | `fb_BOEING_2022_10K`，PDF 第 42 页（印刷页 40），Item 7 | 5.3 s |
| Bank of America total deposits end of 2023（BAC, 2023, 10-K） | 1 | 存款段落（含期望数字 “1.92 trillion” 或 “1,923,141”） | `sec_BAC_10-K_2023-12-31`，HTML 分段 57，Item 7 | 6.4 s |
| NVIDIA Data Center revenue FY2024（NVIDIA, 2024, 10-K） | 1 | “Data Center revenue for fiscal year 2024 was $47.5 billion…” | `sec_NVDA_10-K_2024-01-28`，HTML 分段 36（印刷页 36），Item 7 | 4.9 s |
| PepsiCo Q1 2023 organic revenue growth（PepsiCo, EARNINGS） | 2 | 第 1 页正文；第 2 名是含 “Organic revenue growth 14.3%” 的表格 | `fb_PEPSICO_2023Q1_EARNINGS`，PDF 第 1 页 | 4.9 s |

每条结果都包含：
- 公司、表格类型、财年、`document_id`、`locator`；
- `source_relpath`；
- `source_url`：SEC 链接或 FinanceBench 固定 commit 的 GitHub 链接。

由于测试机没有原始文件，`source_path` 正确地为 `None`。

### 故障处理

| 场景 | 行为 |
|---|---|
| 错误地址（HTTP 404） | 退出码 1，2 秒内结束，404 不重试，没有安装任何内容 |
| 服务器无法连接 | 指数退避重试 5 次后退出码 1（42 秒），没有安装任何内容 |
| 没有配置下载地址 | 退出码 1，提示使用 `--url` / `FINGROUND_DATA_URL` / `--archive` |
| 服务器上的数据包损坏（翻转 1 个字节） | 退出码 1，“archive checksum mismatch”，没有安装任何内容 |
| 已安装索引缺少 `faiss.index` | 检索时抛 `IndexNotFoundError`，提示运行 `setup_data.py`；运行 `setup_data.py` 时退出码 2（不复用、不混用）；`--force` 重新安装，旧目录保留为 `finground_main.backup-…` |
| 已安装其他版本（标记改为 0.9.0） | 检索时抛 `IndexVersionMismatchError`；`setup_data.py` 退出码 2；恢复标记后正常 |

断点续传：代码会对 `.part` 文件发送 HTTP Range 请求（GitHub Release 和 Hugging Face 都支持 Range）。
本地模拟服务器（Python `http.server`）不支持 Range，因此只验证了“服务器返回 200 时重新完整下载”的路径，没有实测续传。
自动化测试 `tests/test_setup_data.py` 覆盖了安装、跳过、篡改检测、`--force`、错误地址、损坏数据包、HTTP 下载、404 和版本不匹配。

## 3. 从官方来源完整重建（抽查）

- 在一个空目录中运行 `data_pipeline/scripts/download_financebench.py`：从固定 commit `cc39aeb4…` 真实下载 84 个 PDF，每个都按 git blob SHA-1 校验，耗时 25 秒。随后运行 `build_manifest.py`，未下载的 FinQA 和 SEC 被跳过。
- 对其中 3 份文档（Boeing 10-K、PepsiCo 业绩公告、AES 加密的 Adobe 10-K）运行 `scripts/parse_documents.py`：重建出 1,284 个块，文本、哈希和定位**全部与发布数据包一致**。
- 没有重跑全量嵌入（CPU 约 80 分钟）。SEC 下载需要运行者自己的 `SEC_USER_AGENT`，本次未运行。

## 4. 打包的可复现性

- 对同一个索引连续运行两次 `scripts/package_data.py --version 1.0.0`，得到字节完全相同的数据包（SHA-256 相同）。
- 打包时会检查：数据包中没有 FinanceBench 标签字段，没有本地路径或用户名。

## 5. 正式发布后的真实验证（GitHub Release）

- 仓库：<https://github.com/dingyueyang-source/FinGround>（Public）
- 数据包：<https://github.com/dingyueyang-source/FinGround/releases/tag/data-v1.0.0>
  - 资产 `finground_index-v1.0.0.tar.gz`（113,032,987 字节）和 `.sha256`
  - 下载地址已写入 `finground_rag/resources/data_release.json`

验证方法：
- 在一个新的空目录中 `git clone` 公开仓库（提交 `b151734`，59 个文件，没有 `data/`）；
- 新建 venv，执行 `pip install -r requirements.txt`（112 秒）；
- `HF_HOME` 指向空目录；
- 运行 `setup_data.py` 时**不带 `--url`**，只使用 manifest 中的地址。

| 步骤 | 结果 |
|---|---|
| `setup_data.py --smoke-test` | 成功，共 24 秒：从 GitHub Release 下载 → 压缩包 SHA-256 正确 → 7 个文件全部校验通过 → 索引加载（53,678 块 / 98 份文档）→ 冒烟查询通过 |
| 再次运行 | 3 秒，“already installed and complete” |
| 是否重新解析或嵌入 | 否（`data/` 下只有 `index/` 和 `downloads/`） |
| 5 道真实问题（默认混合检索 + bge-reranker-base） | Caterpillar、Boeing、BAC、NVIDIA 的期望数字排第 1，PepsiCo 排第 2。首次查询 36.2 秒（包括第一次下载 1.1 GB 的重排模型），之后约 5 秒/次；进程内存约 2.6 GB |
| `pytest` | 44 passed，7 skipped（需要原始财报的测试） |
| 仓库内容检查 | 最大文件 148 KB；没有数据、索引、数据包、虚拟环境、原始财报、旧 RAG 项目或密钥 |