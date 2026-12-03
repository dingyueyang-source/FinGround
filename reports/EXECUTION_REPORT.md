# FinGround Phase 2 检索模块 · 执行与测试报告

- 日期：2026-12-04；环境：Windows 11，i7-13700H（14 核，无 NVIDIA GPU），16 GB 内存，Python 3.12.13（uv venv）
- 项目路径：开发机上的 `5560genai\FinGround_rag`（现为本仓库根目录）
- 数据：`..\FinGround_data`（只读；144 个 manifest 文件的 sha256 在本阶段结束时重新校验，0 个变化）
- 旧项目 `..\RAG\...\RAG-cy`：只读取、未修改（最后修改时间仍为 2026-05-18）

## 1. 旧 RAG 项目审查结论

| 问题 | 位置 | 处理 |
|---|---|---|
| `HybridRetriever` 并没有融合：只调用 `VectorRetriever`，然后做 LLM 重排；`BM25Retriever` 从未被调用 | `src/retrieval.py` 286–338 行 | 新实现：BM25 与向量检索在同一过滤集合上分别取 top-50，用 RRF 融合 |
| DashScope 重排分支对每个块都返回 `relevance_score = 0.0`（模型回复没有解析），最终顺序实际上只是向量距离；混合分数还把相似度当“距离”加权 | `src/reranking.py` 82–96、122–140、170 行 | 改用本地 cross-encoder；可配置、可关闭 |
| BM25 用 `str.split()` 分词：区分大小写、标点粘连、`1,577` 与 `1577` 不匹配；每份报告一个 pickle | `src/ingestion.py` 25 行 | 金融分词 + 全语料稀疏 BM25，npz/json 持久化 |
| 只能按公司名精确匹配，无年份/类型过滤 | `src/retrieval.py` | 公司（名称/ticker/前缀）、财年、类型、数据集、文档 ID 过滤 |
| 硬编码凭证：`src/pdf_mineru.py` 中的 MinerU JWT；两个 `env` 文件中有 OpenAI / Gemini / Jina 密钥；`api_requests.py` 会打印 DashScope key | 见左 | **未复制到新项目**。新模块不需要任何密钥。建议组员轮换（作废）这些已暴露的密钥，并且不要把这些文件推送到 GitHub |

复用范围和许可（RAG-Challenge-2，MIT，Copyright (c) 2025 IlyaRice）见 [../NOTICE.md](../NOTICE.md)。没有逐字复制旧代码，复用的是设计思路，均已改写。

## 2. 实现内容

| 任务 | 实现 | 文件 |
|---|---|---|
| A 解析 | PDF：PyMuPDF 版面重建（行聚类、按数值右边界聚类恢复列、表头/单位识别、去页眉页脚和目录页、Item 章节、**物理页码与印刷页码分开**、支持加密 PDF）。HTML：去隐藏 XBRL、按分页符切段并读取印刷页码、合并 EDGAR 拆开的 `$`/`(`/`)`/`%` 单元格、跳过目录表。失败会写入 `data/parse_log.jsonl`，记录错误类型和原因 | `finground_rag/parsing/*.py`, `corpus.py` |
| B 切块 | 按章节/段落切块（嵌入模型分词 ≤480 token），PDF 尽量不跨页；表格按整行切块，标题/单位/列标题在每块中重复；超长段落按句切分，无句号的长串按 80 词窗口切分；每块带 30 个元数据字段 | `chunking.py` |
| C Embedding + FAISS | `BAAI/bge-small-en-v1.5`（rev `5c38ec7c…`，384 维，归一化，查询加 BGE 指令）；`IndexFlatIP`；内容哈希缓存；语料指纹判断是否需要重建；临时目录写完后原子替换；加载时校验 chunks/FAISS/BM25/指纹一致 | `embedding.py`, `index_store.py` |
| D 混合检索 | 元数据过滤 → BM25 top-50 + FAISS top-50（`IDSelectorBatch` 在过滤集合内精确检索）→ RRF：`Σ 1/(60+rank)`，只用名次；同分按行号排序，保证结果确定 | `bm25.py`, `retrieval.py` |
| E 重排 | cross-encoder 重排融合后的前 30 个，模型、批大小和候选池可配置，`rerank=False` 可关闭 | `reranking.py` |
| 接口 | `retrieve()` / `FinGroundRetriever.search()` → `EvidenceChunk` / `RetrievalResponse`（可 JSON 序列化），另有 `get_chunk`、`get_neighbors`、`list_documents` | `api.py` |

运行中发现并修复的问题：
- FAISS 的 C 接口无法打开中文路径，改为 `serialize_index` 后由 Python 写文件。
- 证券行与年份表头行被误判为数据行。
- 表格标题沿用了上一页的小节标题。
- 目录点引线（`……`）生成了 3,000+ token 的块。
- 页码印在正文最后一行之后（不在页脚区域）时无法识别：修复后带印刷页码的 PDF 块从 11,854 增加到 37,558。
- 粗体标题与正文粘连（"ActivitiesNet"）。
- 切块存在 O(n²) 的重复分词。

## 3. 实际运行结果（区分四件事）

### 3.1 代码成功运行
- 依赖安装并导入成功：torch 2.15.0+cpu、sentence-transformers 6.3.0、faiss-cpu 1.16.0、PyMuPDF、beautifulsoup4/lxml、scipy、pytest。
- 自动化测试：**45 passed / 0 failed**（`python -m pytest -q`，在最终索引上运行，约 55 秒）。

### 3.2 文档成功解析

| 数据集 | 文档 | 成功 | 失败 | 页数/分段 | chunks（text / table） | 中位 / 最大 token | 有章节 | 有印刷页码 | 表格有单位 |
|---|---|---|---|---|---|---|---|---|---|
| SEC EDGAR（开发） | 14 | 14 | 0 | 1,305 个 HTML 分段（926 段读到印刷页码） | 5,505（4,078 / 1,427） | 226 / 476 | 5,386 | 3,536 | 1,037 / 1,427 |
| FinanceBench PDF | 84 | 84 | 0 | 12,013 页（11,805 页有文本，74 页为空，134 页为目录被跳过） | 48,173（41,550 / 6,623） | 198 / 476 | 44,171 | 37,558 | 5,205 / 6,623 |
| 合计 | **98** | **98** | **0** | | **53,678** | | | | |

去掉的页眉页脚：PDF 13,731 行、HTML 2,031 项；跳过的目录表：51 个。解析和切块全部 98 份共约 120 秒。
39 个带权限加密的 PDF（包括 AES 加密的 ADOBE_2022_10K）全部成功解析。
质量抽查：Boeing 2022 现金流量表（PDF 第 59 页，印刷页码 56）的重建结果与 Docling 输出逐行一致，包括空单元格的位置。

### 3.3 索引成功建立

| 索引 | 内容 | chunks | 文档 | 文件 |
|---|---|---|---|---|
| `data/index/finground_main` | SEC 开发集 + FinanceBench PDF | 53,678 | 98 | faiss.index 78.6 MB、chunks.jsonl 118.7 MB、bm25 18.7 MB（词表 67,729） |
| `data/index/finground_sec_dev` | 仅 SEC 开发集 | 5,505 | 14 | 同结构 |

- 首次全量嵌入：约 80 分钟（CPU，6 线程约 14–17 块/秒）。期间同时运行评测导致一次内存不足失败，从缓存续跑后完成。解析修复后只重新嵌入了 2,881 个变化的块，耗时 238 秒。
- 持久化：每次构建后都重新加载并校验（chunks = FAISS ntotal = BM25 行数 = info，语料指纹一致）。另一个独立进程重新加载后，结果和分数完全相同（测试 `test_reload_gives_identical_results`）。
- 幂等：语料不变时再次运行 `build_index.py` 会报告 `skipped_unchanged`（3 秒）；`--force` 重建后向量数不变，不会重复添加（测试 `test_build_is_idempotent`）。
- 损坏检测：删掉 chunks.jsonl 的一行后加载会报 `IndexCorruptError`；目录为空时报 `IndexNotFoundError`。

### 3.4 检索实际返回相关证据（SEC 开发集，20 道人工问题）

`config/dev_queries_sec.json`：20 道题，只覆盖 SEC 开发财报。**题目由本阶段执行者（Claude）编写**，每道题的期望证据字符串都经 `scripts/check_dev_queries.py` 核实确实出现在对应财报中（20/20）。
“命中”要求：来自期望文档，并且包含期望字符串。

| 设置 | 配置 | hit@1 | hit@5 | MRR@10 | doc@5 | 中位延迟 |
|---|---|---|---|---|---|---|
| 带过滤 | BM25 | 0.35 | 0.75 | 0.513 | 1.00 | 3 ms |
| 带过滤 | 向量 | 0.55 | 0.85 | 0.671 | 1.00 | 15 ms |
| 带过滤 | 混合 (RRF) | 0.55 | 0.90 | 0.686 | 1.00 | 17 ms |
| 带过滤 | 混合 + bge-reranker-base（默认） | **0.60** | **0.95** | **0.706** | 1.00 | 7.3 s |
| 带过滤 | 混合 + MiniLM-L6 | 0.45 | 0.95 | 0.623 | 1.00 | 1.1 s |
| 全库（无过滤） | BM25 | 0.30 | 0.70 | 0.459 | 0.95 | 9 ms |
| 全库 | 向量 | 0.55 | 0.85 | 0.669 | 1.00 | 44 ms |
| 全库 | 混合 | 0.55 | 0.85 | 0.672 | 0.95 | 55 ms |
| 全库 | 混合 + bge-reranker-base | **0.60** | **0.95** | **0.702** | 1.00 | 7.0 s |
| 全库 | 混合 + MiniLM-L6 | 0.45 | 0.90 | 0.622 | 1.00 | 1.1 s |

结论（样本只有 20 题，每题相当于 0.05，只能作为粗略参考）：
- 混合检索的 hit@5 不低于单一检索器。
- bge-reranker-base 是唯一在三个指标上都超过不重排的配置，因此设为默认。
  它把一些正文型答案提到第 1 名：dev18 BAC 总存款从第 7 名升到第 1，dev02 从第 6 名升到第 1。
- 两个重排器都会把部分财务报表表格排到正文后面：dev08 BAC 净利润从第 1 名降到第 4（bge）/ 第 5（MiniLM）；dev13 从第 3 名降到第 5。
  MiniLM 的下降更多，hit@1 降到 0.45。
- bge-reranker-base 用批大小 16 时在本机内存不足，已固定为 4。
- NVIDIA 总收入（dev01）在所有配置中最好只到第 3–5 名：利润表表格块的排名不如分部收入正文。
- 逐题排名见 `reports/dev_retrieval_eval.json`。

真实查询样例（检索方式、证据、来源、名次和分数）见 [retrieval_examples.md](retrieval_examples.md)。各例默认配置下的首位结果：

| 查询（过滤） | 首位证据 | 来源 |
|---|---|---|
| Caterpillar Q2 2024 total sales and revenues（CAT, 2024, 10-Q） | "Total sales and revenues for the second quarter of 2024 were $16.689 billion…" | `sec_CAT_10-Q_2024-06-30`，HTML 分段 46–47（印刷页 46–47），Item 2 |
| Boeing 2022 operating cash flow（Boeing, 2022, financebench） | "Net cash provided by operating activities was $3.5 billion during 2022…"；前 3 名中还有现金流量表 | `fb_BOEING_2022_10K`，PDF 第 42 页（印刷页 40），Item 7 |
| PepsiCo Q1 2023 organic revenue growth（PepsiCo, EARNINGS） | 第 1 页正文；第 2 名是含 “Organic revenue growth 14.3%” 的表格 | `fb_PEPSICO_2023Q1_EARNINGS`，PDF 第 1 页 |
| Home Depot store count（无过滤，全库 53,678 块） | 前 3 名都来自 `sec_HD_10-K_2024-01-28` | Item 1 / Item 2 / Item 7 |
| NVIDIA FY2024 total revenue（NVIDIA, 2024, 10-K） | 前 3 名是分部收入正文；利润表中的总收入 $60,922M 排在第 3–5 名 | `sec_NVDA_10-K_2024-01-28` |

FinanceBench 语料上的两个例子用的是本阶段自写的查询，**不是** FinanceBench 题目。本阶段没有读取 FinanceBench 的题目、答案或证据，也没有在其上评测检索质量（按要求留到最终测试）。

### 3.5 测试覆盖（45 项全部通过）

| 类别 | 测试 |
|---|---|
| BM25 / 融合 | 分词规范化；与 `rank_bm25.BM25Okapi` 分数一致（相对误差 1e-9）；无共同词时分数为 0；保存后重新加载一致；RRF 只看名次；同分时结果确定 |
| 解析 / 切块 | 只登记财报（98 份）；名称规范化；AES 加密 PDF；物理页码 59 / 印刷页码 56 / Item 8 / 空单元格位置；HTML 不伪造页码且去掉 XBRL；损坏 PDF 抛异常；缺文件和 sha256 不匹配时记录错误且不写入 chunk；token 上限、元数据、表头重复、表格行连续 |
| 索引 | 三部分一致；重新加载后结果相同；缺失索引；损坏索引；幂等构建 |
| 接口 | 4 种模式（bm25 / vector / hybrid / hybrid+rerank）的结构化结果，可 JSON 序列化；混合检索记录两路名次；公司 / 年份 / 类型 / 数据集过滤；未知公司和无该年份时返回空并给出警告；BM25 无匹配；12 种无效参数抛 `ValueError`；元数据与 manifest 逐字段一致；同一查询 3 次结果相同；`get_chunk` / `get_neighbors` |
| 数据隔离 | 源码不引用 FinanceBench 题目/证据文件；索引中只有财报，没有 FinQA |

## 4. 尚未解决的限制

1. 开发问题只有 20 道，且由 Claude 编写，可能与真实提问方式不同。Proposal 中约 40 道练习题和约 30 道不可回答题仍需组员编写；默认重排模型的选择应在更大的开发集上复核。
2. 财务报表表格的检索偏弱：问“总收入”“净利润”时，利润表表格块常排在正文后面（NVIDIA 总收入；重排后 BAC 净利润从第 1 名降到第 4）。可改进的方向：给表格块加行标签摘要；用 FinQA train 微调 embedding（Proposal 的下一步）。
3. 重排延迟：默认 bge-reranker-base 在 CPU 上每次查询约 7 秒，并需要约 1–2 GB 内存（批大小 16 时内存不足）。交互场景建议用 MiniLM（约 1 秒）或关闭重排。
4. PDF 解析是启发式的：
   - 没有 OCR，74 个无文本页被跳过。
   - 没有专门处理多栏排版（本语料以 SEC 单栏打印版为主）。
   - 复杂的多级表头只保留最后两行。
   - 8-K 和业绩公告没有 Item 结构，`section` 为空。
   - 15 份 PDF（主要是 8-K 和业绩公告）没有读到印刷页码。
5. 章节标签遵循文件自身结构：例如 NVIDIA 的财务报表位于 “Item 15” 之下；BAC 的 Item 7 标题包含 “Table of Contents” 字样。
6. FinanceBench 文档在 manifest 中没有 ticker，公司过滤只能用名称（如 `"Walmart"`，不能用 `"WMT"`）。
7. 索引只包含 150 道题引用的 84 份 FinanceBench PDF，不是仓库中全部 368 份。
8. 检索质量尚未在 FinanceBench 上测量（按规定只能在最终锁定后测一次）。
9. 首次运行需要从 Hugging Face 下载模型（约 1.3 GB）。项目目录不是 Git 仓库，本阶段没有提交；已提供 `.gitignore`，排除数据、索引、缓存、虚拟环境和 `.env`。

## 5. 下一阶段接入

- 答案生成 / 计算 / 校验：调用 `retrieve()` 获取证据，按 HANDOFF 中的字段使用 `text`、`table_units`、`locator`、`chunk_id`。
- FastAPI：启动时调用 `get_retriever()` 预加载；`/retrieve` 端点直接返回 `RetrievalResponse.to_dict()`。
- 评测：页面级 Recall@5 / MRR 用 `document_id` + `page_start-1`（FinanceBench 页码从 0 开始）；消融实验使用 `mode` 和 `rerank` 参数。
- Embedding 微调：用 FinQA train 微调后，设置 `FINGROUND_EMBED_MODEL` 和新的 `FINGROUND_INDEX_NAME`，重新运行 `build_index.py`（解析和切块结果可复用）。微调前请按 Phase 1 报告排除 17 条与测试文档同公司同年的样本。
