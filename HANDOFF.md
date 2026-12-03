# FinGround 检索模块 · 技术交接说明（给 Linyi / Yueyang）

本模块负责 **Parsing → Chunking → Hybrid Retrieval → Reranking**，输出带来源的证据块。
答案生成、计算器、校验、拒答、评测和 FastAPI 由你们接入。你们只需要调用 `retrieve()`，
不需要了解 FAISS/BM25 内部实现。

## 0. 准备（每台电脑一次）

按 README §1 克隆仓库、安装依赖，然后运行 `python scripts/setup_data.py`，下载并校验预建索引（不需要重新嵌入）。
如果你们的应用在另一个目录或虚拟环境中，在本仓库目录执行 `pip install -e .`，并设置 `FINGROUND_WORK_DIR=<本仓库>/data`
（或者把索引安装到其他目录：先设置 `FINGROUND_WORK_DIR`，再运行 `setup_data.py`）。

## 1. 一行调用

```python
from finground_rag import retrieve

chunks = retrieve("What were Caterpillar's total sales and revenues in Q2 2024?",
                  company="Caterpillar", fiscal_year=2024, filing_type="10-Q", top_k=5)
for c in chunks:
    print(c.rank, c.company, c.filing_type, c.fiscal_year, c.locator)
    print(c.text)
```

首次调用会加载索引和模型（约 10–20 秒）。之后每次查询（本机 CPU，无 GPU 实测）：`rerank=False` 约 20–60 ms；
默认重排（bge-reranker-base，30 个候选）约 7 秒；换成 `FINGROUND_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` 约 1 秒。
交互式演示建议用 MiniLM 或关闭重排，批量评测用默认设置。


## 2. 参数

| 参数 | 类型 | 说明 |
|---|---|---|
| `question` | `str` | 非空问题 |
| `company` | `str \| list[str] \| None` | 公司名或 ticker：`"NVIDIA"`、`"NVDA"`、`"Procter & Gamble"`、`"3M"`。大小写、标点、Inc/Corp 后缀不敏感 |
| `fiscal_year` | `int \| list[int] \| None` | **公司自己的财年**（见 §5 注意事项） |
| `filing_type` | `str \| list \| None` | `"10-K"`、`"10-Q"`、`"8-K"`、`"EARNINGS"`（`10k`/`10K` 也可以） |
| `top_k` | `int` | 1–50，默认 5 |
| `mode` | `"hybrid" \| "bm25" \| "vector"` | 默认 hybrid（BM25 + 向量，RRF 融合） |
| `rerank` | `bool` | 默认 True（cross-encoder 重排）；消融实验时设 False |
| `dataset` | `"sec_edgar" \| "financebench" \| None` | 只检索开发语料或只检索 FinanceBench 财报 |
| `document_id` | `str \| list \| None` | 限定到具体文档，如 `"fb_3M_2018_10K"` |

返回 `list[EvidenceChunk]`，按相关性从高到低排列。过滤后没有任何文档时返回 `[]`（不报错）。
参数无效（空问题、`top_k=0`、`fiscal_year="FY23"`、未知 filing_type 等）时抛 `ValueError`。
索引没有安装时抛 `IndexNotFoundError`（提示运行 `python scripts/setup_data.py`）；索引文件不一致时抛 `IndexCorruptError`；
已安装的数据包版本与代码固定的版本不一致时抛 `IndexVersionMismatchError`（运行 `setup_data.py --force` 更新）。

需要诊断信息（命中数、候选数、耗时、警告）时用：

```python
from finground_rag import get_retriever
resp = get_retriever().search(question, company="NVIDIA", top_k=5)
resp.results, resp.warnings, resp.matched_chunks, resp.candidates, resp.timings_ms
resp.to_dict()     # 可直接 JSON 序列化，适合 FastAPI 返回
```

## 3. EvidenceChunk 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `rank` | int | 本次结果中的名次（从 1 开始） |
| `score` | float | 排序分数：重排时为 cross-encoder 分数，否则为 RRF / BM25 / 余弦分数。**不同模式之间不可比**，不要当作置信度 |
| `chunk_id` | str | 稳定 ID，`<document_id>::<序号>`，引用和去重用 |
| `document_id` | str | manifest 文档 ID，如 `sec_NVDA_10-K_2024-01-28`、`fb_BOEING_2022_10K` |
| `text` | str | 证据原文。表格每行一行、单元格用 ` \| ` 分隔，首行通常是 `[Table] 标题` 和 `(units: ...)` 以及列标题（年份） |
| `chunk_type` | str | `"text"` 或 `"table"` |
| `company`, `filing_type`, `fiscal_year`, `fiscal_period`, `period_end_date` | | 来自 manifest |
| `section`, `subsection` | str/None | 如 `Item 8. Financial Statements and Supplementary Data` / `Consolidated Statements of Cash Flows` |
| `locator` | str | 可直接展示的引用位置，如 `PDF page 59 (printed page 56); Item 8. ...` 或 `HTML page segment 52 (printed page 52); Item 15. ...` |
| `page_start`, `page_end` | int/None | **PDF 物理页码，从 1 开始**（HTML 为 None）。FinanceBench 的 `evidence_page_num` 从 0 开始，比较时用 `page_start - 1` |
| `printed_page_label` | str/None | 财报上印的页码（可能与物理页码不同，如物理第 59 页印着 56） |
| `html_segment` | int/None | SEC HTML 的分页段序号（HTML 没有固定页码，不会伪造页码） |
| `table_units` | str/None | 表格单位原文，如 `(Dollars in millions)`、`(in millions, except per share data)`。计算模块务必读取 |
| `source_relpath` | str | 原始财报相对于原始数据目录的路径，如 `documents/financebench_pdfs/3M_2018_10K.pdf`（所有机器上都有） |
| `source_path` | str/None | 本地原始文件的绝对路径；只有本机存在原始财报（运行过 `data_pipeline/`）时才有值，否则为 None。引用时请用 `source_url` |
| `source_url`, `original_doc_link` | str/None | 下载地址；SEC 的 filing index 页面 / FinanceBench 原始链接 |
| `accession_number`, `cik` | str/None | SEC 文档有；FinanceBench 只有部分文档有 |
| `retrieval_scores` | dict | `bm25_rank/bm25_score`、`vector_rank/vector_score`、`rrf_score`、`pre_rerank_rank`、`rerank_score`（适用时） |

其他方法：`get_retriever().get_chunk(chunk_id)`、`get_neighbors(chunk_id, window=1)`（取上下文相邻块，表格跨块时有用）、
`list_documents()`（列出索引内所有文档及其元数据，可用于下拉框或校验公司名）。

## 4. 接入建议

- **答案生成（Linyi）**：把 `text` + `locator` + `table_units` 放进 prompt；引用时用 `chunk_id` 或 `document_id + locator`。
  证据不足时，可以把 `retrieve()` 返回空列表、`resp.warnings` 或重排分数都很低作为拒答信号之一（阈值需要在开发集上定，
  不能用 FinanceBench 定）。
- **计算器**：表格行是 `标签 | 值1 | 值2 ...`，列顺序与表头行一致；负数可能写成 `(1,234)`；先看 `table_units`。
- **评测（Yueyang）**：
  - 页面级 Recall@5 / MRR：FinanceBench 用 `document_id == "fb_" + doc_name` 且 `page_start-1 <= evidence_page_num <= page_end-1`。
  - 消融：`mode="bm25"`、`mode="vector"`、`mode="hybrid", rerank=False`、`mode="hybrid", rerank=True` 四种配置，接口参数相同。
  - 只能在**最终锁定**后用 FinanceBench 题目跑一次；开发阶段请用 `config/dev_queries_sec.json` 和自建问题。
- **FastAPI**：在 app 启动时调用一次 `get_retriever()` 预加载；`resp.to_dict()` 直接作为响应体。检索对象是只读的，可以多线程共用。
  示例：

  ```python
  from fastapi import FastAPI
  from finground_rag import get_retriever

  app = FastAPI()

  @app.on_event("startup")
  def _load():
      get_retriever()              # 加载索引（约 10–20 秒）

  @app.get("/retrieve")
  def retrieve_api(q: str, company: str | None = None, fiscal_year: int | None = None, top_k: int = 5,
                   rerank: bool = True):
      return get_retriever().search(q, company=company, fiscal_year=fiscal_year, top_k=top_k,
                                    rerank=rerank).to_dict()
  ```
- **Docker**：设置 `FINGROUND_WORK_DIR=/data`、`HF_HOME=/models`。镜像构建时执行 `python scripts/setup_data.py --url <数据包地址> --prefetch-models`，
  或挂载数据卷，在 entrypoint 中先运行 `setup_data.py`（已安装时几秒内跳过）。详见 README §3。

## 5. 注意事项

1. **财年口径**：`fiscal_year` 是公司自己的财年。Home Depot 截至 2024-01-28 的年度是 FY2023，NVIDIA 同一截止日是 FY2024；
   NVIDIA 截至 2024-07-28 的 10-Q 属于 FY2025 Q2；P&G 截至 2023-12-31 的 10-Q 属于 FY2024。
   FinanceBench 文档的 `fiscal_year` 是其 `doc_period`。不确定时可以不传 `fiscal_year`，或用 `list_documents()` 查。
2. 公司过滤用 manifest 中的名称匹配（大小写/后缀不敏感，也支持 ticker 和整词前缀如 `"Exxon"`）。
   FinanceBench 文档在 manifest 中没有 ticker，所以对它们只能用公司名（如 `"3M"`、`"Johnson & Johnson"`）。
3. 不要修改 `data/index/` 下的文件；需要重建时运行 `scripts/build_index.py`（相同语料会自动跳过，不会重复添加）。
4. 索引中只有财报（SEC 开发集 14 份 + FinanceBench 84 份），**没有 FinQA**。FinQA 的计算测试应直接使用其自带证据。
