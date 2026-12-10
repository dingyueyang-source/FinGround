# FinGround_rag — 英文财报检索模块

APANPS5560 Group 14 · FinGround。本模块实现 **财报解析 → 切块 → BM25 + FAISS 混合检索（RRF）→ Cross-encoder 重排**，
通过 `retrieve()` 返回带来源的证据块，供答案生成、计算、校验和评测模块使用。
这是 FinGround 的检索模块，不包含答案生成、计算器、拒答、评测和前端。

- 组员调用说明：[HANDOFF.md](retrieval_api.zh.md)
- 数据与许可：[DATA_LICENSE.md](../DATA_LICENSE.md)
- 复用与第三方声明：[NOTICE.md](../NOTICE.md)
- 报告：
  - Phase 2 执行与测试：[reports/EXECUTION_REPORT.md](../reports/EXECUTION_REPORT.md)
  - 跨机器复现测试：[reports/REPRODUCIBILITY_TEST.md](../reports/REPRODUCIBILITY_TEST.md)

## 1. 快速开始（另一台电脑，约 10 分钟，不需要重新嵌入）

预建索引（53,678 个 chunk，98 份财报）不在 Git 里，以带版本的数据包单独托管，由 `scripts/setup_data.py` 下载、校验并安装。
需要 Python 3.11+（已在 3.12 上测试）。不需要 GPU，也不需要任何 API Key。

**Windows（PowerShell）**

```powershell
git clone https://github.com/dingyueyang-source/FinGround.git
```

```powershell
cd FinGround; python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python.exe scripts\setup_data.py --smoke-test
```

```powershell
.venv\Scripts\python.exe -c "from finground_rag import retrieve; [print(c.rank, c.company, c.fiscal_year, c.locator) for c in retrieve('Boeing net cash provided by operating activities in 2022', company='Boeing', fiscal_year=2022, top_k=3, rerank=False)]"
```

**Linux / macOS**

```bash
git clone https://github.com/dingyueyang-source/FinGround.git && cd FinGround
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/setup_data.py --smoke-test
```

`setup_data.py` 的工作：
1. 读取代码中固定的数据版本（`finground_rag/resources/data_release.json`）。
2. 检查 `data/index/finground_main` 是否已安装同一版本；已安装就跳过下载。
3. 下载数据包，支持重试和断点续传。
4. 校验整个压缩包的 SHA-256，解压时防止路径穿越，再逐个校验文件的 SHA-256。
5. 加载索引并核对语料指纹。

如果目录里已有其他版本或本地构建的索引，脚本会拒绝覆盖（退出码 2），需要加 `--force`，旧目录会改名保留为备份。
查询时不会解析财报，也不会重新生成嵌入。

> 数据包 v1.0.0 已发布在 GitHub Release：<https://github.com/dingyueyang-source/FinGround/releases/tag/data-v1.0.0>，`setup_data.py` 会自动从这里下载。
> 其他获取方式（同样做 SHA-256 校验，内容不一致会被拒绝）：
> - 镜像地址：`python scripts/setup_data.py --url <地址>`，或设置环境变量 `FINGROUND_DATA_URL`。
> - 本地文件：`python scripts/setup_data.py --archive <路径>\finground_index-v1.0.0.tar.gz`。

首次查询会从 Hugging Face 下载模型：嵌入模型 bge-small 约 130 MB，默认重排模型 bge-reranker-base 约 1.1 GB。
可以用 `--prefetch-models` 提前下载。下载完成后可设置 `HF_HUB_OFFLINE=1` 离线运行。

其他命令：
- `python scripts/setup_data.py --verify-only`：重新计算已安装文件的哈希，不做任何修改。
- 环境变量（可选，见 `.env.example`）：`FINGROUND_WORK_DIR`（数据目录）、`FINGROUND_RERANK_MODEL`、`FINGROUND_DATA_TOKEN`（私有镜像的令牌，不会写入日志）。

作为依赖安装（让其他项目直接 `import finground_rag`）：在仓库目录执行 `pip install -e .`，
并把 `FINGROUND_WORK_DIR` 设为数据目录（默认是仓库内的 `data/`）。

## 2. 调用

```python
from finground_rag import retrieve, get_retriever

chunks = retrieve("What were Caterpillar's total sales and revenues in Q2 2024?",
                  company="Caterpillar", fiscal_year=2024, filing_type="10-Q", top_k=5)
for c in chunks:
    print(c.rank, c.document_id, c.locator, c.table_units, c.source_url)
    print(c.text[:300])

resp = get_retriever().search("total deposits", company="Bank of America", top_k=5, rerank=False)
resp.to_dict()      # 可直接 JSON 序列化：results / warnings / candidates / timings_ms / index_info
```

参数、返回字段、异常类型和接入方式见 [HANDOFF.md](retrieval_api.zh.md)。

## 3. Docker / 部署建议

- 数据目录：设置 `FINGROUND_WORK_DIR=/data`，索引安装到 `/data/index/finground_main`；模型缓存：设置 `HF_HOME=/models`。
- 两种做法：
  - **把数据打进镜像**：在 Dockerfile 中执行 `RUN python scripts/setup_data.py --url "$DATA_URL" --prefetch-models`。镜像增加约 1.6 GB，容器启动后可以离线运行（`HF_HUB_OFFLINE=1`）。
  - **使用数据卷**：挂载 `/data` 和 `/models`，在 entrypoint 中先运行 `python scripts/setup_data.py`（已安装时几秒内跳过），再启动应用。
- Linux 镜像请先安装 CPU 版 torch（见上面的命令），否则会下载数 GB 的 CUDA 包。
- 在 FastAPI 的 startup 事件中调用一次 `get_retriever()` 预加载（约 10–20 秒；加载默认重排模型后进程内存实测约 2.6 GB）。检索对象只读，可以多线程共用。

## 4. 发布数据包（维护者）

1. 打包（不重新解析、不重新嵌入；同一索引重复打包得到字节完全相同的文件）：
   `python scripts/package_data.py --version 1.0.0`，生成 `dist/finground_index-v1.0.0.tar.gz` 和 `.sha256`，并更新 `finground_rag/resources/data_release.json`。
2. 托管：推荐 **GitHub Release**。单个文件上限 2 GB，本数据包 113 MB；通过标签固定版本，地址长期有效。示例：
   `gh release create data-v1.0.0 dist/finground_index-v1.0.0.tar.gz dist/finground_index-v1.0.0.tar.gz.sha256 --repo dingyueyang-source/FinGround --title "FinGround index data v1.0.0" --notes-file DATA_LICENSE.md`
   备选：Hugging Face Dataset 仓库（私有或 gated 时配合 `FINGROUND_DATA_TOKEN`）。
3. 写入地址：`python scripts/package_data.py --version 1.0.0 --url https://github.com/dingyueyang-source/FinGround/releases/download/data-v1.0.0/finground_index-v1.0.0.tar.gz`。
   文件内容不变，只更新 manifest 中的 `urls`。然后提交 `data_release.json`。
4. 许可：数据包按 CC BY-NC 4.0 分发（FinanceBench 衍生数据），发布前请确认团队同意，详见 [DATA_LICENSE.md](../DATA_LICENSE.md)。

## 5. 完整重建（实验复现，可选）

1. 从官方来源下载原始数据（FinanceBench 固定 commit 和 SEC EDGAR），见 [data_pipeline/README.md](../data_pipeline/README.md)：
   - `python -I data_pipeline/scripts/download_financebench.py`
   - `$env:SEC_USER_AGENT="Your Name you@example.edu"; python -I data_pipeline/scripts/download_sec_edgar.py`
   - `python -I data_pipeline/scripts/build_manifest.py`
2. `python -I scripts/parse_documents.py`：解析并切块 98 份财报，约 2 分钟。结果和错误写入 `data/parse_log.jsonl`，失败不会被静默跳过。
3. `python -I scripts/build_index.py`：生成嵌入并建立 FAISS + BM25 索引，CPU 约 80 分钟。向量按内容哈希缓存，语料不变时再次运行会跳过。
   Windows 一键：`powershell -ExecutionPolicy Bypass -File scripts\build_all.ps1`。

原始数据默认位置：`FINGROUND_DATA_DIR`，如果同级目录 `../FinGround_data` 存在就用它，否则用 `data/source_data`。
重建出的切块与发布数据包一致（抽查 3 份财报 1,284 块，逐块相同），语料指纹相同。

## 6. 架构与设计取舍

```
manifest.csv ──► documents.py (元数据全部来自 manifest)
FinanceBench PDF ──► parsing/pdf_parser.py   PyMuPDF 版面重建：行列对齐表格、去页眉页脚和目录、Item 章节、物理页码与印刷页码分开
SEC 10-K/10-Q HTML ► parsing/html_parser.py  去隐藏 XBRL、按分页段记录印刷页码、合并拆开的 $ ( ) % 单元格
                  ▼ chunking.py    章节/段落切块（≤480 token），表格整行切块并在每块重复表头和单位
                  ▼ index_store.py FAISS IndexFlatIP（bge-small-en-v1.5，384 维）+ 稀疏 BM25，行号一一对应，加载时校验
                  ▼ retrieval.py   元数据过滤 → BM25 top-50 + 向量 top-50 → RRF（k=60）
                  ▼ reranking.py   cross-encoder（bge-reranker-base）重排融合后的前 30 个（可关闭）
                  ▼ api.py         retrieve() / FinGroundRetriever.search() → EvidenceChunk
```

| 环节 | 选择 | 理由 |
|---|---|---|
| PDF 解析 | PyMuPDF + 自写版面重建 | 旧项目使用的 Docling 在 CPU 上实测 3.3 秒/页（12,013 页约 11 小时）；PyMuPDF 约 2 毫秒/页。Boeing 2022 现金流量表的重建结果与 Docling 逐行一致 |
| Embedding | `BAAI/bge-small-en-v1.5`（384 维，本地运行） | 英文检索效果好；CPU 约 80 分钟即可嵌入全部语料；查询加 BGE 检索指令；向量归一化后内积即余弦相似度 |
| BM25 | 稀疏矩阵实现的 Okapi BM25（k1=1.5，b=0.75） | 公式与 `rank_bm25` 一致（有测试验证），全库查询只需几毫秒；分词适配财报文本 |
| 融合 | Reciprocal Rank Fusion，k=60 | 只用名次，不把 BM25 分数和余弦相似度直接相加 |
| 重排 | `BAAI/bge-reranker-base`（批大小 4，可更换） | 在 20 道 SEC 开发问题上，只有它在 hit@1、hit@5、MRR 上都超过不重排；代价是 CPU 每次查询约 7 秒。更快的选择：MiniLM（约 1 秒）或 `rerank=False`（20–60 毫秒） |

## 7. 测试

```powershell
.venv\Scripts\python.exe -m pytest -q
```

共 51 项：
- 在全新克隆中（已运行 `setup_data.py`，没有原始财报），需要原始财报或解析中间结果的 7 项解析/重建测试会自动跳过，其余 44 项运行（已在独立目录实测：44 passed，7 skipped）。
- 测试中的重排使用小模型 MiniLM，避免为了测试下载 1.1 GB 的模型。

其他脚本：
- `scripts/run_examples.py`：真实查询样例，输出到 `reports/retrieval_examples.md`。
- `scripts/run_dev_eval.py`：20 道 SEC 开发问题上的各模式对比。
- `scripts/check_dev_queries.py`：检查开发题的期望证据确实在对应财报中。
- `scripts/inspect_chunks.py`：打印切块统计和样本。

## 8. 数据隔离

- 检索库只包含财报（SEC 开发集 + FinanceBench PDF），**不含 FinQA**。
- 检索代码不读取 FinanceBench 的题目、答案或证据；`tests/test_leakage_guards.py` 会扫描源码进行检查。
- 数据包打包时会检查没有标签字段。
- `data_pipeline/download_financebench.py` 会把测试题下载到原始数据目录的 `splits/test_final`（只供最终评测使用），检索代码不会读取它们。

## 9. 目录

```
FinGround_rag/
├── finground_rag/          源码包（config, documents, parsing/, chunking, corpus, bm25, embedding, index_store,
│   └── resources/          retrieval, reranking, api, data_release）；data_release.json = 固定的数据版本与校验值
├── scripts/                setup_data（下载安装）/ package_data（打包）/ parse_documents / build_index / build_all.ps1 /
│                           run_examples / run_dev_eval / check_dev_queries / inspect_chunks / corpus_stats
├── data_pipeline/          从官方来源下载原始财报的脚本（Phase 1 脚本副本，仅完整重建时使用）
├── tests/                  pytest
├── config/                 dev_queries_sec.json（SEC 开发问题）
├── reports/                执行与测试报告、复现测试、检索示例、开发集评估
├── data/                   运行数据（索引、下载、解析结果）— 不提交 Git
├── pyproject.toml  requirements.txt  requirements-lock.txt  .env.example  .gitignore
└── README.md  HANDOFF.md  DATA_LICENSE.md  NOTICE.md
```
