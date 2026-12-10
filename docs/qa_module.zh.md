# FinGround 答案模块 · 交接说明（Linyi → Yueyang / Haozhe）

本模块（`finground_qa/`）接在检索模块后面：**检索 → LLM 提取数字和公式 → Python 计算器计算 → 校验 → 回答或拒答**。
LLM 只负责读证据、找出数字和写公式，**不做任何算术**；所有计算由受限计算器完成，每个数字都要能在引用的页面上找到，否则系统回答 "I don't know"。

## 1. 准备

在检索模块已经能运行的环境里（README §1），只需要设置 LLM 的 key（不要写进代码或提交到 Git）：

```bash
export ANTHROPIC_API_KEY=sk-ant-...    # 我们用的是 Claude（默认模型 claude-haiku-5-5）
# 或者 export OPENAI_API_KEY=sk-...    # OpenAI（默认模型 gpt-4o-mini）
export FINGROUND_LLM_MODEL=...         # 可选：换别的模型
```

没有设置 key 时，系统仍然可以运行，只返回检索到的页面（`status = "retrieval_only"`），适合在没有 key 的电脑上演示。
LLM 的回复会缓存在 `data/llm_cache/`（不进 Git），重复运行同样的问题不再花钱。

macOS 注意：faiss 和 torch 各带一份 OpenMP，同时加载会 segmentation fault。`import finground_qa` 时会自动设置
`OMP_NUM_THREADS=1` 和 `KMP_DUPLICATE_LIB_OK=TRUE`，所以**要先 import finground_qa，再 import finground_rag**。

## 2. 调用

```python
import finground_qa                      # 先 import（见上面的 macOS 注意）
from finground_qa import FinGroundQA

qa = FinGroundQA()                       # 加载检索索引（约 10–20 秒），只需一次
r = qa.answer("What was 3M's capital expenditure in FY2018?")
print(r.status, r.answer)                # answered / refused / retrieval_only
r.to_dict()                              # 可直接作为 FastAPI 的响应体
```

命令行：`python scripts/ask.py "What were Procter & Gamble's net sales in fiscal 2023?"`（加 `--json` 看完整结果）。

`answer()` 参数：`company`、`fiscal_year`、`filing_type`、`document_id`、`dataset`（同检索模块）；`top_k`（默认 6）；
`mode`（hybrid / bm25 / vector）；`rerank`（默认 True）；`auto_filters`（默认 True：从问题里识别公司和年份）；
`use_llm`（False 时只做检索）。

## 3. 返回字段（`QAResult`）

| 字段 | 含义 |
|---|---|
| `status` | `answered`、`refused`（拒答）、`retrieval_only`（没有 LLM） |
| `answer` | 一句可直接展示的回答，含计算过程和出处；拒答时以 "I don't know:" 开头 |
| `value`, `unit` | 数值答案（由计算器算出）和单位 |
| `formula`, `calculation` | LLM 写的公式，和代入数字后的计算式 |
| `values` | 每个提取的数字：名称、数值、单位、期间、证据编号、原文引用、`verified`（是否在页面上找到） |
| `citations` | 引用的证据：文档、页码位置、下载链接 |
| `checks` | 校验结果：`errors`（有就拒答）、`warnings` |
| `refusal_reason` | 拒答原因：`no evidence retrieved` / `evidence insufficient` / `checks failed` / `llm error` |
| `filters` | 实际使用的检索过滤条件（含自动识别的公司、年份） |
| `evidence` | 给 LLM 看的全部证据块 |
| `llm` | 模型、调用次数、是否命中缓存、每次尝试的校验错误 |
| `timings_ms` | 检索、LLM、总耗时 |

## 4. 工作流程

1. **过滤**：从问题中识别公司（名称、常见简称、ticker）和年份；问题里有完整日期（如 "quarter ended December 31, 2023"）时，按财报的截止日期匹配（财年和自然年不同：P&G 截至 2023-12-31 的季度属于 2024 财年）；如果没有该年份的财报，就用之后两年内最近的财报（新财报包含往年对比数据）。用户传入的参数优先。
2. **检索**：`get_retriever().search()`，默认 hybrid + rerank，取前 6 个证据块，编号 E1–E6。
3. **提取**（`prompts.py`）：LLM 返回 JSON：是否能回答、每个数字（原样数值、单位、期间、证据编号、原文引用）、公式、结果单位；文字题返回简短回答和引用。
4. **校验**（`checks.py`）：引用的证据存在；每个数字确实出现在所引用的证据中（忽略正负号和千分位，允许百万/十亿换算和百分比/小数换算）；单位和表格单位一致；公式只用已提取的变量且能计算；文字回答必须有引用。
5. **自我修正**：校验失败时，把错误发回给 LLM 再试一次（Module 11 的 generate–verify–revise）。仍失败就拒答。
6. **计算**（`calculator.py`）：用 Python `ast` 解析公式，只允许数字、变量、`+ - * / **`、括号和 `abs/round/min/max/avg`，不调用 `eval()`。

## 5. 评测脚本（答案模块部分）

结果和分析见 `reports/qa/RESULTS.md`（英文，可直接用于报告）。

| 脚本 | 内容 | 需要 |
|---|---|---|
| `scripts/check_calculator_finqa.py` | 不用 LLM：把 FinQA 标注的计算程序转成"完美提取"，检验计算器、校验和评分规则 | FinQA 数据 |
| `scripts/eval_finqa_calc.py --n 200` | FinQA 计算测试（用 FinQA 自带证据）：**LLM 直接算** vs **提取 + 计算器 + 校验** | FinQA + LLM key |
| `scripts/eval_qa_dev.py` | 开发集端到端：20 道可回答的 SEC 题 + 30 道无法回答的题（`config/qa_unanswerable.json`），算准确率、误拒率、正确拒答率 | LLM key |
| `scripts/eval_financebench.py --final-test` | **最终测试**（FinanceBench 150 题，只跑一次）：closed-book、basic RAG、FinGround 对比，加消融（去掉 rerank / 校验 / 计算器 / 过滤）；检索命中率；数字题自动判分；生成 `grading.csv` 供人工判分 | LLM key |

FinQA 数据：`python data_pipeline/scripts/download_finqa.py`。结果写到 `reports/qa/`。
评分规则（proposal 固定）：金额和比率相对误差 ≤ 1%（真实值在 −1 到 1 之间时绝对误差 ≤ 0.01）；百分比 ≤ 0.1 个百分点（`finground_qa/metrics.py`）。
**FinanceBench 150 题只在最终锁定后跑一次**，开发阶段不要用。

不用 LLM 的检查结果：FinQA 测试集 1,088 道可转换的题，计算结果全部与标准答案一致，校验误报 1 道（该题公式只有常数、没有提取数字）。

## 6. API 和 Docker（下一阶段提交，代码已写好）

FastAPI 服务在 `app/main.py`，打开首页就是给非技术观众用的演示网页（`app/static/index.html`），`/docs` 是自动生成的 API 文档。

| 接口 | 作用 |
|---|---|
| `GET /` | 演示网页：输入问题，显示答案、计算过程、用到的数字（是否在页面上找到）、出处链接 |
| `GET /health` | 索引和 LLM 状态 |
| `POST /ask` | 问答：`{"question": "...", "company": null, "fiscal_year": null, "top_k": 6, "rerank": true}` |
| `GET /retrieve?q=...` | 只做检索，返回证据块和页码 |
| `GET /documents` | 索引里的 98 份财报 |
| `POST /calculate` | 单独使用受限计算器：`{"formula": "a / b * 100", "variables": {"a": 1, "b": 4}}` |

本地运行：

```bash
uv pip install -r requirements-api.txt
uvicorn app.main:app --port 8000          # 打开 http://127.0.0.1:8000
```

Docker（索引和模型在构建时下载进镜像，运行时不需要联网下载）：

```bash
docker build -t finground .
docker run --rm -p 127.0.0.1:8001:80 -e ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY" finground
# 打开 http://127.0.0.1:8001 （演示网页）或 http://127.0.0.1:8001/docs
```

镜像默认用 MiniLM 重排模型（小、快）；要用评测时的 bge-reranker-base：`docker build --build-arg RERANK_MODEL=BAAI/bge-reranker-base -t finground .`。
不传 key 也能运行，只返回检索到的页面（`status = "retrieval_only"`）。

## 7. 测试

`python -m pytest -q tests/test_qa_calculator_checks.py tests/test_qa_pipeline.py`：35 项，不需要索引或 API key
（用假检索器和脚本化的 LLM 测试完整流程：正常回答、校验失败后自我修正、拒答、无证据、无 LLM、文字题、公司和年份识别）。
