# 数据与许可说明（预建检索数据包）

本仓库的**代码**可按 MIT 许可使用（其中复用的 RAG-Challenge-2 设计思路见 [NOTICE.md](NOTICE.md)）。
**预建检索数据包** `finground_index-v<版本>.tar.gz` 不在 Git 历史中，单独托管，许可如下。

## 数据包包含什么

| 文件 | 内容 | 来源 |
|---|---|---|
| `index/finground_main/chunks.jsonl` | 98 份财报切块后的正文/表格文本 + 元数据（公司、表格类型、财年、页码/定位、来源 URL） | 84 份 FinanceBench 引用的财报 PDF、14 份 SEC EDGAR 10-K/10-Q |
| `faiss.index` | 文本的 384 维嵌入向量（由 BAAI/bge-small-en-v1.5 计算） | 同上（衍生数据） |
| `bm25_weights.npz`, `bm25_vocab.json` | BM25 词项权重与词表 | 同上（衍生数据） |
| `index_info.json`, `bundle_manifest.json` | 构建参数、模型版本、文件 SHA-256 | 本项目 |
| `documents.jsonl` | 每份财报的 ID、公司、期间和官方来源链接 | 本项目 |
| `ATTRIBUTION.md` | 来源与许可声明 | 本项目 |

**不包含**：
- FinanceBench 的题目、答案、justification 和证据标注（评测标签）；
- FinQA；
- 原始 PDF/HTML 文件（可通过 `source_url` 获取，或用 `data_pipeline/` 从官方来源下载）；
- 模型权重、任何密钥和个人信息。

打包脚本 `scripts/package_data.py` 会检查数据包中没有标签字段、没有本地路径，否则拒绝打包。

## 许可判断

| 来源 | 许可 | 对数据包的影响 |
|---|---|---|
| FinanceBench（Patronus AI） | CC BY-NC 4.0（Hugging Face 数据卡；GitHub 仓库没有 LICENSE 文件） | 数据包包含这 84 份财报的文本衍生物，按 CC BY-NC 4.0 再分发：**必须署名、标明修改、仅限非商业用途**。课程项目符合这些条件 |
| 财报本身 | 各公司的文档（10-K/10-Q/8-K 是向 SEC 公开提交的文件，业绩公告由公司公开发布） | 公开可得，但版权仍属于各公司。以非商业研究用途、注明来源的检索索引形式分享，风险较低；不得用于商业用途 |
| SEC EDGAR（14 份开发财报） | 公开记录 | 可以再分发 |
| 模型 | bge-small-en-v1.5（MIT）、bge-reranker-base（MIT）、ms-marco-MiniLM（Apache-2.0） | 不随数据包分发，运行时从 Hugging Face 官方仓库下载 |

结论和建议：
1. 数据包可以作为 **CC BY-NC 4.0** 的衍生数据公开托管（GitHub Release 或 Hugging Face Dataset），并在发布页写明非商业限制和署名。
2. 如果团队或课程不希望公开财报文本，可以改为私有托管：
   - 私有仓库的 Release 下载需要令牌；
   - Hugging Face 私有或 gated 数据集可以把 `FINGROUND_DATA_TOKEN` 设为访问令牌。
   代码两种情况都支持。
3. 完全不再托管时：任何人都可以用 `data_pipeline/` 从官方来源重新下载，再运行 `scripts/parse_documents.py` 和 `scripts/build_index.py` 重建。抽查了 3 份财报（共 1,284 个块），重建结果与发布数据包逐块一致；代价是第一次需要约 80 分钟的 CPU 嵌入时间。

**发布状态**：团队已确认以 CC BY-NC 4.0 公开发布。v1.0.0 托管在 GitHub Release：
<https://github.com/dingyueyang-source/FinGround/releases/tag/data-v1.0.0>
（本仓库代码目前还没有选定开源许可证，许可证文件需要由团队决定后添加。）
