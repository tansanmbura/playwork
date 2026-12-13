---
title: RAG 知识整理（48 期课件合并）
aliases:
  - RAG
  - 检索增强生成
  - RAG 知识整理
tags:
  - 大模型/RAG
  - 课件笔记
  - 48期
source:
  - RAG1.ipynb
  - RAG2.ipynb
  - RAG3.ipynb
created: 2026-12-13
updated: 2026-12-13
doc-version: 2026-12
---

# RAG 知识整理（48 期课件合并 · 2026-12 更新版）

> [!info] 关于这份笔记
> **来源**：`RAG1.ipynb`（概念与流程）、`RAG2.ipynb`（LangChain 全链路）、`RAG3.ipynb`（Milvus / 混合检索 / 重排 / RAGAS 评估）
> **整理原则**：① 合并三份课件的重复内容并重排为一条主线；② 纠正原文错误（不只是"过时"）；③ **剔除已经失效或已落后一代的内容**，换成当前写法；④ 补齐课件没讲、但今天必须知道的部分。
> **标注约定**：✅ 保留原课件结论 ｜ ✏️ 已修正（原文有错或参数无效）｜ ❌ 已淘汰（见 [[#11. 已淘汰内容清单（必须停止使用）|§11 淘汰清单]]）

## 目录

- [[#0. 先看结论：这份课件需要改动的 10 件事|0. 先看结论]]
- [[#1. RAG 是什么|1. RAG 是什么]]
- [[#2. 端到端流程|2. 端到端流程]]
- [[#3. 数据接入：加载与解析|3. 数据接入]]
- [[#4. 切块（Chunking）|4. 切块]]
- [[#5. 向量化（Embedding）|5. 向量化]]
- [[#6. 向量数据库|6. 向量数据库]]
- [[#7. 检索|7. 检索]]
- [[#8. 生成：从 Prompt 到 Agent|8. 生成]]
- [[#9. 评估|9. 评估]]
- [[#10. 常见问题与优化清单|10. 常见问题与优化清单]]
- [[#11. 已淘汰内容清单（必须停止使用）|11. 已淘汰内容清单]]
- [[#12. 2026 年应补齐的知识（课件没有，但面试/落地都会问）|12. 2026 年应补齐的知识]]
- [[#13. 一页速查：最小可运行骨架（已按 2026 写法修正）|13. 一页速查]]
- [[#14. 自测 20 题（检验是否真的掌握）|14. 自测 20 题]]
- [[#附录 A：本整理与原始课件的对应关系|附录 A]]
- [[#附录 B：依赖版本对照（2026-12）|附录 B]]
- [[#附录 C：参考链接|附录 C]]

> [!tip] 三种读法
> **速览**：[[#0. 先看结论：这份课件需要改动的 10 件事|§0 十条结论]] → [[#13. 一页速查：最小可运行骨架（已按 2026 写法修正）|§13 最小骨架]]
> **系统学**：§1 → §9 顺序读，正文里的 ✅ / ✏️ / ❌ 标记就是与课件的差异点
> **改代码**：直接翻 [[#11. 已淘汰内容清单（必须停止使用）|§11 淘汰清单]]，A 级 10 条会报错或静默失效，必须改

---

## 0. 先看结论：这份课件需要改动的 10 件事

| # | 课件原样 | 问题 | 现在应该怎样 |
|---|---|---|---|
| 1 | "使用文本嵌入模型（如 GLM）""大模型（如 QWEN2）" | 举例落后两代 | Qwen3-Embedding / bge-m3；LLM 用 Qwen3.5、DeepSeek、GLM-4.6 级 |
| 2 | "RAG 避免了幻觉""确保获取最新信息" | 绝对化，与事实不符 | RAG 降低幻觉、提升时效，但**不消除**；要靠评估与拒答兜底 |
| 3 | `langchain_community.vectorstores.Chroma` | 集成包已拆分 | `langchain_chroma`（≥1.0） |
| 4 | `UnstructuredWordDocumentLoader` | 迁移到独立包 | `langchain_unstructured.UnstructuredLoader` |
| 5 | `separators=["(?<=\。！？ )"]` 未开 `is_separator_regex` | **正则被当字面量，等于没生效** | 加 `is_separator_regex=True` |
| 6 | `ChatOllama(..., url="http://...")` | 参数名错误，静默不生效 | `base_url=` |
| 7 | 建库用 `qwen3-embedding:0.6b`（1024 维），查询用 `nomic-embed-text`（768 维） | 两模型维度/空间不同，检索结果不可信 | 写入与查询必须同一模型、同一版本、同一维度 |
| 8 | `pymilvus==2.5.10`、`bge-reranker-large` | 落后一个大版本 / 两代模型 | Milvus 3.0.x 或 2.6.x；`bge-reranker-v2-m3` / Qwen3-Reranker |
| 9 | RAGAS 用 0.3 的 `evaluate()` 思路 | 0.4 已换架构 | `llm_factory` + `ragas.metrics.collections` + `experiment()` |
| 10 | 全篇只讲"切块→向量→拼接"三段式 | 这只覆盖 Naive RAG | 补 Advanced / Modular / Agentic RAG 与评估闭环 |

---

## 1. RAG 是什么

### 1.1 定义（保留）

**RAG（Retrieval-Augmented Generation，检索增强生成）**：在生成前先从外部知识库检索相关内容，把检索结果作为上下文拼进 Prompt，再让 LLM 基于这段上下文作答。由 Facebook AI Research（FAIR）在 2020 年的论文 *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* 提出。

一句话：**把"记忆"从模型参数里搬到一个可更新、可审计、可删除的外部库中。**

### 1.2 三个"检索 / 增强 / 生成"的主语（保留，这是课件讲得最好的地方）

- **检索**：从知识库中找出与问题相关的片段（chunk）。目的是给生成准备"证据"。
- **增强**：把检索到的片段拼进 Prompt，**增强的是 Prompt，不是模型**。
- **生成**：LLM 拿着被增强过的 Prompt 生成答案。**生成答案的是 LLM，不是知识库。**

> [!quote] 课件原话
> 课件原话："谁增强了谁，谁生成了答案，主语很重要。"——记住这句，能避免 90% 的概念混乱。


### 1.3 为什么要 RAG（✏️ 重新表述）

课件列了"知识截止 / 幻觉 / 数据安全"三条，方向对，但表述需要收一收：

| 动机 | 课件说法 | 更准确的说法 |
|---|---|---|
| 知识截止 | "模型知识仅限于训练数据" ✅ | 正确。RAG 把知识更新成本从"重训"降为"重新入库" |
| 幻觉 | "RAG 避免了幻觉" ❌ | **RAG 只是把幻觉从"编造事实"降级为"误用证据"**：检索错了、上下文被污染、模型不忠于上下文，照样幻觉。所以必须有 Faithfulness 类指标与"无答案就说无答案"的兜底 |
| 私有数据 | "敏感信息泄露风险" ✅ | 正确。企业数据不入模，只入检索库，还能做权限过滤与删除（合规刚需） |
| 可溯源 | 课件未提 | 答案可回指原文片段，是 RAG 在 to B 场景真正的杀手锏 |
| 成本 | 课件未提 | 相比微调，RAG 的迭代周期是"小时级"而非"周级" |

### 1.4 RAG vs 微调 vs 长上下文（课件缺失，必须补）

| 维度 | RAG | 微调（SFT/LoRA） | 长上下文直塞 |
|---|---|---|---|
| 解决什么 | 知识新鲜度、可溯源、权限 | 风格、格式、领域语感、固定任务 | 单次任务内的大材料理解 |
| 知识更新 | 重新入库即可 | 重新训练 | 重新塞 |
| 幻觉 | 中（受检索质量约束） | 低（但会"背错"） | 中（中间信息易丢失） |
| 成本 | 存储 + 检索 + 少量 token | 训练 + 推理 | **token 成本随材料线性增长** |
| 适合 | 企业知识库、客服、文档问答 | 语气/格式/分类器 | 长文档一次性总结、代码库问答 |

**结论**：三者不是替代关系。工程上常见组合是「RAG 供事实 + 微调供风格 + 长上下文处理单篇长材料」。

### 1.5 RAG 的四代演进（课件只讲了第一代）

| 代际 | 特征 | 瓶颈 |
|---|---|---|
| **Naive RAG**（课件主体） | 固定切块 → 向量检索 top-k → 拼 Prompt | 切块粗暴、单路召回、无重排、无评估 |
| **Advanced RAG** | 检索前（查询改写/扩展/路由）+ 检索后（融合/重排/压缩） | 仍需人工编排流程 |
| **Modular RAG** | 检索、记忆、路由、融合模块化可插拔 | 模块组合爆炸，调参成本高 |
| **Agentic RAG**（2025 后主流） | 检索变成 Agent 的一个工具，自主决定"要不要查、查几次、换什么词、够不够" | 延迟与成本上升，需要评测与预算控制 |

本课件的 RAG2/RAG3 其实已经踩在 Advanced RAG 上（混合检索、多查询、重排），只是没有把这个"代际"讲出来。整理时我按这条线重排。

---

## 2. 端到端流程

![[rag-flow.png]]

**离线（建库，可批处理、可慢）**

```
文档 → 解析(布局/表格/OCR) → 清洗 → 切块 → 元数据 → 向量化 → 入库(向量+原文+元数据+索引)
```

**在线（问答，要快）**

```
问题 → 查询理解(改写/扩展/路由) → 多路召回(稠密+稀疏) → 融合(RRF/加权) → 重排(Cross-Encoder)
     → 上下文组装(去重/排序/截断/编号) → Prompt → LLM 生成 → 后处理(引用/校验/拒答)
```

![[rag-pipeline-modules.png]]

LangChain 把左侧拆成五个可替换组件（课件 RAG2 [[#1. RAG 是什么|§1]]，✅保留）：

| 组件 | 职责 | 对应 LangChain |
|---|---|---|
| Document Loader | 从各种来源加载文档 | `langchain_community.document_loaders` / `langchain_unstructured` |
| Text Splitter | 切块 | `langchain_text_splitters` |
| Embedding | 文本 → 向量 | `langchain_ollama` / `langchain_openai` / `langchain_huggingface` |
| Vector Store | 存储与相似度检索 | `langchain_chroma` / `langchain_milvus` / `langchain_qdrant` |
| Retriever | 统一检索接口 | `as_retriever()` / `BM25Retriever` / `EnsembleRetriever` |

> [!tip] 关键认知（经验法则）
> RAG 的效果大约 **70% 由数据侧决定**（解析、切块、元数据），20% 由检索策略（混合+重排），10% 由 Prompt。课件把 80% 的篇幅给了代码 API，复习时要把重心拨回来。


---

## 3. 数据接入：加载与解析

### 3.1 加载器选型（✏️ 更新）

| 格式 | 课件用的 | 现在建议 | 说明 |
|---|---|---|---|
| 纯文本 PDF | `PyMuPDFLoader` | `PyMuPDFLoader` ✅ | 快、带页码元数据，适合文字型 PDF |
| 版式复杂 PDF（多栏/表格/公式） | `PyMuPDFLoader` | `pymupdf4llm` / **MinerU** / **docling** | 直接抽文本会丢表格结构和阅读顺序，这是 RAG 最大的隐形坑 |
| 扫描件 PDF | （未覆盖） | MinerU / PaddleOCR-VL / VLM 解析 | 必须有 OCR，否则入库的是空文本 |
| Word | `UnstructuredWordDocumentLoader` ❌ | `langchain_unstructured.UnstructuredLoader` | 旧类已迁移到独立包 |
| Word（极简） | `Docx2txtLoader` | 保留，但注意依赖 | `Docx2txtLoader` 依赖的是 **`docx2txt`**，不是 `python-docx`（课件注释有误） |
| Markdown | （未覆盖） | `UnstructuredMarkdownLoader` / 直接按标题切 | 结构化最好，别浪费 |
| HTML | （未覆盖） | `UnstructuredHTMLLoader` / `trafilatura` | 先去导航/页脚 |
| Excel | （未覆盖） | `UnstructuredExcelLoader` / `pandas` + 行转文本 | 表格要转成"一句话一条记录" |

> [!danger] 淘汰
> "PyMuPDFLoader 是 PDF 解析器中速度最快的一种"。
> 速度早不是唯一指标，**解析质量**才是。PyMuPDF 抽双栏论文会把左右栏串行；抽表格会丢合并单元格。2026 年的默认动作是：**先判断 PDF 类型，再选解析器**，并对解析结果做一次目检。


### 3.2 用 Unstructured 保留结构（✅ 保留，✏️ 改导入）

```python
# pip install "unstructured[docx]" langchain-unstructured
from langchain_unstructured import UnstructuredLoader

docs = UnstructuredLoader("./峨眉山讲解词.docx", mode="elements").load()
# mode: single(整篇) / elements(按元素) / paged(按页)
# lazy_load() 返回生成器，大文件用这个
```

`elements` 模式下每个 `Document` 多出 `category` 字段，**必须过滤**：

![[unstructured-categories.png]]

```python
SKIP = {"Header", "Footer", "PageNumber"}      # 明确无用的才过滤
docs = [d for d in docs if d.metadata.get("category") not in SKIP]
# Title / NarrativeText / ListItem / Table / UncategorizedText 一律保留，
# 再由"长度阈值"兜底过滤，避免误杀正文。
```

> [!success] 保留
> 课件的过滤策略（只删 Header/Footer/PageNumber，把 UncategorizedText 留着靠长度兜底）是对的，✅ 保留。很多人一上来就只保留 `NarrativeText`，结果表格全丢。


### 3.3 数据清洗（✅ 保留，✏️ 降级为"兜底"）

课件给的三套方案都还能跑：正则、`jionlp`、`clean-text`。但要摆正位置：

- **结构在解析阶段保留**（标题、段落、表格），清洗只负责删"确定是噪声"的东西。
- 正则合并排版折行是**中文 PDF 的刚需**（`造\n成` → `造成`），这段建议原样保留：

```python
import re

def clean_pdf_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 汉字之间被排版折断 → 合并
    text = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", text)
    # 中文标点后的折行 → 合并
    text = re.sub(r"(?<=[，。；：！？、）」』])\n(?=[\u4e00-\u9fff])", "", text)
    # 多空行压成段落分隔
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
```

- `jionlp`：`jio.clean_text` 一键去 HTML/URL/邮箱/电话，中文分句 `jio.split_sentence` 做 chunk 很好用。✅ 保留。
- `clean-text`：英文场景好用；**对中文按空白分词，能力有限**，不要指望它处理中文标点与断行。✏️ 降级为"可选"。

> [!note] 课件 bug
> `clean-text` 那格定义了 `clean_documents_advanced()` 却**从未调用**，最后 `print(cleaned_documents[0])` 打印的还是上一个 cell 的变量。要用就 `cleaned_documents = clean_documents_advanced(documents)`。


> [!warning] 安全
> 课件里注释掉的 `api_key="sk-eb70..."` 属于硬编码密钥，**整理版已删除**。真实项目用环境变量（`.env` + `python-dotenv`），且不要提交到 Git。


---

## 4. 切块（Chunking）

### 4.1 为什么要切（✅ 保留）

- 单篇文档长度普遍超过模型上下文，或塞进去成本不可接受；
- 检索的**原子单位是 chunk**，返回 k 个 chunk 作为"参考书页"；
- chunk 太大 → 检索不精准、噪声多、成本高；chunk 太小 → 语义不完整、答案被切断。

课件总结的两条缺陷很准：**粒度矛盾** + **答案跨块**。这两条正是后面所有高级技巧要解决的问题（见 [[#4.6 2026 年的切块实践（课件没有，但必须知道）|§4.6]] 与 [[#7.6 上下文组装（课件只在"上下文融合"一句带过，这里是效果分水岭）|§7.6]]）。

### 4.2 两个核心参数（✅ 保留）

| 参数 | 含义 | 经验值 |
|---|---|---|
| `chunk_size` | 单块最大长度（字符或 token） | 中文 300–600 字；token 计 200–500 |
| `chunk_overlap` | 相邻块重叠长度 | `chunk_size` 的 10%–30% |

### 4.3 切分器对比（✅ 保留，✏️ 补"什么时候用"）

| 切分器 | 切分依据 | 适用 |
|---|---|---|
| `RecursiveCharacterTextSplitter` | 按分隔符优先级递归降级 | **默认首选**，通用文本 |
| `CharacterTextSplitter` | 单一分隔符 | 格式规整的日志/代码 |
| `TokenTextSplitter` | 直接按 token 数硬切 | 需要严格控制 token 预算时 |
| `RecursiveCharacterTextSplitter.from_tiktoken_encoder()` | 递归切 + token 计数 | **最推荐**：语义优先、token 兜底 |
| `MarkdownHeaderTextSplitter` | 按 `#`/`##` 标题 | 手册、Wiki、课程笔记 |
| `SemanticChunker` | 相邻句向量距离 | 话题跳跃明显的长文（离线跑，贵） |
| `Language` / `NLTKTextSplitter` / `SpacyTextSplitter` | 语法句边界 | 英文/代码；中文用 `jionlp` 分句更省事 |

### 4.4 ✏️ 中文切块的正确写法（课件这里有个静默失效的 bug）

课件写的是：

```python
# ❌ 原样：正则写进了 separators，但没开 is_separator_regex
RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],
    chunk_size=500, chunk_overlap=70,
)
```

`is_separator_regex` 默认 `False`，于是 `"(?<=\。！？ )"` 被当成**普通字符串**去找，永远匹配不到，切分实际退化成"按空格/按字符硬切"。正确写法：

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75,                 # 15%
    separators=[r"\n\n", r"\n", r"(?<=[。！？；])", r"(?<=[，,])", r" ", r""],
    is_separator_regex=True,          # ★ 关键
    add_start_index=True,             # ★ 记录块在原文的偏移，方便溯源
)
chunks = splitter.split_documents(docs)
```

> [!warning] 参数提醒
> 另外：课件多处用 `chunk_size=50 / chunk_overlap=10`。用于**演示**没问题，直接搬到项目里就是灾难——一句话一个块，检索到的碎片拼不出答案。中文正文起步 300–500 字。


### 4.5 语义切块：SemanticChunker 的原理（✅ 保留，讲得很清楚）

按"相邻句子的向量距离"找话题跳变点：

1. 先按句号/换行切成句子；
2. 对每对相邻句子算余弦距离 `1 - cos(a, b)`；
3. 取所有距离的**第 N 百分位**作为阈值；
4. 距离超过阈值的位置切开。

```
距离: [0.05, 0.72, 0.08, 0.65]
第 95 百分位阈值 ≈ 0.71
0.72 > 0.71  → 切
其余 < 0.71  → 不切
```

**阈值语义**：`breakpoint_threshold_amount` 越大 → 阈值越高 → 切得越少；越小 → 切得越碎。

```python
from langchain_experimental.text_splitter import SemanticChunker

splitter = SemanticChunker(
    embeddings=emb,
    breakpoint_threshold_type="percentile",   # percentile / standard_deviation / interquartile / gradient
    breakpoint_threshold_amount=95,
)
```

> [!warning] 实验包风险
> `langchain_experimental` 属于**实验包**，API 不保证稳定，且要跑 N 次 embedding（贵、慢）。生产建议：**离线跑一次并落盘**，或先用结构切块 + 长度约束，效果不够再上语义切块。


### 4.6 2026 年的切块实践（课件没有，但必须知道）

| 技术 | 一句话 | 解决什么 |
|---|---|---|
| **结构感知切块** | 标题/表格/列表各自成块，别让一个 chunk 横跨章节 | 语义边界 |
| **父子块（Small-to-Big / ParentDocumentRetriever）** | 用小块检索，命中后把**父块**送给 LLM | "粒度矛盾"：小块好检索，大块好回答 |
| **上下文前缀（Contextual Retrieval）** | 入库前让 LLM 给每个 chunk 补一句"这段在讲什么"（Anthropic, 2024） | 块脱离原文后指代不明（"该型号""上述条款"） |
| **Late Chunking** | 先对整篇做长上下文 embedding，再在 token 向量上切块池化（Jina, 2024） | 块边界切断上下文 |
| **语句窗口 / 邻块扩展** | 命中后顺带取前后各一块 | "答案跨两块" |
| **去重** | SimHash/MinHash 去近似重复；表格页眉页脚单独处理 | 检索结果高度同质 |

**默认起手式**：`MarkdownHeaderTextSplitter`（有标题时）+ `RecursiveCharacterTextSplitter`（无标题时）+ `chunk_size=400~600, overlap=15%` + 父块扩展。别再一上来就 512 字符硬切。

### 4.7 块级过滤（✅ 保留）

```python
chunks = [c for c in chunks if len(c.page_content.strip()) >= 30]   # 丢过短块
# 也可以按 metadata 过滤：只留 category 合法的、丢掉纯页码/纯符号块
```

---

## 5. 向量化（Embedding）

### 5.1 原理（✅ 保留）

Embedding 把文本映射到一个高维向量空间，语义相近的文本向量方向相近。检索时用**余弦相似度**（等价于归一化后的点积）衡量：

![[cosine-formula.png]]

```python
from numpy import dot
from numpy.linalg import norm

def cos_sim(a, b):
    """余弦相似度，越大越相似，取值 [-1, 1]"""
    return dot(a, b) / (norm(a) * norm(b))
```

| 度量 | 公式 | 什么时候用 |
|---|---|---|
| 余弦 COSINE | 夹角余弦 | 文本检索默认，长度不敏感 |
| 内积 IP | `a·b` | 向量已归一化时与余弦等价；推荐类任务 |
| 欧氏 L2 | `‖a-b‖` | 图像/聚类；文本少用 |

> [!important] 一致性铁律
> 入库用什么 metric，建索引就用什么 metric。归一化后 COSINE 与 IP 等价，但**建库时选了 L2 就别用 COSINE 查**。


### 5.2 模型选型（✏️ 课件举例已过时）

课件原文："使用文本嵌入模型（如 GLM）"。GLM 系 embedding 早已不是主线。

| 模型 | 维度 | 最大长度 | 特点 | 适合 |
|---|---|---|---|---|
| **Qwen3-Embedding-0.6B** | 1024 | 32k | 中文强、指令式、可自定义维度 | ✅ 课程/私有化默认首选 |
| Qwen3-Embedding-4B / 8B | 2560 / 4096 | 32k | 效果更好，显存要求高 | 效果优先 |
| **BGE-M3** | 1024 | 8192 | 稠密+稀疏+多向量三合一，多语 | 混合检索一把梭 |
| Conan-embedding-v2 | 1792 | 512 | 中文榜单强 | 短文本中文 |
| qwen3.7-text-embedding / text-embedding-v4（云） | 可自定义 | 8k+ | 免运维、按量付费 | 不想自己部署 |
| `nomic-embed-text` | 768 | 8192 | 英文为主，中文一般 | 英文 demo |

**选型只看五件事**：语言覆盖、维度、最大输入长度、是否区分 query/passage、能否私有化部署。

### 5.3 用法（✅ 保留，补齐要点）

```python
from langchain_ollama import OllamaEmbeddings

emb = OllamaEmbeddings(model="qwen3-embedding:0.6b", base_url="http://localhost:11434")

q_vec  = emb.embed_query("领克车顶行李架载重多少")     # 单条查询
d_vecs = emb.embed_documents(["第一段...", "第二段..."])  # 批量入库

print(len(q_vec))   # 1024 —— 维度必须和建库时一致
```

### 5.4 ✏️ 五个最常见的 embedding 事故

1. **写入与查询不是同一个模型**。课件 RAG2 c47 / RAG3 c5 用 `qwen3-embedding:0.6b`（1024 维）建库，查询却用 `nomic-embed-text`（768 维）：维度不同会直接报错；就算维度碰巧相同，两个模型的空间也不可混用。**必须同一个模型、同一个版本、同一套归一化**。
2. **Chroma 没指定 embedding function**。`chromadb` 原生 client 不传 `embedding_function` 会默认用 `all-MiniLM-L6-v2`（384 维，英文），和后面的 Ollama 完全不是一个空间。
3. **长文本被静默截断**。超过模型最大长度的部分直接丢弃，且不报错。入库前要自己统计长度分布。
4. **指令前缀缺失**。Qwen3-Embedding / BGE 系列对 query 有推荐指令模板，漏了会掉点。
5. **重复计算**。同一段文本反复 embedding 是纯浪费，做内容哈希缓存。

### 5.5 成本控制（课件未讲）

- 入库前**先精确去重 + 近似去重**，能省 10%–40% 的 embedding 调用；
- embedding 结果**落盘缓存**（`hash(text) → vector`），重跑 pipeline 不用重算；
- 批量接口有 batch 上限（常见 10–25 条/请求），按上限打包；
- 换模型 = 全量重算 + 全量重建索引，**上线前就把模型定死**，写进配置。

---

## 6. 向量数据库

### 6.1 定位（✏️ 课件偏"存储"，实际核心是"检索"）

向量数据库不是"能存向量的数据库"，而是：**近似最近邻检索（ANN）+ 元数据过滤 + 混合检索 + 持久化**。

一条记录的典型结构（✅ 保留）：

```json
{
  "id": "doc_001_chunk_003",
  "vector": [0.123, -0.456, 0.789, "..."],
  "text": "原始文本",
  "metadata": { "source": "car_info.pdf", "page": 12, "category": "Table", "version": "v3" }
}
```

`metadata` 不是装饰品：**过滤（filter）才是生产检索的第一道门**（时间、租户、文档类型、权限）。

### 6.2 选型（✅ 保留 Chroma/Milvus，补齐全景）

| 方案 | 定位 | 优点 | 局限 |
|---|---|---|---|
| **Chroma** | 原型/教学 | 零运维、API 极简、可嵌入式 | 规模上到百万级就吃力，集群能力弱 |
| **Milvus** | 生产主力 | 分布式、十亿级、原生 BM25 混合检索、多种索引 | 要部署（docker/k8s），概念多 |
| Qdrant | 生产主力 | Rust 实现、过滤强、混合检索 | 生态比 Milvus 小 |
| pgvector | 已有 PG 的团队 | 事务/权限/备份复用现成 | 大规模 ANN 性能有限 |
| FAISS | **库，不是服务** | 算法最全、最快 | 无持久化/无过滤/无并发，要自己包一层 |
| ES / OpenSearch | 全文检索老玩家 | BM25 成熟、聚合强 | 向量能力后加，参数调优复杂 |

**一句话**：课程演示用 Chroma，**上生产直接 Milvus**（这也是 RAG3 的路线，✅ 正确）。

### 6.3 索引类型（课件没讲，但是调优主战场）

| 索引 | 原理 | 适用 |
|---|---|---|
| FLAT | 暴力穷举 | <10 万，要求 100% 召回 |
| **HNSW** | 分层可导航小世界图 | **默认首选**，高召回低延迟，吃内存 |
| IVF_FLAT / IVF_PQ | 倒排聚类 + 乘积量化 | 亿级、内存受限 |
| DiskANN | 磁盘图索引 | 超大规模、内存不够 |
| RaBitQ / 量化 | 1-bit 级压缩 | Milvus 3.0 主打，内存降一个量级 |

调参口诀：先保召回（`ef`/`nprobe` 调大）再压延迟；量化省内存但会掉召回，要拿评估集验证。

### 6.4 Milvus 实操（✅ 保留，✏️ 升到 3.0/2.6 口径）

**部署**（官方 compose，✅ 保留）：

```bash
docker compose -f milvus-standalone-docker-compose.yml up -d
# 可视化（Milvus 2.6 用 attu v2.5；Milvus 3.0 建议配 attu v3.x）
docker run -d --name attu -p 3000:3000 -e MILVUS_URL=host.docker.internal:19530 zilliz/attu:v2.5
# http://127.0.0.1:3000
```

> [!note] 版本
> 课件写 `pymilvus==2.5.10` + `setuptools==80.10.2` 双固定。2026 年 Milvus 的服务端主线是 **3.0.x（2026-07 发布）**，2.6.x 仍在维护；客户端按官方 `requirements.txt` 装即可，别死锁小版本。轻量试用可 `pip install "pymilvus[milvus_lite]"`，**企业环境一律 docker/k8s**（✅ 课件观点正确）。


**连通性自检**：

```python
from pymilvus import MilvusClient

client = MilvusClient(uri="http://127.0.0.1:19530")
print("Milvus 版本:", client.get_server_version())
client.close()
```

**一致性级别**（✅ 保留）：

| 级别 | 语义 | 场景 |
|---|---|---|
| Strong | 写入立刻全局可见 | 强一致校验 |
| **Session** | 本会话写完立刻能查到 | ✅ 实验/写完即查 |
| Bounded | 有延迟上界 | 生产折中 |
| Eventually | 最终一致 | 大批量导入 |

### 6.5 ✏️ Chroma 的正确用法（导入路径已变）

```python
# pip install chromadb langchain-chroma
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

emb = OllamaEmbeddings(model="qwen3-embedding:0.6b")

db = Chroma(
    collection_name="car_info",
    embedding_function=emb,            # ★ 必须显式指定，且与查询一致
    persist_directory="./chroma_db",   # 新版会自动持久化
)
db.add_documents(chunks)

hits = db.similarity_search_with_score("车顶行李架载重", k=3)
for doc, score in hits:
    print(score, doc.metadata, doc.page_content[:60])
```

> [!danger] 已弃用
> `from langchain_community.vectorstores import Chroma` 已弃用，LangChain 1.0 起所有向量库都是**独立集成包**（`langchain-chroma` / `langchain-milvus` / `langchain-qdrant`）。同理 `langchain_community.embeddings.DashScopeEmbeddings` 这类旧路径也要随包迁移。


### 6.6 建库时最容易漏的四件事

1. **元数据 schema 先定**：`source / page / section / category / ts / tenant / doc_version`，后补要重建。
2. **幂等**：用 `id = hash(source + chunk_index + content_hash)`，重跑不产生重复。
3. **增量更新**：文档改版要能"删旧插新"，别只追加（Milvus 用 `delete(expr=...)` / upsert）。
4. **多租户隔离**：靠 `partition` 或 metadata filter，不能靠"查完再过滤"。

---

## 7. 检索

### 7.1 Retriever 与 VectorStore 的关系（✅ 保留，概念很清楚）

- VectorStore：**能存** 的检索实现；
- Retriever：只要"给一个非结构化 query，返回 Document 列表"就是检索器，**不需要能存**。

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 5})
docs = retriever.invoke("领克车顶行李架载重多少")
```

常用参数：`k`（最终返回）、`fetch_k`（粗排候选）、`filter`（元数据过滤）、`score_threshold`（相似度阈值）、`lambda_mult`（MMR 多样性）。

> [!warning] 注意
> `score_threshold` 的数值**不跨模型可比**：换 embedding 模型，阈值就得重调。


### 7.2 稀疏检索 BM25（✅ 保留，公式与直觉都对）

![[bm25-intro.png]]

![[bm25-formula.png]]

$$
Score(D,Q)=\sum_{i=1}^{n} IDF(q_i)\cdot\frac{f(q_i,D)\cdot(k_1+1)}{f(q_i,D)+k_1\left(1-b+b\cdot\frac{|D|}{avgdl}\right)}
$$

| 符号 | 含义 |
|---|---|
| `f(q_i,D)` | 词 `q_i` 在文档 D 中的词频 TF |
| `IDF(q_i)` | 逆文档频率，词越稀有分越高 |
| `len(D)` / `avgdl` | 文档长度 / 平均文档长度 |
| `k1` | TF 饱和速度，常用 1.2–2.0 |
| `b` | 长度惩罚强度，常用 0.75 |

**为什么还要 BM25**：向量检索擅长"语义相近"，但**对专有名词、型号、编号、精确短语无能为力**（"LK-08A" 和 "LK-09A" 在向量空间几乎重合）。BM25 恰好补这一刀，两者互补。

```python
from langchain_community.retrievers import BM25Retriever
import jieba

def zh_tokenize(text: str):
    return [w for w in jieba.cut(text) if w.strip()]

bm25 = BM25Retriever.from_documents(
    chunks,
    preprocess_func=zh_tokenize,   # ★ 中文必须分词，默认按空格切等于废掉
    k=10,
)
```

> [!warning] 注意
> `BM25Retriever` 是**纯内存**实现：全量文档在进程里建倒排。几万块还行，上百万块要在 Milvus/ES 里做服务端 BM25。课件 RAG3 后面正是这么做的（`BM25BuiltInFunction`），✅ 路线正确。


### 7.3 混合检索：Weighted vs RRF（✅ 保留，且课件讲透了 weighted 的缺陷）

![[rerank-pipeline.png]]

**Milvus 原生方案**（一库两列：dense + sparse）：

```python
from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_ollama import OllamaEmbeddings

emb = OllamaEmbeddings(model="qwen3-embedding:0.6b")

vs = Milvus.from_documents(
    documents=chunks,
    embedding=emb,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],       # 稠密 + BM25 稀疏
    connection_args={"uri": "http://127.0.0.1:19530"},
    collection_name="car_info",
    consistency_level="Session",
    drop_old=False,                          # 追加写入，不破坏已有数据
)
```

**两种融合排序**：

```python
# ① 加权求和
retriever = vs.as_retriever(search_kwargs={
    "k": 5, "fetch_k": 50,
    "ranker_type": "weighted",
    "ranker_params": {"weights": [0.6, 0.4]},   # dense, sparse
})

# ② RRF（推荐）
retriever = vs.as_retriever(search_kwargs={
    "k": 5, "fetch_k": 50,
    "ranker_type": "rrf",
    "ranker_params": {"k": 60},
})
```

**weighted 的致命缺陷**（课件分析得很到位，✅ 保留）：

> [!example] 一个真实的「误杀」场景
> 某文档只被 BM25 召回、没被向量召回时：`0.6×0 + 0.4×BM25` = 直接损失 60% 权重，即使它语义上非常相关，也大概率进不了 top-k。


**RRF 为什么能救**：只看**排名**不看原始分数，天然免疫"两路分数量纲不同"的问题。

$RRF(d)=\sum_{r}\frac{1}{k+rank_r(d)}$，其中 `k` 通常取 **60**

| 排名 | 1/(k+rank)，k=60 |
|---|---|
| 1 | 1/61 ≈ 0.0164 |
| 2 | 1/62 ≈ 0.0161 |
| 10 | 1/70 ≈ 0.0143 |
| 60 | 1/120 ≈ 0.0083 |

`k` 的作用是**压平头部差距**：直接取 1/rank 时第 1 名 1.0、第 2 名 0.5，差距过大；加 60 后 Top-60 都有贡献，衰减平缓。

> [!success] 结论
> 结论：**默认 RRF**，只在有评估集支撑时才手调 weighted（且要先把两路分数归一化，如 min-max / z-score）。


### 7.4 多查询召回（✅ 保留，✏️ 换掉手写解析）

一个问题改写成多个相似问题，分别检索后取并集 —— 提升召回，代价是 N 倍检索 + 1 次 LLM 调用。

```python
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["question"],
    template="""你是问题改写助手。为下面的问题生成 4 个不同角度的改写，
保持核心含义，每行一个，不要编号。

原始问题: {question}

改写后:""",
)
mq = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm, prompt=prompt)
```

> [!note] 升级
> 靠"每行一个、不要编号"来解析文本是脆弱做法。LangChain 1.0 时代应改用 **structured output**（`llm.with_structured_output(QueryList)`，`QueryList` 是含 `queries: list[str]` 的 pydantic 模型），解析稳定、失败可重试、可加校验。


配套的查询侧技巧（课件未覆盖）：

| 技巧 | 作用 |
|---|---|
| Query Rewriting | 补全指代、口语转书面（多轮对话必需） |
| HyDE | 先让 LLM 编一个"假答案"，用它去检索（对短 query 有效） |
| Query Decomposition | 复杂问题拆成子问题分别检索 |
| Query Routing | 先判断该查哪个库/要不要查（Agentic RAG 的第一步） |
| Step-back Prompting | 先问更抽象的问题，再回到细节 |

### 7.5 重排（Rerank）（✅ 保留，✏️ 换模型）

![[bi-vs-cross-encoder.png]]

| 特性 | Bi-Encoder（召回） | Cross-Encoder（重排） |
|---|---|---|
| 输入 | query、doc 分别编码 | query+doc 拼一起编码 |
| 交互 | 无（只算向量距离） | 深层交叉注意力 |
| 复杂度 | O(n+m)，可预计算 | O(n×m)，必须逐对计算 |
| 速度 | 快，可缓存 | 慢，只能对小候选集做 |
| 精度 | 中 | 高 |
| 用途 | 从百万里捞出 50 条 | 从 50 条里精选 3 条 |

**标准两级流水线**：`向量召回 top-50 → Cross-Encoder 重排 → 取 top-3`。

```python
# pip install sentence-transformers
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import ContextualCompressionRetriever

encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")
compressor = CrossEncoderReranker(model=encoder, top_n=3)

retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever,
)
```

重排模型选型（✏️）：

| 模型 | 说明 |
|---|---|
| **bge-reranker-v2-m3** | 多语、轻量（~568M）、开箱即用 ✅ 默认 |
| **Qwen3-Reranker-0.6B / 4B** | LLM 式重排，效果强；需按其指令模板打分 |
| jina-reranker-v2-base-multilingual | 多语，长输入 |
| Cohere Rerank（云） | 免部署，按调用计费 |

> [!warning] 别直接照抄课件那行
> `HuggingFaceCrossEncoder(model_name="Qwen/Qwen3-Reranker-0.6B")`：Qwen3-Reranker 是**生成式重排**，靠计算 "yes/no" 的 logit 得到分数，需要配官方 prompt/指令模板。塞进 `CrossEncoder` 接口不一定等价，效果要实测。图省事就用 `bge-reranker-v2-m3`。
> ❌ `BAAI/bge-reranker-large`（2023 年模型）已落后两代，中文/多语场景建议直接跳 v2-m3。


### 7.6 上下文组装（课件只在"上下文融合"一句带过，这里是效果分水岭）

1. **去重**：同一段被多路召回，只留一份；
2. **排序**：按重排分数排，把最相关的放在**开头和结尾**（LLM 对中段信息最不敏感，"lost in the middle"）；
3. **截断**：按 token 预算截，而不是按条数；
4. **编号**：`[1] [2] [3]`，为引用做准备；
5. **带上元数据**：`来源: car_info.pdf 第 12 页`，模型更容易正确归因；
6. **留白**：明确告诉模型"若上下文不足以回答，就说不知道"，这一句能显著降幻觉。

---

## 8. 生成：从 Prompt 到 Agent

### 8.1 Prompt 模板（✅ 保留，补齐工程要求）

```python
PROMPT = """你是领克汽车的售后助手。请仅依据【参考资料】回答问题。

【参考资料】
{context}

【要求】
1. 只使用参考资料中的事实，不要补充外部知识；
2. 资料不足时直接回答"根据现有资料无法确认"，不要猜测；
3. 每个结论后用 [编号] 标注来源，如 [1]；
4. 用中文回答，结构清晰，不超过 200 字。

【问题】{question}
"""
```

四条硬要求：**限定依据 + 显式拒答 + 强制引用 + 长度约束**。

### 8.2 检索器 → Agent 工具（✅ 保留，v1 API）

```python
from langchain_core.tools.retriever import create_retriever_tool
from langchain.agents import create_agent                 # LangChain 1.0 的入口
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3.5:9b", base_url="http://localhost:11434")   # ✏️ base_url，不是 url

tool = create_retriever_tool(
    retriever,
    name="car_info_retriever",
    description="检索领克汽车说明书，用于回答车型参数、保养、保修等问题。",
)

agent = create_agent(llm, [tool], checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "user-001"}}

for step in agent.stream({"messages": [("human", "车顶行李架最大载重多少？")]},
                         config=config, stream_mode="updates"):
    for node, values in step.items():
        print(node, values)
```

> [!note] 说明
> `create_agent` 是 LangChain 1.0（2025-10 GA）之后**唯一推荐**的 Agent 入口：旧的 `initialize_agent` / `AgentExecutor` 归入 `langchain-classic`，`langgraph.prebuilt.create_react_agent` 也已被 `create_agent` 接替。课件用了 `create_agent` 但把 `url=` 写错，等于把 `base_url` 丢了。


**工具描述（description）就是 Agent 的路由依据**，写得越具体，误调用越少。

### 8.3 Agentic RAG：让模型自己决定怎么查（2025 后主流）

| 模式 | 做法 | 解决 |
|---|---|---|
| 单工具 | 上面那种，Agent 自己判断"要不要查" | 闲聊/寒暄不触发检索 |
| 迭代检索 | 查到不够就再查、换关键词再查 | 多跳问题 |
| Self-RAG | 生成后自检"有依据吗"，不满足就重查 | 幻觉 |
| CRAG（Corrective RAG） | 检索质量打分，差就改写查询或换数据源 | 召回为空/跑偏 |
| GraphRAG | 先抽实体关系建图，再社区摘要 + 图检索 | "整个语料讲了什么"这类全局问题 |
| RAPTOR | 递归聚类生成多级摘要树 | 长文档多层次问答 |

> [!warning] 代价
> 代价要认清：Agentic RAG 的**延迟和 token 成本会翻几倍**，必须配 token 预算、最大轮次、超时；不是所有场景都值得。


---

## 9. 评估

### 9.1 分层评估：别只测最后一层

| 层 | 指标 | 工具 |
|---|---|---|
| **检索层** | Recall@k、MRR、MAP、nDCG@k、Hit Rate | 手写 / `ranx` / `pytrec_eval` |
| **生成层** | Faithfulness、Answer Relevancy、Context Precision、Context Recall | **RAGAS** |
| **端到端** | 任务成功率、人工评分、A/B | 业务侧埋点 |

![[eval-metrics-table.png]]

### 9.2 RAGAS 四大核心指标（✅ 保留，讲解清楚）

| 指标 | 评什么 | 怎么算 | 需要 ground truth？ |
|---|---|---|---|
| **Faithfulness（忠实度）** | 答案是否都有上下文支撑 | 把答案拆成陈述，逐条检查能否被上下文蕴含；`支持数/总数` | 否 |
| **Answer Relevancy（答案相关性）** | 有没有答非所问 | 由答案反向生成问题，与原始问题算余弦相似度 | 否 |
| **Context Precision（上下文精度）** | 检索结果排得对不对 | 逐位判断相关性，相关的是否排在前面（≈ Precision@k 加权） | 否 |
| **Context Recall（上下文召回）** | 该找到的找到没有 | 标准答案的每条陈述能否在上下文中找到 | **是** |

配套理解：

- **Faithfulness 低** → 模型在编 / 上下文本身矛盾；
- **Context Recall 低** → 检索没捞到（切块/embedding/查询的问题）；
- **Context Precision 低** → 排序不行（该上重排）；
- **Answer Relevancy 低** → Prompt 没说清任务，或模型跑题。

这四条正好对应"检索、排序、生成"三段，**是定位问题的黄金组合**。

### 9.3 RAGAS 0.4 的写法（✏️ 架构已变，课件已部分跟上）

课件已用 `llm_factory` + `ragas.metrics.collections`，方向正确 ✅，这里补全可直接跑的骨架：

```python
# pip install "ragas>=0.4,<0.5"
from openai import AsyncOpenAI                     # 用 OpenAI 兼容接口当"裁判"
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness, ContextRecall

OLLAMA = "http://127.0.0.1:11434"

# 裁判模型：0.4 的指标只认 llm_factory 造的 LLM，不认裸 ChatOllama
judge = llm_factory(
    "qwen3.5:9b",
    client=AsyncOpenAI(base_url=f"{OLLAMA}/v1", api_key="ollama"),
    extra_body={"reasoning_effort": "none"},   # ★ 关掉思考，否则 token 被思考吃光，JSON 收不全
    max_tokens=8192,
)

faithfulness  = Faithfulness(llm=judge)
context_recall = ContextRecall(llm=judge)

score = faithfulness.score(
    user_input=question,
    response=answer,
    retrieved_contexts=contexts,
).value
```

> [!warning] 三个坑（都是课件踩出来的）
> 1. 裁判模型如果开着 thinking，会先把 1024 token 的思考预算用完，Instructor 拿不到完整 JSON → 分数全 `nan`。必须 `reasoning_effort="none"` 或 `think:false`。
> 2. `nan` 不是 0 分，是"评委没给出结论"。算平均时要过滤掉（课件里的 `mean_scored` 就是干这个的，✅ 保留）。
> 3. `ragas` 与 `langchain-community` 存在版本咬合问题（0.4.x 早期会 import 已被移除的 Vertex 类），要么按官方推荐的组合锁版本，要么加兼容垫片。**别在生产里靠 monkey patch 硬扛**，锁版本更省事。


### 9.4 自动生成测试集（✅ 保留）

```python
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer
from ragas.testset.synthesizers.multi_hop import (
    MultiHopAbstractQuerySynthesizer, MultiHopSpecificQuerySynthesizer,
)

generator = TestsetGenerator.from_langchain(llm=llm, embedding_model=emb)

query_distribution = [
    (SingleHopSpecificQuerySynthesizer(llm=llm, llm_context="领域：汽车说明书，中文问答。"), 0.5),
    (MultiHopAbstractQuerySynthesizer(llm=llm, llm_context="领域：汽车说明书，中文问答。"), 0.3),
    (MultiHopSpecificQuerySynthesizer(llm=llm, llm_context="领域：汽车说明书，中文问答。"), 0.2),
]

testset = generator.generate_with_langchain_docs(
    documents=docs, testset_size=20, query_distribution=query_distribution,
)
df = testset.to_pandas()
```

| 合成器 | 生成什么问题 | 占比建议 |
|---|---|---|
| SingleHopSpecific | 单一事实（"质保几年"） | 50% |
| MultiHopAbstract | 需要归纳/抽象的跨段问题 | 30% |
| MultiHopSpecific | 需要拼接多处具体信息 | 20% |

> [!warning] 提醒
> 合成数据只能当**回归基线**，不能替代真实用户问题。上线前一定补一批真实日志里的 query。


### 9.5 传统指标：还能用，但别当主指标（✏️ 降级）

| 指标 | 曾经用途 | 现在还适用吗 |
|---|---|---|
| ROUGE-1/2/L | 摘要、生成重叠度 | ⚠️ 只看字面 n-gram，不认同义改写；可作辅助 |
| BLEU | 翻译 | ⚠️ 同上，中文尤其不敏感 |
| Perplexity | 语言模型困惑度 | ⚠️ 只评模型本身，不评 RAG 效果 |
| Exact Match | 事实性问答 | ✅ 结构化答案（数字/编号）仍好用 |
| Recall / MRR / nDCG | 检索质量 | ✅ **仍然是一等公民**，比生成指标更能定位问题 |

**结论**：评估 RAG 以「检索指标 + RAGAS 生成指标」为主，ROUGE/BLEU 只在有标准答案的固定格式任务里当补充。

### 9.6 人工标注：池化法（✅ 保留，很实用）

不做全量标注，只标注"多路检索结果的并集"（pooling）：

```python
bm25_top5  = [...]
dense_top5 = [...]
hybrid_top5 = [...]
pool = set(bm25_top5 + dense_top5 + hybrid_top5)   # 通常 11~15 条，而不是全库
# 人工逐条打相关/不相关 → 得到可靠的 Recall 分母
```

这是信息检索评测的标准做法（TREC 就用它），成本可控且不会系统性低估。

### 9.7 评估的落地节奏

```
1. 定指标（检索 Recall@10 + Faithfulness + 任务成功率）
2. 造 30~50 条测试集（合成 + 真实 query）
3. 记录基线（当前版本分数）
4. 一次只改一个变量（切块 / embedding / 混合 / 重排）
5. 出分数 → 回归 → 固化配置
```

---

## 10. 常见问题与优化清单

### 10.1 课件提出的问题地图（✅ 保留）

![[rag-painpoints.png]]

| 环节 | 课件提问 | 今天的答案 |
|---|---|---|
| 文档 | 不同格式怎么处理？ | 解析器选型 + 结构保留（[[#3. 数据接入：加载与解析|§3]]） |
| 切块 | 如何合理切成 chunk？ | 结构感知 + 父子块 + 上下文前缀（[[#4.6 2026 年的切块实践（课件没有，但必须知道）|§4.6]]） |
| 向量化 | 用什么 embedding？选哪个库？ | 中文首选 Qwen3-Embedding / bge-m3（[[#5.2 模型选型（✏️ 课件举例已过时）|§5.2]]） |
| 检索 | 如何检索才准？ | 混合检索 + RRF + 重排（[[#7. 检索|§7]]） |
| 排序 | 怎么排序？ | Cross-Encoder 重排（[[#7.5 重排（Rerank）（✅ 保留，✏️ 换模型）|§7.5]]） |
| Prompt | 怎么设计？ | 限定依据 + 拒答 + 引用（[[#8.1 Prompt 模板（✅ 保留，补齐工程要求）|§8.1]]） |
| 大模型 | 用哪个模型？ | 按成本/中文能力选，2026 年 Qwen3.5 / DeepSeek / GLM 系 |
| 后处理 | 要不要二次检查？ | 引用校验 + 忠实度抽检（[[#9. 评估|§9]]） |

### 10.2 传统 RAG 的四条天花板（✅ 保留，配现在解法）

![[naive-rag-limits.png]]

| 症状 | 根因 | 处方 |
|---|---|---|
| 检索精度随文本变长而下降 | 长文档被压成单一向量，信息密度被稀释 | 分层切块 + 父子块 + 多向量 |
| 匹配度低时无法精准回答 | 只有一路语义召回，专有名词失效 | 混合检索（dense + BM25）+ 重排 |
| 围绕长文的综合问题答不好 | 单块视角，没有全局视图 | GraphRAG / RAPTOR / 先摘要后检索 |
| 跨文本段的实体信息无法回答 | 实体关系没被建模 | 实体抽取 + 图索引 / 多跳检索 |

课件总结的三条病根同样成立，✅ 保留：

1. **切片很粗暴** → 结构感知 + 上下文前缀；
2. **检索不精准** → 混合 + 重排 + 查询改写；
3. **没有大局观** → GraphRAG / 分层摘要 / Agentic 多轮。

### 10.3 「症状 → 原因 → 处方」速查表

| 症状 | 最可能的原因 | 先改哪个 |
|---|---|---|
| 检索结果完全无关 | embedding 模型/维度不一致；建库与查询不同模型 | 先验维度与模型一致性 |
| 检索到相关块但答案错 | chunk 缺上下文（指代不明） | 上下文前缀 / 父子块 |
| 该找到的没找到 | 切块太碎、召回 k 太小、无 BM25 | 加 k、加混合检索 |
| 答案张冠李戴（引错文档） | 上下文没编号/没来源；块太多 | 编号 + 元数据 + 减 top-k |
| 模型说"资料里没有"但其实有 | 上下文太长、相关块排在中段 | 重排 + 把最相关放头尾 |
| 答案编造 | 无拒答指令；Faithfulness 未监控 | 加拒答 + 抽检忠实度 |
| 延迟 5s+ | 重排大模型 + 多查询 + Agent 多轮 | 换小重排、并行召回、降 k |
| 成本高 | 每次塞满上下文 | 上下文压缩 / 只送 top-3 |

### 10.4 效果优化优先级（按性价比排序）

```
1) 解析质量      ← 收益最大，最容易被忽略
2) 切块策略      ← 第二大
3) 混合检索(RRF) ← 稳定 +10~20% 召回
4) 重排          ← 稳定 +精度，成本可控
5) 查询改写      ← 多轮/口语场景显著
6) Prompt 工程   ← 最后一公里
7) 换更大的 LLM  ← 性价比最低，别一上来就换模型
```

---

## 11. 已淘汰内容清单（必须停止使用）

> [!abstract] 怎么用这一节
> 这一节是本次整理的**核心增补**。逐条给出「课件原文 → 问题 → 现在怎么写」，可直接当改造 checklist。
> 分级：**A = 会直接报错/静默失效**（必须马上改）；**B = 已被更好方案取代**；**C = 表述不严谨**（改说法）。


### 11.1 A 级：会报错或静默失效

| # | 课件位置 | 原文 | 问题 | 现在怎么写 |
|---|---|---|---|---|
| A1 | RAG2 c10 | `UnstructuredWordDocumentLoader(file_path=..., mode="elements")` | 官方已迁移到独立包，旧类不再更新（部分版本有弃用告警） | `from langchain_unstructured import UnstructuredLoader` |
| A2 | RAG2 c24/27/29/40 | `separators=["(?<=\。！？ )"]` 未设 `is_separator_regex` | 正则被当字面量，**中文按句切分完全没生效** | 加 `is_separator_regex=True`（[[#4.4 ✏️ 中文切块的正确写法（课件这里有个静默失效的 bug）|§4.4]]） |
| A3 | RAG2 c35-39 | `from langchain_community.vectorstores import Chroma` | 集成包已拆分，1.0 后弃用 | `from langchain_chroma import Chroma` |
| A4 | RAG2 c47 / RAG3 c5 | `ChatOllama(model="qwen3:8b", url="http://localhost:11434")` | 参数应为 `base_url`，`url` 被忽略（可能导致连默认地址） | `ChatOllama(model="...", base_url="...")` |
| A5 | RAG2 c47 / RAG3 c5 | 建库 `qwen3-embedding:0.6b`（1024 维），查询 `nomic-embed-text`（768 维） | 维度直接对不上；即使相同，两个模型空间也不可混用 | 全链路统一同一模型（[[#5.4 ✏️ 五个最常见的 embedding 事故|§5.4]]） |
| A6 | RAG2 c37 | `chromadb` 的 `collection.add(documents=...)` 未指定 embedding function | 默认用 MiniLM(384 维)，与后续 Ollama 不匹配 | 显式传 `embedding_function=`，或统一走 `langchain_chroma` |
| A7 | RAG2 c19 | 定义了 `clean_documents_advanced()` 却未调用，最后 print 旧变量 | NameError / 打印的是旧结果 | `cleaned = clean_documents_advanced(documents)` |
| A8 | RAG3 c3 | `asyncio.run(vector._async_milvus_client.close())` | 调私有属性，版本一变就崩 | 改用公开的 `close()`；或交给连接池自动回收，不要碰 `_async_*` 私有成员 |
| A9 | RAG3 c2 | `pip install pymilvus ==2.5.10` + `setuptools ==80.10.2` | 与 2026 服务端（3.0.x / 2.6.x）已差一个大版本 | 按官方 requirements 装与服务端匹配的客户端，别死锁小版本 |
| A10 | RAG2 c31 | 注释里的 `api_key="sk-eb70..."` | 硬编码密钥，安全事故 | `.env` + 环境变量，密钥永不进仓库 |

### 11.2 B 级：已被更好方案取代

| # | 课件内容 | 为什么落后 | 替代 |
|---|---|---|---|
| B1 | "文本嵌入模型（如 GLM）" | GLM 系 embedding 已非主流 | Qwen3-Embedding / bge-m3 / text-embedding-v4 |
| B2 | "大语言模型（如 QWEN2）" | 落后两代 | Qwen3.5 / DeepSeek / GLM-4.6 级 |
| B3 | "PyMuPDFLoader 是 PDF 解析器中速度最快的一种" | 速度不是核心指标，复杂版式会丢结构 | MinerU / docling / pymupdf4llm / VLM 解析 |
| B4 | `BAAI/bge-reranker-large` | 2023 年模型，只有中英、上下文短 | `bge-reranker-v2-m3` / Qwen3-Reranker |
| B5 | `HuggingFaceCrossEncoder("Qwen/Qwen3-Reranker-0.6B")` 直接套 | Qwen3-Reranker 是生成式重排，需官方 prompt 与 logit 计算 | 用 bge-reranker-v2-m3；或按官方脚本自写打分 |
| B6 | RAGAS 0.3 的 `from ragas.metrics import ...` / `evaluate()` | 0.4 改为 `llm_factory` + `metrics.collections` + `experiment()` | 见 [[#9.3 RAGAS 0.4 的写法（✏️ 架构已变，课件已部分跟上）|§9.3]] |
| B7 | MultiQuery 用"每行一个、不要编号"解析 | 文本解析脆弱 | `with_structured_output(PydanticModel)` |
| B8 | `langchain.embeddings` / `langchain.retrievers` 顶层导入 | 0.2 起陆续迁出，1.0 全部归入 `langchain-classic` 或独立包 | `langchain_ollama` / `langchain_chroma` / `langchain_classic` |
| B9 | 固定 `chunk_size=50 / overlap=10` 当范例 | 一句一块，检索碎片化 | 300–600 字，overlap 15% |
| B10 | 只演示 `chroma run` 单机 | 一致性/并发/备份都缺 | 生产用 Milvus/Qdrant 集群 |

### 11.3 C 级：表述不严谨（不报错但会误导）

| # | 原文 | 问题 | 改成 |
|---|---|---|---|
| C1 | "RAG 技术通过检索外部知识库，避免了幻觉问题的困扰" | 绝对化。检索噪声会引入新幻觉 | "降低幻觉，但不能消除；需用忠实度指标与拒答兜底" |
| C2 | "RAG 确保模型可以获取最新的信息" | 取决于索引是否更新 | "在索引及时更新的前提下，显著改善时效性" |
| C3 | "RAG 摆脱了知识限制" | 夸张 | "把知识从参数转移到可更新的外部库" |
| C4 | 图："向量把语义压缩成 768 或 1536 维" | 数字过时 | 现在常见 1024/2560/4096，且支持自定义维度 |
| C5 | 图："Claude 拥有高达 100K token" | 数字过时 | 主流模型已达 200K–1M，但**长上下文不等于该塞满** |
| C6 | 全篇把 RAG 等同于"切块+向量+拼 Prompt" | 只是 Naive RAG | 补 Advanced / Modular / Agentic（[[#1.5 RAG 的四代演进（课件只讲了第一代）|§1.5]]） |
| C7 | "3 个病根：切片粗暴/检索不精准/没有大局观" | 结论对，但缺解法 | 见 [[#10.2 传统 RAG 的四条天花板（✅ 保留，配现在解法）|§10.2]] 处方表 |
| C8 | `collection` 概念类比为"关系库的表" | 大致对，但 collection 自带 schema+索引+一致性 | 补一句"还内含向量字段定义与索引" |

### 11.4 课件里的"环境残留"（迁移到自己的环境时必改）

| 现象 | 说明 |
|---|---|
| 路径散落 `C:/Users/guaizi/...`、`/teacher_data/wtb/...`、`/teacher_data/xiaowei/...` | 改成 `./data/xxx.pdf` 或配置项 |
| Milvus URI 在不同 cell 里是 `192.168.1.105` / `192.168.2.61` / `192.168.2.78` / `192.168.2.147` / `192.168.2.197` | 教学环境切换残留，统一走 `config.py` / `.env` |
| `texts=["谁是老师"]` 去查汽车说明书 | 复制粘贴遗留，验证时容易误判"检索坏了" |
| 大量 `print(f"...{len(x)}...")` 调试语句（打印页数/条数） | 教学时方便看结果，工程里换成断言或结构化日志 |

---

## 12. 2026 年应补齐的知识（课件没有，但面试/落地都会问）

### 12.1 解析层
- **VLM 直接读文档**（ColPali / Docling-VLM）：跳过 OCR，把页面当图像做多向量检索；
- **MinerU / docling**：版面分析 + 表格结构还原 + 公式转 LaTeX，已成为中文 PDF 解析的主流选择；
- **表格单独建库**：表格转 Markdown/CSV 后按行检索，比塞进正文块准得多。

### 12.2 检索层
- **多向量检索**（ColBERT / ColPali）：token 级匹配，精度高、存储大；
- **元数据预过滤**：先按 `tenant/时间/类型` 过滤再 ANN，比后过滤快一个量级；
- **MMR**：在相关性之外加多样性，避免 top-k 全是同一段的重复表述。

### 12.3 生成层
- **上下文压缩**（LLMLingua / 抽取式压缩）：把 10 块压成 3 块的等效信息，省 token；
- **引用与归因**：答案句 → 原文 span 的对齐，是 to B 交付的硬指标；
- **结构化输出**：JSON schema 约束，方便下游系统消费。

### 12.4 工程与运维
- **可观测**：记录每次请求的 query、召回 id、分数、最终答案、耗时，出问题能复盘；
- **回归测试**：改切块/换模型后自动跑评估集，防止"改一处崩三处"；
- **缓存**：query→answer 缓存、embedding 缓存、重排结果缓存；
- **安全**：间接提示注入（文档里藏指令）、越权检索、PII 脱敏 —— 这是 RAG 独有的攻击面。

### 12.5 长上下文会取代 RAG 吗？
不会，但会改变分工：
- 长上下文解决"**单次任务内的材料理解**"，RAG 解决"**海量知识的按需取用**"；
- 1M 上下文全塞的成本是 RAG 的几十倍，且中间信息会丢失（lost in the middle）；
- 现实最优解：**RAG 精选 5–10 块 + 长上下文模型**，而不是二选一。

---

## 13. 一页速查：最小可运行骨架（已按 2026 写法修正）

```python
# ========== 0. 依赖（LangChain 1.x 时代：全部走独立集成包） ==========
# pip install -U langchain langchain-core langchain-community langchain-classic \
#                langchain-ollama langchain-milvus langchain-chroma langchain-text-splitters \
#                langchain-unstructured pymupdf pymilvus jieba sentence-transformers ragas

import os
from langchain_ollama import OllamaEmbeddings, ChatOllama

OLLAMA = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MILVUS = os.getenv("MILVUS_URI", "http://127.0.0.1:19530")

emb = OllamaEmbeddings(model="qwen3-embedding:0.6b", base_url=OLLAMA)
llm = ChatOllama(model="qwen3.5:9b", base_url=OLLAMA)

# ========== 1. 解析：结构优先 ==========
from langchain_community.document_loaders import PyMuPDFLoader
docs = PyMuPDFLoader("./data/car_info.pdf").load()

# ========== 2. 切块：语义分隔符 + token 兜底 ==========
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=75,
    separators=[r"\n\n", r"\n", r"(?<=[。！？；])", r" ", r""],
    is_separator_regex=True,
    add_start_index=True,
)
chunks = [c for c in splitter.split_documents(docs) if len(c.page_content.strip()) >= 30]

# ========== 3. 入库：一库双列（dense + BM25 sparse），原生混合检索 ==========
from langchain_milvus import Milvus, BM25BuiltInFunction

vector_store = Milvus(
    embedding_function=emb,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri": MILVUS},
    collection_name="car_info",
    consistency_level="Session",
    drop_old=False,
)
vector_store.add_documents(chunks)   # ★ 幂等：显式传 ids=[hash(...)]，否则每次都是新 id

# ========== 4. 召回：RRF 融合 ==========
base_retriever = vector_store.as_retriever(search_kwargs={
    "k": 10, "fetch_k": 50,
    "ranker_type": "rrf", "ranker_params": {"k": 60},
})

# ========== 5. 重排：Cross-Encoder 精选 top-3 ==========
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import ContextualCompressionRetriever

encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")
retriever = ContextualCompressionRetriever(
    base_compressor=CrossEncoderReranker(model=encoder, top_n=3),
    base_retriever=base_retriever,
)

# ========== 6. 生成：限定依据 + 拒答 + 引用 ==========
PROMPT = """仅依据【资料】回答。

【资料】
{context}

【要求】资料不足时回答"根据现有资料无法确认"；结论后用 [编号] 标注来源。

【问题】{question}"""

def ask(question: str) -> str:
    docs = retriever.invoke(question)
    context = "\n\n".join(
        f"[{i+1}] ({d.metadata.get('source','?')} p.{d.metadata.get('page','?')})\n{d.page_content}"
        for i, d in enumerate(docs)
    )
    return llm.invoke(PROMPT.format(context=context, question=question)).content

print(ask("领克汽车车顶行李架最大载重是多少？"))

# ========== 7. 评估：RAGAS 0.4 ==========
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness, ContextRecall

judge = llm_factory(
    "qwen3.5:9b",
    client=AsyncOpenAI(base_url=f"{OLLAMA}/v1", api_key="ollama"),
    extra_body={"reasoning_effort": "none"},
    max_tokens=8192,
)
faithfulness, context_recall = Faithfulness(llm=judge), ContextRecall(llm=judge)
# 逐条 score(user_input=, response=, retrieved_contexts=, reference=) 见 [[#9.3 RAGAS 0.4 的写法（✏️ 架构已变，课件已部分跟上）|§9.3]]
```

**五个数字**（背下来）：

| 参数 | 常用值 | 说明 |
|---|---|---|
| `chunk_size` | 300–600 字 | 中文正文 |
| `chunk_overlap` | 15% | 保住跨界语义 |
| `fetch_k` | 30–50 | 融合前的候选池 |
| `top_n`（重排后） | 3–5 | 送进 Prompt |
| RRF `k` | 60 | 压平头部差距 |

---

## 14. 自测 20 题（检验是否真的掌握）

1. RAG 的"增强"增强的是谁？"生成"是谁在生成？
2. 为什么说 RAG 不能"消除"幻觉？它能改善什么？
3. RAG / 微调 / 长上下文，各解决什么问题？什么时候组合用？
4. Naive RAG 和 Advanced RAG 的分界线在哪？
5. 为什么 `PyMuPDFLoader` 不适用于所有 PDF？复杂版式会丢什么？
6. `UnstructuredLoader` 的 `category` 里，哪些该过滤，哪些必须留？
7. 中文 PDF 里"造\n成"这种断裂怎么修？为什么要放在切块之前？
8. `chunk_size` 和 `chunk_overlap` 分别控制什么？过大过小各有什么症状？
9. `separators` 里写 `"(?<=\。)"` 却不设 `is_separator_regex`，会发生什么？
10. SemanticChunker 的 `breakpoint_threshold_amount` 调大，块变多还是变少？
11. cosine / 内积 / 欧氏距离，什么时候等价？
12. 为什么"建库用 A 模型、查询用 B 模型"是致命错误？
13. Chroma 不传 embedding function 会用什么？为什么危险？
14. HNSW 和 IVF_PQ 各适合什么规模？量化牺牲什么？
15. Retriever 和 VectorStore 的关系是什么？BM25 为什么也算 Retriever？
16. 写出 BM25 公式，并解释 k1 和 b 的物理含义。
17. weighted ranker 在什么情况下会"误杀"文档？RRF 为什么能避免？
18. Bi-Encoder 和 Cross-Encoder 的复杂度、精度、可缓存性各差在哪？
19. RAGAS 的四个核心指标分别对应检索/排序/生成的哪一环？Context Recall 为什么需要标准答案？
20. Faithfulness 分数全是 `nan`，最可能是什么原因？怎么修？

---

## 附录 A：本整理与原始课件的对应关系

| 本文 | 来源 | 处理 |
|---|---|---|
| [[#1. RAG 是什么|§1]] 概念 | RAG1 [[#1. RAG 是什么|§1]]-[[#2. 端到端流程|§2]] | 保留定义与"主语"，重写动机，新增代际与对比 |
| [[#2. 端到端流程|§2]] 流程 | RAG1 [[#3. 数据接入：加载与解析|§3]]-[[#4. 切块（Chunking）|§4]]、RAG2 [[#1. RAG 是什么|§1]]-[[#2. 端到端流程|§2]] | 合并，补"离线/在线"两阶段 |
| [[#3. 数据接入：加载与解析|§3]] 解析清洗 | RAG2 [[#2. 端到端流程|§2]]-[[#3. 数据接入：加载与解析|§3]] | 更新加载器矩阵，修 3 处 bug |
| [[#4. 切块（Chunking）|§4]] 切块 | RAG2 [[#4. 切块（Chunking）|§4]]-[[#5. 向量化（Embedding）|§5]]、RAG3 [[#1. RAG 是什么|§1]] | 合并，修正则参数，补 2026 实践 |
| [[#5. 向量化（Embedding）|§5]] 向量化 | RAG2 [[#6. 向量数据库|§6]] | 更新模型表，补 5 类事故 |
| [[#6. 向量数据库|§6]] 向量库 | RAG2 [[#7. 检索|§7]]、RAG3 [[#2. 端到端流程|§2]] | 合并 Chroma/Milvus，升到 3.0 口径 |
| [[#7. 检索|§7]] 检索 | RAG2 [[#8. 生成：从 Prompt 到 Agent|§8]]、RAG3 [[#3. 数据接入：加载与解析|§3]]-[[#6. 向量数据库|§6]] | 合并，统一 RRF 结论，换重排模型 |
| [[#8. 生成：从 Prompt 到 Agent|§8]] 生成 Agent | RAG2 [[#9. 评估|§9]]、RAG3 [[#3. 数据接入：加载与解析|§3]] | 修 `base_url`，补 Agentic RAG |
| [[#9. 评估|§9]] 评估 | RAG3 [[#7. 检索|§7]]-[[#9. 评估|§9]] | 升 RAGAS 0.4，补评估节奏 |
| [[#10. 常见问题与优化清单|§10]] 问题清单 | RAG2 [[#10. 常见问题与优化清单|§10]] + 图 | 重排为"症状→处方" |
| [[#11. 已淘汰内容清单（必须停止使用）|§11]] 淘汰清单 | 全文 | **本次新增** |
| [[#12. 2026 年应补齐的知识（课件没有，但面试/落地都会问）|§12]] 补齐 | — | **本次新增** |

## 附录 B：依赖版本对照（2026-12）

| 组件 | 课件版本 | 现在 |
|---|---|---|
| LangChain | `langchain_classic` 兼容层混用 | **1.x**（2025-10 GA；legacy 在 `langchain-classic`，无破坏性变更直到 2.0） |
| 向量库集成 | `langchain_community.vectorstores` | `langchain-chroma` / `langchain-milvus`（均 ≥1.0） |
| Milvus | 2.5.x（`pymilvus==2.5.10`） | **3.0.x**（2026-07 发布，BM25 索引压缩约 3×）/ 2.6.x 维护线 |
| RAGAS | 0.4 早期 | **0.4.4**（0.4 架构：`llm_factory` + `collections` + `experiment`） |
| Embedding | GLM / nomic-embed-text | Qwen3-Embedding / bge-m3 / text-embedding-v4 |
| Rerank | bge-reranker-large | bge-reranker-v2-m3 / Qwen3-Reranker |

## 附录 C：参考链接

- LangChain v1 发布说明：<https://docs.langchain.com/oss/python/releases/langchain-v1>
- Milvus 版本与发布说明：<https://milvus.io/docs/release_notes.md>
- Milvus 全量检索与 BM25：<https://milvus.io/docs/full-text-search.md>
- RAGAS 迁移指南：<https://docs.ragas.io/en/stable/howtos/migrations/migrate_from_v03_to_v04/>
- Chroma 集成文档：<https://reference.langchain.com/python/langchain-chroma/vectorstores/Chroma>
- Unstructured 元素类型：<https://docs.unstructured.io/open-source/core-functionality/document-elements>

---

*文档版本：2026-12-13 ｜ 基于 48 期 `RAG1/RAG2/RAG3.ipynb` 整理 ｜ 共 0–14 章 + 3 个附录*
*如需 Word/PDF 版或配套的 .py 可运行脚本，可在此文档基础上直接转换。*
