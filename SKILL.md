---
name: paper-problem-solver
description: Ask clarifying questions about a user research problem, retrieve and analyze relevant literature from OpenAlex and arXiv, and generate a detailed evidence-based report that both answers the problem and provides paper-by-paper analysis. Use when the user asks for literature search, paper synthesis, or research-backed technical/scientific problem solving.
---

# Paper Problem Solver

## Overview

这是一个两阶段流程：
1. **检索阶段**：自动检索论文（OpenAlex + arXiv）并下载全文
2. **分析阶段**：由Claude用原生能力深度分析每篇论文，生成生动的报告

## Workflow

### Step 1: Clarify the user problem

Ask concise intake questions:
- What exact problem should be solved?
- Preferred domain/scope (theory, methods, benchmark, application)?
- Constraints (year range, must-include methods)?
- Desired output depth?

### Step 2: Run retrieval pipeline

```bash
python3 /home/sisyphus/.claude/skills/paper-problem-solver/scripts/paper_pipeline.py \
  --question "<user problem>" \
  --openalex-top 20 \
  --arxiv-top 20 \
  --fulltext-top 12
```

**Important**: Do NOT use `--output-dir .`

What the script creates:
- `paper-report-YYYYMMDD-HHMMSS/papers.json` - 论文数据（含摘要、全文路径）
- `paper-report-YYYYMMDD-HHMMSS/fulltext/` - 下载的PDF/TXT全文
- `paper-report-YYYYMMDD-HHMMSS/metadata.json` - 运行元数据

### Step 3: Claude原生分析论文并生成报告

**这是关键步骤**：读取检索结果，用Claude的原生能力深度分析每篇论文。

#### 3.1 读取检索到的论文数据

```python
import json
from pathlib import Path

# 读取论文数据
report_dir = Path("paper-report-YYYYMMDD-HHMMSS")
papers = json.loads((report_dir / "papers.json").read_text())

# 查看论文列表
for p in papers[:5]:
    print(f"- {p['title']} (相关度: {p['relevance']:.2f})")
```

#### 3.2 对每篇论文进行原生分析

对于top论文（高相关度或高引用），读取其全文或摘要，然后用Claude分析：

**分析每篇论文时，Claude需要输出**：
- **一句话总结**：用中文凝练概括论文核心贡献（1-2句话）
- **核心贡献**：用中文列出3-5个关键贡献点
- **关键结果**：论文的主要实验结果或理论结论
- **可信度评估**：基于是否有全文、是否同行评审等

**注意**：
- Claude需要原生分析论文内容，用自己的话总结
- 不要复制粘贴英文原文
- 要体现对论文内容的深度理解

#### 3.3 生成最终报告

报告结构（参考 `references/report-template.md`）：

```
## 今日概览
- 总体趋势
- 质量分布
- 研究热点
- 阅读建议

## 针对你问题的直接回答
[基于所有论文分析的综合回答]

## 论文深度解读
### [[论文标题]]
- 一句话总结：...
- 核心贡献：
  - ...
  - ...
- 关键结果：...
- 证据等级：⭐⭐⭐/⭐⭐/⭐

[重复每篇论文...]

## 共识与分歧
## 下一步建议
```

### Step 4: 保存报告

将生成的报告保存为：
- `paper-answer-YYYYMMDD-HHMMSS.md` - 用户面向报告

---

## Parameters

- `--openalex-top N`: OpenAlex检索数量（默认20）
- `--arxiv-top N`: arXiv检索数量（默认20）
- `--fulltext-top N`: 尝试下载全文的数量（默认12）
- `--timeout N`: HTTP超时秒数（默认30）
- `--disable-fulltext`: 只用元数据/摘要，不下载全文

---

## Resources

- `references/report-template.md` - 报告写作指南
- `scripts/paper_pipeline.py` - 检索脚本
- `2026-03-24论文推荐.md` - 报告风格参考

## Guardrails

- arXiv结果是预印本，需标注
- 区分全文证据和摘要证据
- 不对无全文的论文声称"基于全文"
