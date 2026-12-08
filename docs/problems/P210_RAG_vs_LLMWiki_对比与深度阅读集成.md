# P210: RAG vs LLM Wiki 对比与深度阅读集成

> 灵感来源: 抖音视频"RAG技术与LLM Wiki机制对比与本质差异" (刘宇编程)
> 视频链接: https://v.douyin.com/td4Hz49_GSI/
> 日期: 2026-09-08

---

> **本文件为总览索引**。原文档内容已按优化侧分类拆分到以下两个文件:

## 内容索引

### 1. 模型侧优化 — `1_model_side/`

**文件**: [`1_model_side/P210_model_DynamicConceptHub与DeepReader.md`](./1_model_side/P210_model_DynamicConceptHub与DeepReader.md)

**归类原因**: 涉及修改模型内部结构/权重/前向传播的优化

**包含章节**:
- 第二章: 对 Tiandao 项目的参考价值 (2.1-2.3, FSEAM 映射, 项目现状)
- 第四章 4.2 修改清单中模型侧部分 (dynamic_hub.py, deep_reader.py, article_generator.py 的修改)

### 2. 模型+系统侧协同 — `3_model_system_side/`

**文件**: [`3_model_system_side/P210_model_system_FSEAM深度阅读集成.md`](./3_model_system_side/P210_model_system_FSEAM深度阅读集成.md)

**归类原因**: 需要模型和系统协同优化

**包含章节**:
- 第一章: 视频核心内容 (1.1-1.3, RAG vs LLM Wiki 对比, 作为设计参考)
- 第三章: 五个参考方向 (3.1-3.5, 跨模型+系统)
- 第四章 4.1 总体架构 (FSEAM 循环集成)
- 第四章 4.2 修改清单中系统侧部分 (ensemble.py 的集成)
- 第四章 4.3 验证标准

---

## 章节归类对照表

| 原文档章节 | 归类 | 目标文件 |
|------------|------|----------|
| 一、视频核心内容 (1.1-1.3) | 模型+系统侧 | `3_model_system_side/P210_model_system_FSEAM深度阅读集成.md` |
| 二、对 Tiandao 项目的参考价值 (2.1-2.3) | 模型侧 | `1_model_side/P210_model_DynamicConceptHub与DeepReader.md` |
| 三、五个参考方向 (3.1-3.5) | 模型+系统侧 | `3_model_system_side/P210_model_system_FSEAM深度阅读集成.md` |
| 四、4.1 总体架构 | 模型+系统侧 | `3_model_system_side/P210_model_system_FSEAM深度阅读集成.md` |
| 四、4.2 修改清单 (dynamic_hub.py / deep_reader.py / article_generator.py) | 模型侧 | `1_model_side/P210_model_DynamicConceptHub与DeepReader.md` |
| 四、4.2 修改清单 (ensemble.py) | 模型+系统侧 | `3_model_system_side/P210_model_system_FSEAM深度阅读集成.md` |
| 四、4.3 验证标准 | 模型+系统侧 | `3_model_system_side/P210_model_system_FSEAM深度阅读集成.md` |
