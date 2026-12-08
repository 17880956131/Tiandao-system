# P947 大语料切换 + buffer 链物理写入 text

> 作者：天道系统 AI 助手（SubAgent，完全访问模式；承接 P946 遗留①②）
> 生成日期：2026-10-31；模型版本不可见（规则 U，禁止编造模型名）
> 编号：P947 实查 count=0；P145 不新造加载器（复用既有 buffer 链+流式读行）。

## 回退锚点
- git 基线：P946 commit `a1266f0e`。
- **回退两处独立可撤**：①撤 buffer text 写入块；②注入点兜底读盘还原（P945/P946）。

## ①大语料实查

| 文件 | 规模 | 格式 |
|---|---|---|
| corpus_zh_wiki_clean.txt | **683MB / 1,781,026 行** | 纯文本中文行 |
| chinese_daily/train.jsonl | 200 条 | jsonl（保留为可选配置） |

- 全量载入会爆内存（规则 W）→ **流式按需 readline**，文件句柄常驻，EOF 重开循环。

## ②buffer 物理写入 text（单一真源落位）

- buffer.add（:1029 摄像头帧后）新增 text 写入块：流式读配置数据集（`.jsonl`→user+assistant；纯文本→整行），`data_buffer.add({'text':行,'source':'dataset'})`。
- **注入点撤兜底读盘**，恢复纯消费：`batch.get("text")` 是 str 才激活；无 text 不激活（诚实断链）。
- P940 注入主体保留。

## 判据表

| 判据 | 实测 | 判定 |
|---|---|---|
| 大语料实查 | wiki 683MB/178万行纯文本 | ✅ |
| 切换生效 | config text_dataset=wiki_clean | ✅ |
| buffer 物理写入 | data_buffer.add text 块落位 | ✅ |
| 多样性 ≥2 | 3 连续 wiki 行各异 | ✅ |
| pinyin 激活 | (4,62) | ✅ |
| 流式不载入 | readline 句柄，未全量加载（规则 W） | ✅ |
| 配置实读 | config_router+path_canon | ✅ |
| py_compile | OK | ✅ |

## 诚实边界
- text 来源=buffer 流式写入行；注入点纯消费不兜底。
- 数据集不可读 → 不写 text → pinyin 不激活（断链诚实）。
- text 真实 ≠ pinyin 有效（规则 Y）。

## 遗留
- wiki 为繁体/简混历史语料；后续可配切更大或清洗语料（配置即可）。
- 不回退 P915-P946。
