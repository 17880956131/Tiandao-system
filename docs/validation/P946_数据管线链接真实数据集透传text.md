# P946 数据管线链接真实数据集透传 text

> 作者：天道系统 AI 助手（SubAgent，完全访问模式；承接 P945 遗留①）
> 生成日期：2026-10-31；模型版本不可见（规则 U，禁止编造模型名）
> 编号：P946 实查 count=0；P145 不新建模块（既有注入块原地换真源）。

## 回退锚点
- git 基线：P945 commit `0558e51c`。
- **回退 = 单撤 buffer/数据集接入，保留注入点兜底（还原 P945 corpus_zh.txt 读盘）；或整体 revert。**

## ①真实数据集实查（不猜）

| 数据集 | 规模 | 格式/字段 |
|---|---|---|
| `chinese_daily/train.jsonl` | **200 条** | `{id, user, assistant}` 中文对话 |
| `chinese_qa/train.jsonl` | 15 条 | `{id, question, answer, source}` |

接入对象：chinese_daily（200 条最大），文本 = user+assistant 拼接。

## ②单一真源切换

- P945 注入点兜底读盘 corpus_zh.txt（首行重复）→ **改为读 chinese_daily/train.jsonl 逐条目 user+assistant**。
- 注入点恢复"只消费数据集 text"职责；P940 注入主体保留。
- 数据集不可读 → None 不激活（同 P945 诚实边界，不造假串）。

## 判据表

| 判据 | 实测 | 判定 |
|---|---|---|
| 数据集实查清单 | 200 条 jsonl 字段实读 | ✅ |
| 可回链 | 文本=jsonl 条目 user+assistant（"你好，好久不见！挺好的，工作顺利。"） | ✅ |
| 多样性 ≥2 | 3 连续批次文本各异（distinct=true） | ✅ |
| pinyin 激活 | (4,62) | ✅ |
| 配置实读 | text_dataset=chinese_daily/train.jsonl | ✅ |
| py_compile | OK | ✅ |

## 诚实边界
- buffer.add 仍仅摄像头帧（P145 不新造加载器）；text 由配置化数据集 reader 在注入点提供。
- text 真实 ≠ pinyin 有效（规则 Y）；有效待长窗训练。

## 遗留
- 200 条对话规模小，后续可接入更大语料（corpus_zh_merged/wiki）走配置切换。
- 不回退 P915-P945。
