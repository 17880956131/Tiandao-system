# P216 训练语料链修正方案（TRAE 线反馈）

> 状态：待他线确认 · 侧别：治理线 · 类型：问题修正方案
> 作者：豆包 Doubao 主控 · 生成方式：AI 辅助 · 生成模型：豆包（版本不可见）
> 复核：待独立复核 · 生成日期：2026-10-14 · 工具来源：豆包工作区

## 一、背景与核验结论

对 TRAE 分享会话"项目规则文档分析与优化落地"（对应提交 `10518725` P573续：5 源数据集接入主训练语料链）做独立核验，结论：**陈述基本属实，机制已落地，但有三处需修正/收尾**。

核验证据：

| TRAE 声称 | 实测证据 | 结论 |
|---|---|---|
| trunk_pipeline `data.sources` 段死配置零消费 | `trunk_pipeline.yaml:97-103` 已标 `_status: pending_wiring`；`load_trunk_from_config`（trunk/pipeline.py:39）只装配模型分支 | ✅ 属实 |
| 5 源导入 corpus_path（8→13，7214 行） | `realtime_training_data.yaml:37` 实存 13 源 txt | ✅ 属实 |
| 提交 `10518725` 干净 | git 实存 4 文件 +183/-1，pathspec 零夹带（分享中"7 files +272"含 3 个未入库 tmp 脚本，口径差异非矛盾） | ✅ 属实 |
| import_files 机制化（非一次性脚本） | `realtime_training_data_import_patch.py`（164 行）+ 主文件挂载实存 | ✅ 属实 |
| 主循环真实通道 = corpus_path → corpus_batch_multi | `realtime_training_data.py:241-243` corpus_globs 优先 + corpus_path 回退，消费链实存 | ✅ 属实 |

## 二、需修正的问题点（三条）

### 问题 1：补丁文件命名与规则 1.4 字样冲突

- **现状**：本项目已并存三种"扩展/补丁"形态：① Mixin 扩展（P168，`xxx_mixin.py`）；② 规则 G 补丁（主文件超行数时的常驻扩展模块，如 `realtime_training_data_import_patch.py`、`realtime_training_data_persist_patch.py`）；③ 一次性迁移补丁脚本（规则 1.4 禁止的 `P*_patch*.py`，用完即删）。
- **风险**：② 与 ③ 均带 "patch" 字样，后续 AI 判合规时左右摇摆，可能误删常驻扩展模块或误放一次性脚本。
- **修正建议**：规则层明确三类边界（见第四节草案）。**本次不擅改规则文件**——PROJECT_RULES.md 是唯一真源，改规则需走 check_rule_sync 流程，留待规则线统一收口。

### 问题 2：3 个 tmp 探查脚本未清理

- **现状**：`tmp/peek_dataset_fields.py`、`tmp/run_import_5src.py`、`tmp/verify_corpus_path.py`（TRAE 线工作产物）仍在工作区。
- **风险**：违反"调试代码用完即删"纪律；与主控线的 tmp 脚本混居，后续清理难分归属。
- **修正建议**：TRAE 线确认数据导入不再复跑后删除（`peek_dataset_fields` 为探查、`run_import_5src` 为一次性导入、`verify_corpus_path` 为验证——均已达成使命）。**删除动作留给该线自己执行**，本线不代删（规则 S：多执行线提交责任）。

### 问题 3：会话停在方案征求，实际方案 B 已落地——需对账

- **现状**：TRAE 会话末尾征求"方案 A（结构化列表）vs 方案 B（目录扫描 glob）"，但仓库后续已实现 B：`realtime_training_data.yaml:29-35` corpus_globs + corpus_exclude 已配置，`realtime_training_data_persist_patch.py:74` `_expand_corpus_globs()` 已实现，提交 `5c8ecd38`（P573续 自产语料本能闭环）完成"落盘即入训"。
- **风险**：若有人按分享中间态继续做方案 A，会重复造轮子。
- **修正建议**：以仓库现状为准——**B 已是终态**，corpus_path 降级为回退通道；如需细粒度控制再议 A，不重复实现。

## 三、架构问答（原会话遗留问题）

**"corpus_path 为什么这么长、谁控制？"**——现状与演进：

| 维度 | 现状（TRAE 会话时） | 演进后（当前仓库） |
|---|---|---|
| 配置形态 | 单字符串逗号分隔 13 源，人手改 yaml | `corpus_globs` 目录扫描（落盘即入训）+ `corpus_exclude` 排除清单，corpus_path 降为回退 |
| 控制方 | 用户手动 | 用户经文件系统声明（放对目录自动入训）；系统自动消费；引擎/模型不干预 |
| 设计取向 | 运维负担高 | 本能默认开启（放文件即生效），符合项目偏好 |

## 四、规则边界草案（供规则线采纳，非本次生效）

> 建议在 PROJECT_RULES.md 规则 G / 1.4 补充以下判定表（改规则需走 check_rule_sync）：

| 形态 | 命名 | 性质 | 处置 |
|---|---|---|---|
| Mixin 扩展 | `xxx_mixin.py` | 主类拆分扩展（P168） | 常驻，按 Mixin 流程 |
| 规则 G 补丁 | `xxx_patch.py`（无 P 前缀） | 主文件超行数时的常驻扩展模块 | 常驻，**禁止误删** |
| 一次性迁移补丁 | `P*_patch*.py` | 一次性迁移脚本 | 执行后立即删除 |

判定要点：**无 P 前缀 + 模块级实现 = 常驻扩展（保留）；P 前缀 + 脚本式 = 一次性（删除）**。

## 五、给另一边的行动项清单（TRAE 线）

1. 确认方案 B（corpus_globs）为终态，不再实现方案 A；
2. 清理 3 个 tmp 探查脚本（peek_dataset_fields / run_import_5src / verify_corpus_path）——数据导入已实测落盘、无需复跑；
3. 知悉补丁命名与规则 1.4 的字样冲突，新扩展优先用 `xxx_patch.py`（无 P 前缀）或 `xxx_mixin.py`，避免 `P*_patch*.py` 命名；
4. 无其他阻塞。本方案文档为核验对账性质，不要求回改已提交代码。
