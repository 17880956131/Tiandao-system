# P889 data/generations 存量治理执行记录

> **性质**：存量归档处置执行记录（只读核查 + Move-Item 归档，零生产代码/零配置改动）
> **执行日期**：2026-10-26
> **作者**：SuperDoubaoAgent（AI 执行智能体）
> **工具来源**：本治理线（PowerShell 5.1 / .venv python 仅用于 architecture_audit.py 与 allocate_p_number.py）
> **模型版本**：不可见，不编造
> **裁决依据**：本线前置侦查 + 引用分析（已完成直接采信）；归档先例 P684 / P687（backups/generations_legacy/ 保留证据优先于清理）

---

## 一、处置表（原名 → 去向 / 保留原因）

项目根：`C:\Users\17880\Desktop\Tiandao-system`

| 原路径（data/generations/ 下） | 处置 | 新路径 / 保留位置 | 理由 |
|---|---|---|---|
| `gen_001_system_core_base/`（56 文件 / 14.76GB，含 shards/ 根层 40 文件 + gen_016~020 五个 part 子目录共 16 文件） | **保留原位，未触碰** | `data/generations/gen_001_system_core_base/` | 仍被活动接线（见 §二），禁止移动 |
| `gen_002_system_core_delta/`（1191 文件 / 1,133,683,142 字节 ≈1.06GB；1189 npz + 双 meta） | **归档（Move-Item）** | `backups/generations_legacy/gen_002_system_core_delta/` | src/configs/scripts/tests 零活动引用，仅文档提及；历史证据保留 |
| `gen_003_system_core_delta/`（3 文件 / 163,558 字节；delta/chunk_0000.nshard + manifest.json + version.txt） | **归档（Move-Item）** | `backups/generations_legacy/gen_003_system_core_delta/` | 零活动引用，仅文档提及 |
| `gen_004_system_core_delta/`（3 文件 / 150,966 字节；同构） | **归档（Move-Item）** | `backups/generations_legacy/gen_004_system_core_delta/` | 零活动引用，仅文档提及 |
| `gen_005_verify/`（3 文件 / 17,985,583 字节 ≈17.15MB；language_model.pt + loss_curve.jsonl + meta.json，P845 隔离验证产物） | **归档（Move-Item）** | `backups/generations_legacy/gen_005_verify/` | 零活动引用，仅文档提及；P845 本就标注隔离不接 gen_chain |
| `gen_chain.yaml`（已跟踪，代码零消费） | **保留原位，未触碰** | `data/generations/gen_chain.yaml` | 纪律要求原位保留；其 delta_dir 指针死链列入 §七挂账 |

执行方式：全程 `Move-Item -LiteralPath`（同卷 C: 重命名，非复制非删除），禁止通配符、禁止覆盖；移动前逐一确认目标不存在（无同名冲突），移动后立即 Test-Path 源=False / 目标=True。

## 二、引用分析结论摘要（执行前实查复核）

**gen_001 活动接线三点（保留依据，本线实查复核命中）：**

1. `src/common/L2_0_tools/modeling/weights/training_generation.py:88` — `save_dir = cfg.get("save_dir", "data/generations/gen_001_system_core_base/shards/")` 缺省落盘路径（L86 注释 [P684] 主路径）。
2. `configs/services/training/unified/training_generation.yaml:30` — 活动 `save_dir: data/generations/gen_001_system_core_base/shards/`（前置侦查记 L25，实查落于 L30，行号漂移如实标注，内容一致）。
3. `configs/common/weights/weight_hot_switch.yaml:27` — 热切换指纹扫描 `generation: data/generations/gen_001_system_core_base/shards`（L16/L24 注释同指）。

旁证（非消费方，仅登记）：`configs/common/path/path_registry.yaml:429` 路径注册表描述引用；`data/generations/gen_chain.yaml:2/9` base 声明引用。

**gen_002 / gen_003 / gen_004 / gen_005 零活动引用：**

- src / configs / scripts / tests 内无任何代码或配置读取这四个目录；非文档命中仅 `gen_chain.yaml:18/30/38` 的 delta_dir 静态指针（该文件本身代码零消费，见 §七挂账）。
- 其余命中全部在 docs/validation/ 历史专项文档（P687/P700/P804/P845/P885 等），属文档提及非活动接线。

## 三、守恒验证（归档前基准 → 归档后重算）

| 目录 | 归档前文件数 / 字节 | 归档后文件数 / 字节 | 守恒 |
|---|---|---|---|
| gen_002_system_core_delta | 1191 / 1,133,683,142 | 1191 / 1,133,683,142 | ✅ MATCH |
| gen_003_system_core_delta | 3 / 163,558 | 3 / 163,558 | ✅ MATCH |
| gen_004_system_core_delta | 3 / 150,966 | 3 / 150,966 | ✅ MATCH |
| gen_005_verify | 3 / 17,985,583 | 3 / 17,985,583 | ✅ MATCH |
| **合计** | **1200 / 1,151,983,249** | **1200 / 1,151,983,249** | ✅ 完全一致 |

归档后 `data/generations/` 顶层仅余 `gen_001_system_core_base/`（目录 mtime 2026-10-12 22:19:27 未变）与 `gen_chain.yaml`（mtime 2026-10-14 09:41:28 未变）；递归扫描无 gen_002~005 残留目录。

## 四、架构审计结果

命令：`.venv\Scripts\python.exe scripts/architecture_audit.py`（项目根运行；未启动任何训练/验证/main.py）。

- CRITICAL: 0
- ERROR: 4（全部为 REG-001 模块未注册存量：audio_worker_client.py / adb_sensor_bridge.py / xpu_worker_client.py / xpu_training_worker_client.py，与本线数据归档无关，存量）
- WARNING: 13（全部为 CODE-LEN-001 文件超长存量，与 P881/P886 记录的 ERROR4/WARNING13 基线一致，**零新增**）
- INFO: 2117（代码长度存量）

本线未触碰任何代码/配置文件，审计类别无变化。

## 五、git 结果（git status --porcelain 只读）

- `?? data/generations/gen_001_system_core_base/` 仍在未跟踪列表（保留原位，符合预期）。
- gen_002~005 原在 `??` 列表，移动后消失（目标位于 `backups/`，该路径被 `.gitignore:95 backups/` 整体忽略，git status 不显示归档条目）。
- `gen_chain.yaml` 为已跟踪文件，status 无 M/D 记录，零改动。
- 本线未执行任何 git add / commit；docs 本文档与索引行按项目惯例留工作区。

## 六、异常复核结果（处置前只读，不改变处置方案）

1. **mtime 复核**：
   - `gen_016_system_core_language_full.pt` LastWriteTime=2026-10-26 04:57:00（Length=25,226,193），与侦查记录 04:57:00 **一致**。
   - `gen_017_system_core_language_full.pt` LastWriteTime=2026-10-26 07:27:45（Length=25,226,193），与侦查记录 07:27:45 **一致**。
   - 两文件字节数完全相同（25,226,193）为既成事实，原因未定，列入挂账。
2. **python 进程**：执行时点 6 个 python 进程在跑（PIDs 34164/44304/44944/53984/58224/62588），只列不杀；本线未干预任何进程。
3. **归档目录现状**：`backups/generations_legacy/` 执行前不存在，本线新建（backups/ 在根目录白名单内）；四个目标均无同名冲突。

## 七、遗留挂账清单（本线不处理，移交对应专项）

1. **gen_001 待 P885 拍板**：P885《世代分片路径体系优化合并专项》L21 已裁决世代分片主路径=`data/weights/generations/`，L28 归一方向为 save_dir 改指 weights/generations，但待拍板；本线不改任何配置，gen_001 暂留原位。
2. **gen_016/gen_017 今日 mtime 异常待查**：两文件 mtime 为 2026-10-26 凌晨/上午且字节数完全相同（25,226,193），来源与写入方未定，本线只读不查不改。
3. **gen_002 双 meta 矛盾**：归档目录内并存 `gen_002_delta_meta.json`（102B）与 `_delta_meta.json`（70B），内容口径矛盾未核，留档待查。
4. **gen_chain.yaml delta_dir 死链**：归档后 `gen_chain.yaml:18/30/38` 三条 delta_dir 指向已移走的 gen_002/003/004；该文件代码零消费且本线纪律要求原位保留不改，死链待 P885 路径拍板线统一处理。
5. **双路径分裂源头未消除**：`data/generations/` 与 `data/weights/generations/` 双路径并存，根因=save_dir 改指未拍板，本线仅归档历史增量，不动主路径。
6. **在途他线文件零接触**：unified_training.yaml 的 P879-15 hunk、training_step_mixin.py P880、mcp_hub_governance_mixin.py P830 等在途改动本线一律未碰。

## 八、编号记录

`allocate_p_number.py --next` 返回 889（P888 已被今日《硬盘打爆事故记录与checkpoint保留上限防复发专项》占用）；磁盘/索引实查 P889 零命中，无撞号。
