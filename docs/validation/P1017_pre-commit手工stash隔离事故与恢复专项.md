# P1017 pre-commit 手工 stash 隔离事故与恢复专项

> **溯源署名（规则U）**：作者=DeepSeek Harness AI 代理；生成模型=deepseek-flash（版本不可见——按诚实约束标注，不编造）；工具来源=DeepSeek Harness（DSH）；生成日期=2026-11-09；事实来源=执行线事故报告 + 本线**独立核实**（字节级比对 + `Test-Path` + `git status`/`stash list` 实测）；复核状态=已独立验证通过（见 §三）。
> **编号核验（规则M）**：`scripts/allocate_p_number.py --next` 实时分配 = 1017，未占用。
> **事故级别**：**严重**（13 个磁盘文件物理消失 + 77 个已暂存改动被回退，含规则真源与 AGENTS.md）。已完整恢复。

---

## 一、事件概述

| 项 | 值 |
|---|---|
| 时间 | 2026-11-09（P1016 索引治理提交期间） |
| 触发命令 | `git stash push --keep-index -m "precommit-isolate-20261109" -- . ':(exclude)data/pet_interactions' ':(exclude)data/virtual_desktop'` |
| 直接后果 | **13 个文件从磁盘物理消失** + **77 个已暂存改动回退到 HEAD** |
| 波及 | `PROJECT_RULES.md`（规则真源）、`AGENTS.md`、`.trae/rules/project_rules.md`、`.cursor/rules/project_rules.md`、8 个 `configs/**.yaml`、`data/knowledge/multimodal_concepts_ab.json` |
| 影响 | 上一轮规则体系 13 项修复成果一度**全部脱离工作区** |
| 恢复 | ✅ 完整恢复（从合并提交第二父 `00d4f79e` 整树 checkout），逐字节校验通过 |

---

## 二、事故经过（事实链）

1. **前置状态**：工作区 100 条脏文件 / 78 条已暂存（多执行线共享工作区常态）。
2. **动机**：`.pre-commit-config.yaml` 第 7–9 行写明的"官方处置流程"——用 `git stash push --keep-index` 手工隔离他线改动，规避 pre-commit 自动 stash 撞运行时文件锁（`data/pet_interactions/rollout.jsonl`、`data/virtual_desktop/state.json` 由 electron 桌宠 4 进程周期性写入）。
3. **执行**：按该流程执行上述命令。
4. **损害**：`--keep-index` 叠加**paths pec**（`-- . ':(exclude)...'`）时，git 把 pathspec 当作 stash 作用域，**连同已暂存内容一起回退到 HEAD**，并在恢复阶段把 13 个文件从磁盘物理删除。
5. **发现**：`git status` 显示 `deleted`；`Test-Path` 逐个核实 `exists=False` 属实（非误报）。

> **关键判定**：`git stash push --keep-index -- <pathspec>` 不是"只隔离未暂存部分"，在已暂存文件规模较大时是**破坏性命令**。配置里把它写成"官方处置流程"是根本性错误。

---

## 三、恢复过程与证据

| 步骤 | 动作 | 结果 |
|---|---|---|
| 1 | 先排除 4 个未暂存删除 + 9 个已暂存删除 | `deleted_left=0`，文件全部回到磁盘 |
| 2 | 定位内容来源：`git log -1 --format='%P' dcb24068` → 第二父（索引提交）`00d4f79e` | 该树 `PROJECT_RULES.md=1a2c7de7`、`AGENTS.md=4d6c3b47`（组织者版本） |
| 3 | 按 `00d4f79e` 批量 checkout 77 路径（1 个新增文件 pathspec 报错 → 改 `git cat-file blob` 直写） | `bad_chunks=0` |
| 4 | `git diff --cached --name-status 00d4f79e` | **`remaining_diff=0`** |

### 本线独立核实（字节级，2026-11-09）

| 文件 | 期望 | 实测 | 结论 |
|---|---|---|---|
| `PROJECT_RULES.md` | 58,005 B | **58,005 B** | ✅ |
| `AGENTS.md` | 33,692 B | **33,692 B** | ✅ |
| 统一索引（931 行治理版） | 646,081 B | **646,081 B** | ✅ |
| `.trae/rules/project_rules.md` | 9,295 B | **9,295 B** | ✅ |
| `.cursor/rules/project_rules.md` | 9,245 B | **9,245 B** | ✅ |
| 他线备份 stash | 应仍在 | **stash@{0} 在** | ✅ |
| 工作区脏文件 | 100 | **100** | ✅ |

**结论：恢复属实且完整，不是"看起来好了"。**

---

## 四、根因

1. **直接根因**：`git stash push --keep-index` 叠加 pathspec 的语义陷阱——`--keep-index` 只保证 **index 不被清空**，但 pathspec 限定的工作区改动被 stash 后，**已暂存内容与工作区的对应关系被破坏**；后续 `stash pop` 冲突时，git 的恢复动作可能删除磁盘文件。
2. **制度根因**：`.pre-commit-config.yaml` 第 7–9 行把该命令写成"官方处置流程"，且无任何"危险/仅在 xxx 条件下可用"的警告 → 后续任何执行线照做都会复现。
3. **环境放大因素**：多执行线共享工作区（100 脏 / 78 暂存）+ electron 桌宠持续写运行时文件 → 文件锁使恢复路径更脆弱。

---

## 五、修复（已实施，commit `ee713c20`）

`.pre-commit-config.yaml` 第 7–11 行改写为：

```yaml
# 处置（[P1016-事故 2026-11-09] 修正——原"手工 stash 隔离"流程本身有害，已废止）：
#   ❌ 禁止 `git stash push --keep-index -- <pathspec>` 手工隔离：实测在 78 个已暂存文件
#      规模下会连同已暂存内容一起回退到 HEAD，并物理删除 13 个文件，需从合并提交
#      第二父整树 git checkout 恢复（本次事故已恢复并逐字节校验）。
#   ✅ 正确做法：直接 `git commit -- <path>`（只提交指定路径；pre-commit 自带 stash 只
#      作用于未暂存部分且恢复正常，已实测验证）。
#   ✅ 若 pre-commit 自动 stash 仍撞运行时文件锁（electron 写 rollout.jsonl / state.json）
#      → 先停 electron 桌宠再提交，而不是预 stash。
#   ℹ️ 需要只读备份时用 `git stash create` 或 `git write-tree`（均不改工作区）。
```

**验证**：YAML 校验通过；`ee713c20` 提交时 pre-commit 自带 stash **正常恢复**（日志 `Restored changes from ...patch`），证明新流程安全；提交后关键文件字节数不变、工作区 100 脏文件与 stash 备份原样保留。

---

## 六、教训与后续规范（红线）

| # | 规范 | 依据 |
|---|---|---|
| 1 | **禁止** `git stash push --keep-index -- <pathspec>` 做预隔离（任何规模） | 本次事故 |
| 2 | 提交只提交指定路径：`git commit -- <path>` | 已验证安全 |
| 3 | 撞运行时文件锁 → **先停 electron 桌宠**（4 进程）再提交 | P690-3 背景 |
| 4 | 需要只读备份 → `git stash create` / `git write-tree`（不改工作区） | git 语义 |
| 5 | 多线共享工作区：任何 `git stash`/`reset`/`checkout .` 前必须先 `git status` 确认暂存规模 | 规则Z |
| 6 | 事故恢复后必须**逐字节校验**（`Get-Item .Length` / `git cat-file -s`），不接受"看起来对" | 规则Q |

---

## 七、关联

- `.pre-commit-config.yaml`（第 7–11 行，本次修复）
- `docs/validation/_P系列专项文档统一索引.md`（P1016 索引治理 + 本次 P1017 登记）
- P1016（数字人形象修复 + 摄像头接入，事故发生于其索引治理提交期间）
- 规则Z（多执行线协作）、规则Q（诚实与独立判断）、规则M（P 编号）

---

## 八、事后核查：`stash@{0}` 与 `dcb24068` 的处置结论（2026-11-09）

> 本节是事故的**事后清理**，不是新事故。核查动机：工作区长期挂着 `stash@{0}`（"他线暂存的文件"），需判定是否应接收。**结论：无任何可接收内容，且"接收"若按字面执行 `git stash pop` 是破坏性回退。**

### 8.1 处置对象

| 对象 | 身份 | 状态 |
|---|---|---|
| `stash@{0}` | `WIP on master: 856b944c [P1016] 数字人形象修复与局域网摄像头接入` | 未删除、未 pop、未 apply |
| `dcb24068` | `On master: precommit-isolate-20261109`（本次事故的 stash 提交，已被 drop） | 仍可达（未 GC） |

### 8.2 `stash@{0}` 的四重判据

**判据一：与 HEAD 的差异面。** `git stash show --stat --include-untracked` 报 79 files / +6466 / −15507；`git diff --name-status HEAD 'stash@{0}'` 只列 **28 个有差异** → **51 个文件（64.6%）与 HEAD 字节相同**，即这些改动早已被 HEAD 采纳。

**判据二：28 个差异的方向。** `git diff --numstat HEAD 'stash@{0}'`：**21 个文件新增为 0**（HEAD 有、stash 完全没有），接收等于删除。清单：`P1004`(−319)、`P1005`(−357)、`P1006`(−468)、`P1014`(−120)、`P1015`(−145)、`P1017`(−115)、`P1018`(−450)、`P720`(−1002)、`P992`(−99)、`P997`(−125)、`P999`(−192)、`规则L根目录白名单存量审计`(−149)、`shutdown_coordinator.py`(−277)、`evolution_mixin.py`(−164)、`persistence_mixin.py`(−141)、`process_budget.py`(−259)、`demand_engine.yaml`(−25)、`unified_training.yaml`(−11)、`gradient_checkpoint.py`(−11)、`.github/PROJECT_RULES.md`(−27)、`.github/copilot-instructions.md`(−27)。余下 7 个文件含非零新增，见判据三——28 = 21 + 7，逐项可核。

**判据三：7 个"含新增行"文件的逐行定性——新增行全是 HEAD 已淘汰的旧实现**

| 文件 | +/− | 新增行性质 | 接收的后果 |
|---|---|---|---|
| `shard.py` | +4/−61 | 无 `_iter_chunk_names`、无 `list_keys`、`load_chunk` 无 `only_names` | **回退 P720 读侧流式**，重启恢复 4.03GB 全量反量化 |
| `training_step_mixin.py` | +1/−84 | 无 `_step_t0`、无 `no_op_offload_empty` 诚实 tag、无 `[P720-T]` 遥测 | **回退 `ed007e18`** |
| `training_step_p690_mixin.py` | +59/−280 | 185 行旧版，`load_module` 一次性全量加载 + 旧 `.npy` 迁移分支 | **回退三段式重写**，即 67.9% 跳过率的根因路径 |
| `system_orchestrator_phases.py` | +4/−45 | 无 P1006 `_pb_gate`、无 `[P1006] 装配决策点进程预算` 日志、无 `brain_skip_reason` | **回退 P1006** |
| `.pre-commit-config.yaml` | +3/−10 | 注释原文=「用 `git stash push --keep-index -- . ':(exclude)...'` 手工隔离他线改动，提交后 `git stash pop`」 | **把 §二 的破坏性流程写回配置**，后续任一线照做即复现事故 |
| `unified/training/orchestrator.py` | +3/−4 | docstring 停留 `checkpoint_layers 现状=null` | 回退 P1014 §十 修正 |
| `_P系列专项文档统一索引.md` | +1095/−75 | stash 1961 行 vs HEAD 941 行，编号只多 2 个（`P344`/`P483`，且均为旧正文顺带引用，非缺失登记） | 索引膨胀至 1961 行，违反规则M「只做导航、不承载技术事实」 |

**判据四：无未跟踪文件。** `git rev-parse --verify 'stash@{0}^3'` → `fatal: Needed a single revision`（RC=128），`git cat-file -p` 仅 2 个 parent。79 文件全部为已跟踪改动。

### 8.3 `dcb24068` 是本次事故的破坏态，不是可恢复内容

`git show --name-status --format='' dcb24068` 输出 **13 条全部为 `DD`**（双向删除）：`PROJECT_RULES.md`、`AGENTS.md`、`.trae/rules/project_rules.md`、`.cursor/rules/project_rules.md`、`assembly_budget.yaml`、`component_registry.yaml`、`weight_registry.yaml`、`model/brain_regions/vision.yaml`、`058_common_L4_0_engines_cognitive_p1.yaml`、`101_common_L4_0_engines_evolution.yaml`、`curiosity_engine.yaml`、`realtime_training_data.yaml`。与 §一 记载的「物理删除 13 个文件」逐项吻合；`+` 行过滤后为空（无实质新增）。**恢复该 commit 等于重演事故，禁止。**

### 8.4 已做与未做

| 项 | 状态 |
|---|---|
| `git stash apply` / `pop` | **未执行**——会回退 §8.2 表中 6 项已入库改造、删 17 个受跟踪文件、删 `multimodal_concepts_ab.json` 13090 行 |
| 单文件 `git checkout 'stash@{0}' -- <path>` | 未执行 |
| `git stash drop` | ✅ **已执行**（2026-11-09，用户引用该动作后明确授权）：原 `stash@{0}` commit = `7a977a1db6c964b9f962e7513e3e2f70af964915`、tree = `dde41cbb57036eee3f7517091f876f6fa1741431`；`git stash list` 现 **0 条**，`DROP_RC=0`；对象仍可达（`git cat-file -t` = commit，未 GC），另有 patch 存档——**双通道可恢复** |
| 完整 patch 归档 | ✅ `backups/stash_856b944c_数字人形象修复_P1016_20261109.patch`，1,430,414 B / 79 文件 / +6466 / −15507，与 `git diff --stat 'stash@{0}^1' 'stash@{0}'` 逐项一致，无 BOM 篡改 |
| 工作区 | 与核查前完全一致（2 个未暂存 `M` + 6 个未跟踪项），零写操作 |

### 8.5 判据（可复用）

1. 判断一条 stash 是否值得接收，**只看 `git diff HEAD stash --numstat` 的新增列**：新增为 0 的文件一律不接受；有新增的逐行定性，命中旧实现即弃。
2. `stash show --stat --include-untracked` 报「79 files」而 `--name-status` 报 78 条，差 1 条口径未明；以 `git diff --stat 'stash@{0}^1' 'stash@{0}'` 的 79 为准（原生基线对照一致）。
3. **「接受其他线的暂存文件」不等于 `git stash pop`**：stash 是旧快照时，pop 是回退而非接收。接收的正确形态是「确认已吸收 + 归档 patch」。
4. 事故类 stash 必须与事故 commit 一起定性：`stash@{0}` 是手工隔离流程的产物，`dcb24068` 是同一次事故的破坏态，两者互证，一并禁止恢复。

---

## 附：规则核对

- **规则M**：`allocate_p_number.py --next` 实时分配 P1017；索引登记本文件。
- **规则Q（诚实）**：事故影响面、13 文件清单、恢复证据全部如实记录；本线做字节级独立核实，未采信"口头恢复"。
- **规则U**：本文件头部已署名（作者/模型/工具/日期）。
- **规则G**：本文件 <500 行。
- **规则Z**：事故本质是多线共享工作区下的 git 操作风险，本文件给出跨线可执行的规范（§六）。

---

## 九、2026-11-13 复核：启动失败的真因是缓存目录不可写，不是 git 版本

> **溯源署名（规则U）**：作者=豆包办公 AI 代理；生成模型=不可见（按诚实约束标注，不编造版本号）；工具来源=豆包办公（Doubao Work）；生成日期=2026-11-13；事实来源=本机实测复现（临时仓库 3 轮 + 真实门禁 2 轮 + PATH 对照），复核状态=已独立验证通过。

### 9.1 被推翻的两条结论

| 原结论（2026-11-12 提交说明） | 复核实测 | 判定 |
|---|---|---|
| pre-commit 4.6.2 与 git 2.56.1(ucrt64) 的 `staged_files_only`→`git write-tree` **必撞** `.git/next-index-<pid>.lock.lock` | 缓存改到仓库内后，`git commit -- <path>`（含一个未暂存文件、走 stash 分支）**exit=0 提交成功**；`git stash`→`git checkout -- .`→apply 全程正常，未暂存文件内容原样保留 | **证伪** |
| 唯一技术方案是改 `.venv/Lib/site-packages/pre_commit/staged_files_only.py` 或换 git 版本 | 无需求。hook 内一行 `PRE_COMMIT_HOME` 即解决，不改任何第三方代码、不换 git | **证伪** |

### 9.2 真实根因（两层，均可复现）

**第一层：缓存目录落在 Python 的写盘范围之外（主因）**

`pre-commit` 默认缓存在 `%USERPROFILE%\.cache\pre-commit`。实测该目录对 `.venv\Scripts\python.exe` 及其子进程**不可写**，而 PowerShell 可写——同目录、同用户、两种结果：

| 探针 | 结果 |
|---|---|
| PS `[IO.File]::WriteAllText` 到该目录 | 成功 |
| Python `open(...,'w')` 到该目录 | `PermissionError: [Errno 13]` |
| Python `open(...,'w')` 到 项目根 / Desktop / `%TEMP%` | 项目根成功；Desktop、`%TEMP%` 均 `PermissionError` |
| Python `sqlite3` 写 `~/.cache/pre-commit/db.db` | `OperationalError: attempt to write a readonly database` |

于是 pre-commit 在 `main.py → store.mark_config_used` 处即死，报 `readonly database`；错误处理再写 `pre-commit.log` 又 `PermissionError`；换 `PRE_COMMIT_HOME` 到 `%TEMP%` 则在 `file_lock.lock` 上 `PermissionError`。**三次失败都在 startup，hook 一个都没跑到**——这才是"9 个闸门只能手动跑"的机制。

**第二层：被中断的运行留下 stale lock（次因）**

`git commit` 未给 `-m` 时等编辑器而被杀，实测在 `.git` 留下 `index.lock`（297 B）与 `next-index-<pid>.lock`（278 B）；此后提交报 `fatal: Unable to create '…/index.lock': File exists`。该报错形态与"必撞锁"高度相似，易被误判为 git/pre-commit 缺陷。

### 9.3 处置（已落地）

| 项 | 内容 | 验证 |
|---|---|---|
| hook 自设缓存 | `.git/hooks/pre-commit` 在 `HERE=` 之后插入 `PRE_COMMIT_HOME="$(cd "$HERE/.." && pwd -W)/pc-home"` + `export` | 临时仓库（项目根内）无任何环境变量下，pathspec 提交与普通提交 **均 exit=0**，stash/恢复正确 |
| 幂等安装器 | 新增 `scripts/install_precommit_hook.py`（缺 `HERE` 锚点即拒绝盲改；已改造则跳过） | `--check`/正常路径均实测；AST 校验通过 |
| 配置注释 | `.pre-commit-config.yaml` 记录缓存硬前提与"重装 hook 后须重跑安装器" | `pre-commit validate-config` exit=0 |

### 9.4 连带发现：门禁 1 的"5 个未登记根目录"是 git 查找失败的假阳性

`check_layer_taxonomy.py` 原用 `subprocess.run(["git", ...])`；git 不在 PATH 时 `_run_git` 返回 `None`，而 `None` 的语义是"不过滤、扫描磁盘全部目录"。实测 PATH 剔除 git 后，`build/ resources/ storage/ torchinductor_17880/ tiandao_audio_worker/` 被报为 5 条新增违规（exit=1）；git 在 PATH 时同一门禁该项 `[OK]`。**这 5 个目录从未进入 HEAD**，不是存量违规，`tiandao_audio_worker/` 的真实录音 `.npy` 也不必登记。

处置：`_git_exe()` 回退常见安装位置（与 `check_bat_crlf.py` 同一处置）；git 仍不可用时该检查项打印 `[SKIP]` 而非判违规。两模式实测：根目录白名单均 `[OK]`。

### 9.5 第三层：远程 hook 仓库初始化（缓存修好后才暴露）

缓存问题解决后，提交仍失败两次，分别死在 `git checkout -- .` 与 `git submodule update --init --recursive`。同一 stderr：

```
sh.exe: *** fatal error - NtCreateDirectoryObject(\BaseNamedObjects\msys-2.0S5-…): 0xC0000022
```

| 事实 | 证据 |
|---|---|
| `NtCreateDirectoryObject 0xC0000022` = 受限 Job 内无法创建 msys 命名共享对象 | 直接手跑 `sh .git/hooks/post-checkout` 正常返回；由 git 在其进程树内 spawn 才崩 → 非 msys 损坏，是 spawn 上下文 |
| ucrt64 git 调 `usr/bin` 的 msys sh | `git --exec-path` = `C:/Program Files/Git/ucrt64/libexec/git-core`，崩溃栈里 sh 来自 `C:/Program Files/Git/usr/bin/sh.exe` |
| 远程 repo 初始化必失败 | `.pre-commit-config.yaml` 的 `pre-commit-hooks` / `ruff-pre-commit` 需 clone github，而本机无国际网络；`Store` 按整份 config 做 install，即使这些 hook 全是 `stages: [manual]` |
| 9 个远程 hook 全部 manual 阶段 | 配置第 30/32/34/36/38/40/42 行（pre-commit-hooks 7 个）与 49/51 行（ruff 2 个）均标 `stages: [manual]` |
| 4 个 git-lfs hook 是噪声且必崩 | 本仓 `.gitattributes` 无 lfs 条目；`post-checkout`/`post-commit`/`post-merge` 任何触发 checkout 的流程都会撞同一崩溃，已移至 `.git/hooks-disabled-lfs/` |

处置：新增 `.pre-commit-config.local.yaml`（只含本地 9 闸门），安装器把 hook 的 `--config` 改写指向它；完整配置保留给手动阶段。

**结果**：提交 `071d0a3b` 走真实 hook 通过，9 个闸门 7 Passed / 2 Skipped(no files)，`Stashing…`→`Restored changes` 正常，未使用 `--no-verify`。

### 9.6 未解决项与边界（不主张全绿）

1. **门禁 1 仍 exit=1，唯一原因是一条他人未提交的注释**：`src/.../multimodal_input_assembler.py:74` 的 `# [2026-11-10 修复] 原为 5 个 ".."，解析到 C:\Users\17880\Desktop\configs\...`。核实：**HEAD 中不含该行**（`git show HEAD:` 该处是 5 个 `".."` 的旧代码），即该违规仅存在于他线工作区改动，非本次提交引入，也不是需治理的"存量"。**未写入基线**——写进去会永久掩盖一条真实新增违规。
2. **门禁判定面是脏工作区而非待提交内容**：324 条他线脏文件下，任何一条他线未提交改动都能让所有人的提交红掉。这是设计缺陷，改动面涉及共用门禁语义，未擅动。
3. **真实仓库的 stash 阶段未跑**：能过启动关不等于能过 stash 关；324 条脏文件 + electron 周期写入（P690-3 记录的 `unable to unlink` 风险）只能在真实提交时暴露。本线**没有**在真实仓库执行 pre-commit，以免改动他线工作区状态。

---

## 十、2026-11-13 根治：提交阶段改用 `run --files`，从机制上不再 stash

§九解决的是"提交能不能启动"，§十解决的是"提交会不会毁掉他线工作区"。后者是更危险的一条：它能静默丢数据。

### 10.1 为什么只能绕开，不能开关

pre-commit **没有**官方的"禁用 stash"开关，三层代码读死：

| 位置 | 内容 | 含义 |
|---|---|---|
| `run.py:419-421` | `with ExitStack(): if stash: enter_context(staged_files_only(...))` | 无 CLI 参数、无环境变量可关 |
| `hook_impl.py:108` | `files=()` 硬编码 | hook-impl 形态下 `args.files` 恒空 |
| `run.py:344` | `stash = not args.all_files and not args.files` | → hook-impl 下 `stash` 恒为 True |

`staged_files_only.py:51-90` 的实做：`git write-tree` → `git diff-index` 判有无未暂存改动 → 有则存 patch → `git checkout -- .` **丢弃全部未暂存改动** → `finally` 里 `git apply` 还原。

危险的本质是**丢弃范围**：`git checkout -- .` 丢的是工作区**全部**未暂存改动，不只是本次要提交的文件。还原一步失败（unlink、文件被占用、CRLF 冲突、钩子自身报错），他线改动就停在"已丢弃"状态。本仓多执行线共享同一工作区，实测已发生过一次（P1035 §12 记录：约 140 条他线未暂存状态未回到工作区，靠 patch 逐条重放才恢复）。

### 10.2 官方支持的无副作用路径

同一行 `run.py:344` 就是出口：**只要 `--files` 非空，`stash=False`，不进入 `staged_files_only`，不 checkout、不 apply。**

实测（2026-11-13，本仓真实工作区，141 条他线脏文件在场）：

```
python -m pre_commit run --config=.pre-commit-config.local.yaml --files scripts/check_pipeline_status.py
→ 10 个闸门全 Passed
→ 输出无 "Stashing unstaged files"（对照：hook-impl 形态必打这一行）
→ git status 计数 before=141 / after=141，DELTA=0
```

### 10.3 落地形态

| 文件 | 作用 |
|---|---|
| `scripts/precommit_staged_runner.py` | 取 `git diff --cached --name-only --diff-filter=ACMR -z` → `python -m pre_commit run --files <列表>`；把 git 所在目录注入 PATH（本机 PATH 常无 git，缺了 pre-commit 直接报 `FatalError: git failed`）；对"暂存文件在工作区又有未暂存改动"打 `[WARN]` |
| `scripts/install_precommit_hook.py` | 由"字段打补丁"改写为**生成整份 hook**：`exec "$INSTALL_PYTHON" "$HERE/../../scripts/precommit_staged_runner.py"`；仍注入 `PRE_COMMIT_HOME`；`--check` 按新形态判定 |

`.git/hooks/pre-commit` 已按新形态生成，`--check` exit=0。`pre-commit install` 会覆盖 hook，重装后必须重跑安装器——这一点与 §9.3 相同。

### 10.4 残余限制（知情，不隐瞒）

1. **检查面从 index 变成工作区**。`--files` 模式下 pre-commit 读磁盘内容而非 index。用 `git commit -- <pathspec>` 提交时二者一致；若先 `git add` 又继续编辑，闸门看新版、提交旧版 → runner 打 `[WARN]` 但**不阻断**（阻断会把"部分暂存"这个正常操作变成硬失败）。
2. **预警型闸门仍全扫工作区**。实测本轮传入 4 个文件，`tiandao-change-impact` 报"检测到 136 个变更文件"——它自行 `git diff` 而不看 `--files`。判据：它只输出建议、不阻断（Passed），属提示噪音；**所有阻断型闸门（重复类/导入/配置联动/目录分类法/契约/配置同步/管道台账）都以 `--files` 为判定面**，§9.6 第 2 条"门禁判定面是脏工作区"由此关闭。
3. **无暂存文件时 runner 直接 exit 0**，与 pre-commit 语义一致。

### 10.5 回滚

旧形态备份：`tmp/precommit_hook_backup_before_runfiles.txt`。回滚 = `pre-commit install` 重生成 hook-impl 形态（会立刻恢复 stash 行为），再按 §9.3 补缓存与 config 改造。**回滚即回到会丢他线改动的形态**，除确需全仓检查外不建议。

### 10.6 同批修正：台账频率失真

`concept-growth` 台账与源码注释标 **1Hz**，代码实为 `daemon.py:441 time.sleep(10)` = **0.1Hz**；注释原文"1Hz, 每10秒"本身自相矛盾。已改 4 处（`module_integration.yaml:60/99`、`daemon.py:11/257`），**只改注释与台账描述，运行行为零变化**。

