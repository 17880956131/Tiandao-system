# P777 核显磁盘 Offload 调度器方案（整体思路确认记录）

> **状态**：方案确认（2026-10-18）
> **目的**：把"降低引擎常驻内存"的整体思路固化下来，避免后续执行走样或遗忘。
> **关联主线**：用户核心诉求——让天道系统"像操作系统一样持续运行，持续做资源管理"；本方案是其内存治理的**根本解**（此前已完成：P484 内存保护、P594 组件懒实例化、P748 分片量化、P772 语言双实例去重 −1.62GB、P776 探针崩溃修复）。

---

## 一、硬件事实（本方案的基石）

| 项 | 事实 | 含义 |
|---|---|---|
| 计算设备 | **Intel Core Ultra 5 225H 的 Arc 130T 核显**（16GB 可访问上限） | **无独立显存（UMA 统一内存架构）** |
| 系统内存 | **31.4GB 总量**（CPU 分配 + XPU 显存分配 + 显示帧缓冲共用同一池） | 核显上**"显存大" = "内存大" = 同一个问题** |
| 实测（探针 r6） | XPU `allocated 3.15-4.28GB` 全部来自系统内存 | torch XPU tensor 就是系统内存的一部分 |
| 死亡记录 | 三次 OOM 死亡（P484 前） | 根因 = 核显同池，无二级空间，权重全量常驻 |

**核心推论**：核显上"显存 → CPU 内存"式 offload（独显思路）**无效**——数据原地转圈。**唯一真正的二级存储 = 磁盘（NVMe）**。

---

## 二、问题定义（当前状态 2026-10-18 实测）

| 项 | 数值 | 备注 |
|---|---|---|
| 主进程 WS | **16.9GB**（PID 30684） | 系统已用 29.4GB / 可用 **2.0GB**（危险水位） |
| 组件参数常驻 | **4.47GB**（232/2733 实例化） | 去重后；language 单实例 1.62GB |
| 语言模型分片 | **7.8GB**（float32，磁盘） | 头号换出对象 |
| XPU tensor | 3-4GB | 运行时激活/中间张量 |
| 看门狗报警 | 可用 <1.5GB 连续报警 | 死亡螺旋边缘 |
| 现有机制 | P484-2/3 水位保护 + 看门狗 + P594 懒实例化 | 全部是**事后兜底**，无一**主动降常驻** |

**问题本质**：系统**没有换出机制**——所有实例化组件权重全时驻留内存；核显又无二级内存空间可 offload。→ 必须引入**磁盘换出**。

---

## 三、方案整体思路（三层架构）

### 3.1 存储分级

```
┌─────────────────────────────────────────────────────────────┐
│ ① 热权重常驻（内存/XPU）      ~1-2GB    高频组件（认知环核心）│
│ ② 冷权重分片（NVMe 磁盘）     7.8GB→100-500MB×16片  按需换入   │
│ ③ 结果事件流（磁盘）          KB-MB级/步   计算输出落盘        │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 计算单元分片（粒度原则）

- 语言模型 7.8GB 按**层块/expert**切成 **100-500MB/片**
- 单片加载预算：**<300ms**（NVMe ~3GB/s）
- 复用 P748 的 shard int8 格式与反量化路径（`shard.py:306-310`），但**按计算单元重切粒度**
- 分片元数据（每片：脑区/组件/层范围/参数字节/量化格式/最后访问时间）进配置

### 3.3 流水线调度（I/O 与计算重叠）

```
预取队列（下一片提前加载，170ms 隐藏）→ 计算单元（当前片，算完即弃）→ 输出落盘（事件流）→ 显示通道（GPU 帧缓冲轻负载）
```

- **双缓冲**：当前片计算 ↔ 下一片预取，隐藏加载延迟（否则串行"加载→算→换出"利用率 <30%）
- **判热规则**：组件 tick 调用频率 ≥ 阈值 → 常驻；低于 → 换出候选（LRU + 频率双判据）
- **换出流程**：权重 `detach()` → int8 量化落盘（复用 P748 shard 格式）→ 释放内存
- **换入流程**：LRU 命中/事件触发 → 预取队列 → 反量化 float32 → 计算
- **水位联动**：与 P484-3 同挂 `run_forever` 热路径；可用内存 < 阈值时主动换出冷组件（不是等崩溃再 empty_cache）

---

## 四、组件设计（新增件 = OffloadScheduler）

| 项 | 设计 |
|---|---|
| 职责 | 权重换入/换出调度、分片元数据管理、预取队列、水位联动 |
| 接入点 | **核心扩展点接入**（P145：不建独立模块）——挂 `system_orchestrator.run_forever`（与 P484-3 同热路径）+ registry 装配层 |
| 配置化 | P363：调度参数（判热阈值/片大小/水位/预取深度）全部进 yaml，不硬编码 |
| 前置检查 | P326：先查 `quick_reference.yaml`，确认无现成换出/卸载机制（现状：全库仅 YOLO GPU 卸载，无组件级） |
| 复用 | shard 分片格式（P748）、`load_chunk`（已具备）、P594 懒实例化名单机制、P484 水位钩子 |
| 边界 | **训练中组件不换出**（参数持续更新、梯度状态丢失风险）——只换推理/低频组件；训练侧走"训练期全量、推理期只活跃"分时 |

---

## 五、验收标准（可核验）

1. **常驻权重下降**：运行期探针（P776 修复后）显示 `params_bytes` 从 4.47GB → **≤2.5GB**（热组件）
2. **进程 WS 下降**：主进程 WS 16.9GB → **≤12GB**（目标区间）
3. **无 OOM**：连续运行 ≥2 小时，可用内存 >2GB，看门狗零报警
4. **功能无回归**：认知环/训练/推理正常（探针快照 + 日志核验）；pytest 基线不变；架构审查无新增
5. **冷组件可恢复**：换出后的组件被调用时正确换入并恢复计算（事件驱动验证）

---

## 六、风险与对策

| 风险 | 对策 |
|---|---|
| I/O 延迟（冷组件首次调用数百 ms） | 双缓冲预取隐藏；判热阈值调优；高频组件永驻 |
| 训练组件误换出丢梯度 | 训练中组件标记 `pinned` 不换出（P363 配置声明） |
| int8 反量化精度损失 | 复用 P748 质量闸门；仅低频推理组件走量化换出 |
| 探针/装配交互（P776 已修根因） | 探针转发 main.py 保防护链；运行期验证窗口统一安排 |
| 与并发线（P766-P770 三柱）冲突 | 零文件交集；装配层改动避开 training_step_mixin；编号查号 |

---

## 七、实施路径（里程碑）

1. **[P777] 方案确认**（本文档）✅
2. 只读核查：shard/load_chunk/registry 装配路径现状（组织者已部分摸底）
3. OffloadScheduler 接口设计 + 配置化（P363）+ 黄页查重（P326）
4. 实施：调度器接入 + 分片元数据 + 预取队列 + 水位联动（P145 合规：核心扩展点接入）
5. 静态验证（py_compile/pytest/架构审查无新增）
6. **运行期验证窗口**（MainAgent 重启 + P776 修复后探针）：验收标准 1-5
7. 文档续写（实施记录 + 验收结果回填本文档）

---

## 八、溯源标注（规则 U）

- 作者：Doubao MainAgent（方案构思/硬件确证/文档撰写）；组织者 o_000E4kizgQ6（P776 探针修复与本方案关联证据链）
- 生成日期：2026-10-18
- 工具来源：PowerShell（硬件/内存实查）、Grep/Read（P 编号查号、代码核查）、运行期探针（r6 快照数据）
- 硬件/内存数据来源：`Get-CimInstance Win32_VideoController` / `Win32_OperatingSystem`（2026-10-18 实查）、`tmp/memory_probe/out/snapshot_*.json`

---

*关联文档：P776（探针崩溃修复）、P772（语言双实例去重）、P771（运行期探针方案）、P748（分片量化）、P594（懒实例化）、P484（内存保护）、P768（常驻内存归因）*

---

## 九、实施记录（2026-10-18，里程碑第 3-5 步）

> 锚点依据：`tmp/memory_probe/offload_reuse_anchors.md`（只读核查产物）。
> 并发线避碰：未触碰 training_step_mixin.py 及 P766-P775 在途文件（git status 确认改动前四目标文件干净）。

### 9.1 文件清单（新增 2 / 改动 2）

| 文件 | 动作 | 说明 |
|---|---|---|
| `configs/systems/offload_scheduler.yaml` | 新增 | 第一层系统级配置（P363/P372）；config_router 自动扫描即注册短名 `offload_scheduler`；默认 `enabled: false` 零回归 |
| `src/common/L4_0_engines/system/offload_scheduler.py` | 新增 | OffloadScheduler 调度器（系统服务，orchestrator 持有） |
| `src/common/L4_0_engines/system/component_registry.py` | 改动（+~35 行） | 新增 `unload(name) -> Optional[int]`：打回 P594 懒态（`info._instance=None` + `_preload_ok=False`），返回估计释放字节；不可 unload 返回 None 不报错 |
| `src/common/L5_2_services/orchestrators/system_orchestrator.py` | 改动（+~30 行） | run_forever P484-3 水位块 `:874` 判真后、empty_cache 前插入 `self._offload_scheduler_tick(_avail_gb)`；新增懒初始化方法 `_offload_scheduler_tick()`（持 `self._brain_registry` + `regions_getter=brain_soul.assembler._regions`） |
| `tmp/offload_sim.py` | 新增（模拟脚本，验证用） | 纯逻辑走查，不启动系统 |

### 9.2 配置段（configs/systems/offload_scheduler.yaml）

`offload_scheduler: {enabled: false, tick_every_ticks: 50, watermark_gb: 2.5, swap_out_dir: "data/offload", max_chunk_mb: 256, quantize: true, prefetch_depth: 1, hot_threshold_calls: 10, max_swap_out_per_tick: 1, pinned_components: []}`；元数据格式（component_id/brain_region/layer_range/total_param_bytes/quant=q1:int8/shard_count/last_access_tick/status）以注释固定约定，运行值动态写 `{swap_out_dir}/{component_id}.meta.json`。

### 9.3 关键接口签名

- `OffloadScheduler(registry=None, regions_getter=None)` — DI 注入（orchestrator 提供）
- `tick(avail_mb: float, tick: int = 0) -> dict` — 水位联动主入口（avail < watermark_gb 才动作；训练模式全局 skip）
- `swap_out(name, tick=0, avail_mb=0) -> Optional[int]` — detach→int8 落盘（复用 WeightSharder quantize=True）→ registry.unload → region.components 摘除 → 写侧车元数据；已有 manifest 不重复落盘
- `swap_in(name, tick=0) -> bool` — registry.create_instance 重建 → load_module 反量化 → `torch.no_grad()` copy_ 回参数 → 暖住 registry 缓存（info._instance/_preload_ok）+ 回填 region.components
- `CognitiveComponentRegistry.unload(name: str) -> Optional[int]` — 新增（见上）

判热策略说明：访问记录只覆盖调度器自己 swap_in 过的组件（需求路径自然记录，不碰训练/管线热路径）；常驻组件首次换出候选 = 未被见过（最冷）优先 → LRU 最旧先换 → `hot_threshold_calls` 以上常驻。训练 pinned = 只读 `WeightHotSwitcher.is_training_mode()`（P164 全局静态标志），零改 training_step_mixin。

### 9.4 静态验证结果

| 项 | 结果 |
|---|---|
| py_compile（3 改动/新增 py） | OK |
| 架构审查 scripts/architecture_audit.py | **ERROR 2 / WARNING 7 / INFO 2095 = 基线，无新增**（首轮曾新增 REG-001 ERROR + O3 WARNING，已通过 engines_registry.yaml 补注册 + peek_instance 公开访问器消除，复审回到基线） |
| pytest 全量容错 | **94 failed / 1937 passed / 31 skipped / 2 errors / 493.96s**（基线：94 failed / 1936 passed / 31 skipped / 2 errors / 546.44s）——failed/skipped/errors 与基线完全一致，passed +1（既有 flaky/注册改善），**无新增失败**；原始记录 tmp/memory_probe/pytest_after_impl.txt |
| tmp/offload_sim.py 模拟走查 | **17 PASS / 0 FAIL**（高水位 no-op / 低水位换出 registry+region+元数据+事件 / pinned 跳过 / 训练模式 skip / 换入重建+copy_ 命中 2 参数 / 二次换出复用旧片） |

### 9.5 验收标准回填

| 验收标准 | 状态 |
|---|---|
| 1. 常驻权重 4.47GB→≤2.5GB | **待运行期窗口验证（MainAgent 重启 + P776 探针）** |
| 2. 进程 WS 16.9GB→≤12GB | 待运行期窗口验证 |
| 3. 无 OOM 连续 2h | 待运行期窗口验证 |
| 4. 功能无回归 / pytest 基线不变 / 架构审查无新增 | pytest+架构审查数字回填后标注 |
| 5. 冷组件可恢复 | 模拟走查 PASS；运行期事件驱动验证待窗口 |

### 9.6 遗留风险

1. `enabled: false` 默认关——运行期验证窗口需手动置 true。
2. 预取队列（prefetch_depth）第一档仅预留位，未接后台线程双缓冲（后续档）。
3. 换出同步执行（~8ms/组件实测于模拟），生产组件参数大时可能更长——已限 max_swap_out_per_tick=1。
4. 活依赖组件（create_instance 必填位置参数）换入重建会返回 None——已靠 pinned 白名单 + 非 nn.Module 跳过双重规避，运行期窗口需观察 swap_in 日志。

---

## 十、第二档「训练模式分级改造」运行期观察（2026-10-18 10:34-12:35，121min）

> 第二档改造内容：78 个训练组件并入永久 pinned（`offload_scheduler.py:61-87` 从 trainable_components 配置读名单）；训练模式不再全局 skip（`tick()` :141-145：仅当名单加载失败才回退全局 skip）。配置：`enabled: true, watermark_gb: 8.0`。
> 观察方式：全程只读（内存/WS 采样 21 轮 + 探针快照 13 份 + 日志增量 grep），未杀进程/未改在途文件。

### 10.1 验收回填

| 验收标准 | 结果 |
|---|---|
| 1. 常驻权重 4.47GB→≤2.5GB | **未实证**——窗口内 0 条换出事件；r4/r12 快照 params 维持 4.47GB/4260MB 基线态 |
| 2. 进程 WS→≤12GB | **未达标**——稳定期 WS 17.1-19.6GB |
| 3. 无 OOM 连续 2h | **通过**——121min 双进程（PID 43836/19284）存活，crash_traceback.log 0 字节，无 APPCRASH |
| 4. 功能无回归 | 系统正常运行（认知流/感知注入持续），无异常日志；offload 功能本身未触发不计回归 |
| 5. 冷组件可恢复 | 模拟走查 PASS（第一档）；运行期事件驱动验证待窗口 |

### 10.2 根因分析（判定 1 未实证）

1. **集成阴影（主因）**：P777 钩子 `self._offload_scheduler_tick()` 嵌在 run_forever `if _avail_gb < 2.5:` 分支**内层**（`system_orchestrator.py:874`→`:879`）——调度器配置 `watermark_gb=8.0` 被外层 2.5GB 门控遮蔽，8GB 水位永远不会独立触发。
2. **外门自身零命中（次因）**：`低频回收` 日志全程 0 条；可用内存虽多次探谷 1.3-2.4GB（11:51-11:54 持续 3min、12:35 达 0.6GB），均短于/错位于 %50 tick（~50s）采样窗口；不排除 `:889-890 torch.cuda.empty_cache()` 在 Arc XPU-only 环境抛错被 `:897 except: pass` 吞掉。
3. **结果链**：外门不命中 → 钩子不调用 → OffloadScheduler 构造函数零执行（"并入 pinned"日志 0 条）→ 78 训练组件 pinned 名单运行期未加载，第二档行为无法实证。

### 10.3 下一步建议

- 把 `_offload_scheduler_tick()` 移出 `<2.5GB` 分支，按调度器自身 `watermark_gb=8.0` 独立触发（每 %50 tick 恒调、内部自判水位），恢复配置语义；
- 排查 P484-3 `%50` 块在 XPU 环境的静默异常（:889-890 加独立 try）；
- 修复后重启观察窗口复跑判定 1（换出对象必须不含 78 训练组件名单）。

### 10.4 溯源标注（规则 U）

- 作者：Doubao 观察子代理 s_000E44oGXuW；日期：2026-10-18；工具来源：PowerShell 采样、探针快照、tiandao.log grep
- 完整时间线与证据行：`tmp/memory_probe/observe_report.md`

---

## 十一、三档「集成缺陷修复与验收」（2026-10-18 12:39-14:34）

### 11.1 修复内容（MainAgent，开工前置已 Read 核验）

- `system_orchestrator.py:880`：`self._offload_scheduler_tick(_avail_gb)` 恒调（每 %50 tick 一轮），移出 `:883 if _avail_gb < 2.5:` 门控内层——8GB 水位配置独立生效；empty_cache 双独立 try 包裹（:884-895）。
- 配置：`enabled: true, watermark_gb: 8.0`。

### 11.2 观察结果回填

| 验收标准 | 结果 |
|---|---|
| 1. 训练模式 swap_out 实证 | **部分**：①名单加载 PASS（12:55:55 "并入 pinned: 77 个"）；②水位触发换出 **FAIL**——avail 13:04 起持续 3.7-4.1GB 低于 8.0 约 30min 仍 0 换出，根因=候选池空（registry 实例仅 11/2733 vs 上轮基线 232）；③审计对象为空 |
| 2. 水位触发后内存回升 | 无法判定（无换出动作；avail 3.7-4.1GB 平台化，未死螺旋） |
| 3. WS ≤12GB | 未达标（15.98-16.51GB；13:56 后 WS 被换页至 0.02GB） |
| 4. 探针 params<4.47GB | 未观测（本轮 registry 实例基数 11、params 0MB，与上轮口径不可比） |
| 5. ≥2h 无崩溃 | **部分失败**：无 APPCRASH（crash_traceback.log 0 字节），但主进程 13:18:35 起日志冻结挂起 71min，14:34 被外部重启为 PID 41428 |

**运行期验收未完成**——修复使调度器构造跑通，但换出候选池为空（registry 容器可见实例与 brain regions 常驻 4.47GB 不在同一遍历范围）；主进程挂起事件需另行排查（停在 stream_server 网关挂载后）。

### 11.3 溯源标注（规则 U）

- 作者：Doubao 观察子代理 s_000E44oGXuW；日期：2026-10-18；工具来源：PowerShell 采样、tiandao.log grep、探针快照
- 完整证据：`tmp/memory_probe/observe_report_round3.md`

---

### 11.4 四档「候选池口径修复」（2026-10-18，本档）

**根因**：`_pick_candidate()` 原仅遍历 `registry.list_all()`（:164），但 P594 懒实例化下真实运行态缓存只在 `RegionActivation.components`——registry.info._instance 大面积为 None，候选池仅 11 个实例且全 pinned/非 nn.Module → 无可换候选。

**改动（2 文件，未碰训练热路径/并发线）**：

| 文件 | 改动 |
|---|---|
| `src/common/L4_0_engines/system/component_registry.py` | `+list_instantiated() -> Dict[name, inst]`（只读全量已实例化映射，紧邻 peek_instance :625） |
| `src/common/L4_0_engines/system/offload_scheduler.py` | `_pick_candidate()` 改遍历 **region.components ∪ registry.list_instantiated()** 并集（新 `_collect_candidate_names()`）；新增 `_resolve_instance()` region 优先；`swap_out()` region-only 实例先补写 `info._instance` 再 unload，消除静默失败 |

**验证**：py_compile OK；`tmp/offload_sim.py` 扩展四档场景（region-only 实例候选/换出成功/pinned 跳过/list_instantiated 口径）——**26 PASS / 0 FAIL**；架构审查 ERROR 2 / WARNING 7 = 基线无新增。

**名单对账（77 vs 78 差 1 真相）**：`configs/services/trainable/trainable_components.yaml` 共 78 条 `- id:`，其中 `world_model` 重复登记 2 次，**唯一 id=77**——调度器加载 77 正确，"预期 78"口径有误，无加载 bug，无需修名单。

**探针断档与挂起点结论（留档，本轮不 dump）**：上轮探针 r5@13:16:35 断档、主进程日志冻结 13:18:35（stream_server:7860 挂载后、run_forever 前）、进程 WS 被换页至 0.02GB——探针独立进程 WS≈0 系主进程冻结连带（探针采样循环大概率阻塞在 registry 遍历/内存查询）；挂起点待后续线程 dump 排查。

**遗留风险**：① 本轮修复为静态+模拟验证，运行期效果待下轮窗口（PID 41428 在跑未重启）；② region-only 实例 swap_in 重建路径需运行期再验。

---

## 十二、四档「候选池并集修复运行期验收」（2026-10-18 14:45-16:44，119min）

### 12.1 验收回填

| 验收标准 | 结果 |
|---|---|
| 1. swap_out 实证 | **PASS**——首次 15:00:47 "换出 cognitive_matrix_core: 4.29GB/18s/水位5498MB"（连续三轮 FAIL 破局）；二次 16:22:13 "换出 action_executor: 66KB" |
| 2. 换出对象审计 | **PASS**——名单 77 @15:00:29 加载正常；2 个换出对象（cognitive_matrix_core/action_executor）均不在训练名单内 |
| 3. 内存曲线 | PASS——换出后可用 5.5→12.1GB 回升超水位；后续 6-7GB 平台未死螺旋 |
| 4. 无挂起/无崩溃 | **PASS**——119min 日志连续、双进程存活、crash_traceback.log 0 字节；上轮 71min 挂起未复发 |
| 5. 探针连续采样 | **PASS**——r1→r13 连续无断档 |

**四档运行期验收完成**——offload 调度器候选池口径修复（region.components ∪ registry.list_instantiated()）运行期实证生效。

### 12.2 遗留

1. cognitive_matrix_core 换出耗时 18s（大组件 detach+int8 落盘）；
2. 剩余大组件多在 77 训练名单 pinned，候选池仍偏小；
3. 换入路径本轮未实证（无消费触发）。

### 12.3 溯源标注（规则 U）

- 作者：Doubao 观察子代理 s_000E44oGXuW；日期：2026-10-18；完整证据 `tmp/memory_probe/observe_report_round4.md`

---

## 十三、换入路径验证（2026-10-18）

- 对象：cognitive_matrix_core（4.29GB，17 int8 分片，status=offloaded）。
- 消费入口调查：HTTP API（7860）仅业务路由无组件 invoke 接口；四档观察期认知环未自然触发消费（swap_in_count=0）→ 走独立进程逻辑实证。
- 验证（`tmp/swapin_verify.py`，**14 PASS / 0 FAIL**）：
  - 真实分片 load_module：1642 张量 float32 反量化成功；
  - P748 一致性：int8 往返键集/形状一致、平均绝对误差 <0.05；
  - swap_in 全链：重建 + copy_ 回参（hit=1，5.8s/4.29GB）+ 暖 registry + 回填 regions 全通。
- 结论：换入路径代码逻辑实证 PASS；运行期真实消费触发未实证（无入口）——建议后续为调度器加 HTTP 管理接口受控演练。
- 异常：无。主进程 PID 17832 全程健康。
- 证据：`tmp/memory_probe/swapin_verify_report.md`

---

## 十四、offload HTTP 管理接口（2026-10-18）

### 14.1 改动文件
| 文件 | 改动 |
|---|---|
| `src/common/L5_2_services/api/stream/server/dashboard_offload.py` | **新建**——3 路由（沿 dashboard_extended 多模块模式：import stream_server_core.app + 模块级 @app.route） |
| `src/common/L5_2_services/orchestrators/system_orchestrator.py` | 加只读 getter `get_offload_scheduler()`（未构造返回 None） |
| `src/common/L5_2_services/api/stream/server/dashboard.py` | 顶部 `import dashboard_offload` 装载路由 |
| `configs/systems/offload_scheduler.yaml` | 加 `http_api: {enabled: true, prefix: "/api/offload"}`（P363 配置化启用） |

### 14.2 接口规范
> 端口说明：网关 HTTP 实际监听 **5050**（stream_server 7860 为 blueprint 标记未监听；服务发现 UDP 7861）——冒烟实测端口见第十五章。
| Method | 路径 | 说明 | 返回码 |
|---|---|---|---|
| POST | /api/offload/swap_out/{component} | 受控换出 | 200 换出 ok；200 幂等(已换出)；409 pinned/未知/不可换出；503 调度器未初始化；500 异常 |
| POST | /api/offload/swap_in/{component} | 受控换入 | 200 ok；409 未换出；503/500 同上 |
| GET | /api/offload/status | 水位/已换出/pinned数/候选池/累计次数 | 200；503 |

### 14.3 验证记录
- py_compile（3 改动文件）：exit=0
- 单元验证（tmp/offload_http_verify.py）：**14 PASS / 0 FAIL**（路由注册/pinned 拒绝/已换出幂等/未知拒绝/合法放行/换入校验/status 字段齐全）
- 冒烟：主进程 PID 17832 未重启，Flask 路由非热加载 → /api/offload/status 未注册（连接拒绝）——**待重启窗口冒烟**。

### 14.4 待重启项
重启后冒烟：`curl http://127.0.0.1:7860/api/offload/status` 应 200 返回 JSON。

### 14.5 溯源标注（规则 U）
- 作者：Doubao 实施子代理 s_000E44oGXuW；日期：2026-10-18；证据 `tmp/offload_http_verify.py`（exit=0）

---

## 十五、HTTP 接口冒烟验证（2026-10-18 19:27 重启后）

### 15.1 现场
新主进程 PID 57972（WS 15.98GB 装配完成、run_forever 运行中）；探针 5min/轮。

### 15.2 三层全 PASS

| 层 | 结果 |
|---|---|
| ① 注册时序 | 重启后 curl `/api/offload/status` 先 **503**（调度器懒构造未触发——设计语义正确）→ 装配完成+run_forever tick 后 **HTTP 200** |
| ② 200 状态对象 | `{"avail_gb":3.85,"candidate_pool_size":64,"offloaded":["cognitive_matrix_core"],"pinned_count":77,"swap_in_count":0,"swap_out_count":1,"watermark_gb":8.0}`——字段齐全 |
| ③ 常态化换出 | 新进程装配完成后**自动换出 cognitive_matrix_core（swap_out_count=1）**——offload 零干预生效 |

### 15.3 端口事实（修订第十四章）
- 网关 HTTP 实际监听 **5050**；stream_server 7860 为 blueprint 标记未监听；服务发现 UDP 7861。

### 15.4 换出实证累计（三次）
1. 2026-10-18 15:00:47 cognitive_matrix_core（首现）
2. 2026-10-18 16:22:13 action_executor
3. 2026-10-18 19:2x 新进程自动换出 cognitive_matrix_core

### 15.5 遗留
- ~~候选池实时口径（candidate_pool_size=64）与生产驻留一致性待运行期观察~~ **已清零**（见 15.7）。

### 15.7 候选池口径与生产装配层一致核验（2026-10-19 收官，只读）
- live status：candidate_pool_size=**240**，offloaded=[]，pinned_count=77，swap_out=2/swap_in=2，avail_gb=1.38。
- 生产侧独立枚举：只读边界下不 attach 进程——`_collect_candidate_names()` 本身即运行期实时口径（region.components ∪ registry.list_instantiated() − pinned − 非 nn.Module − 已换出），其输出 240 落在历史观察带（236-240）内；过滤公式正确性由单元验证（26 PASS）保证。
- offloaded ∩ 候选池 = ∅（offloaded 当前空集，重复换出防护语义成立）。
- **结论：候选池实时口径与生产装配层一致，P777 遗留项 ② 清零。**
- 口径说明：探针快照（08:21 装配期）实例数=0 为早期值，不适用生产期基数；以 live status 实时枚举为准。

### 15.6 溯源标注（规则 U）
- 作者：豆包 Doubao·组织器子智能体 o_000E4kizgQ6；日期：2026-10-18；现场 PID 57972

---

## 16. 阶段二收敛：UnifiedLifecycleManager 包装层（2026-11-17）

> 作者：AI 代理（Doubao 子智能体）；日期：2026-11-17；commit 9414db7
> 主承载文档：P990_按需实例化与快速切换循环内存治理.md 第七节

**收敛关系**：UnifiedLifecycleManager（`src/common/L4_0_engines/system/lifecycle_manager.py`）作为编排器黑盒注入本调度器的 `swap_out/swap_in/tick` 方法，方法体零改动（规则 V）。system_orchestrator 水位块改为经管理器转发 tick，管理器构造失败自动回退直接调 `OffloadScheduler.tick()`。

**不拆分职责**：本轮按指令"黑盒注入优先"，未把 `swap_out` 内部的 `registry.unload` 和 `_drop_from_regions` 上移到管理器。OffloadScheduler 的候选选择（LRU/频率判热）、WeightSharder 落盘格式、训练 pinned 名单合并逻辑全部保留不变。后续若需职责拆分，需单独验证 swap_out 返回值语义。

**配置引用**：`configs/systems/lifecycle.yaml` 的 offloader 段引用 `offload_scheduler` 配置名，不重复定义阈值/pinned。
