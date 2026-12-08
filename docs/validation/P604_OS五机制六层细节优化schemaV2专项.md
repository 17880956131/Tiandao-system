# P604 OS 五机制 → 六层分层细节优化（schema v2）+ 续推收尾

> 主题：把操作系统组件治理五机制落到六层分层配置细节（契约先行/按需装配/依赖拓扑/分区异构/活着可观测），activity_layers.yaml 升级 schema v2 + 自动重归层脚本；同批完成线 1 收尾（存量 100% 判定）+ 线 2 续推契约装配。
> 日期：2026-10-11
> 状态：✅ 完成
> 前置：P602（六层金字塔 v1）→ P603（并发流硬件探测统一化）→ 本专项（schema v2 + OS 五机制 + refresh 脚本 + 收尾；P603 已被并发流先占，本专项用 P604）

## 一、任务 A：续推收尾

### 线 1 收尾（D）：存量 2581 **100% 四态判定**
- 收尾 50 条（线 2 保留域未覆盖条目）：A 24 / B 20 / C 3 / D 3；B/C/D 18 条落盘（12 分片）。
- 累计四态：A ~1401 / B ~882 / C ~260 / D ~44；B/C/D 落盘累计 infra_sink 640 / pending_assembly 159。
- 判定表四件套 batch1(323)+batch2(872)+batch3(1342)+batch4(50)，unique id 2581 全覆盖；全量加载 231 分片 0 失败。

### 线 2 续推（sensory/vision/attention 97 条 → 7 条真装配）
| id | 装配 yaml | stage | forward 实证 |
|---|---|---|---|
| attention_network | attention_gating.yaml | association | (2,256)→(2,256) finite |
| optimized_four_head_attention | attention_gating.yaml | association | (2,512)→(2,512) finite |
| spatial_gradient_attention | attention_gating.yaml | association | (2,256)→(2,256)+weights finite |
| vision_localizer | sensory_input.yaml | neuron_foundation | (2,128)→[(2,1,32,32),(2,1,8,8)] finite |
| vision_understander | sensory_input.yaml | neuron_foundation | (2,128)→[(2,128),(2,16)] finite |
| vision_shared_vae | sensory_input.yaml | sensory_input | (1,3,64,64)→(1,3,64,64) finite |
| yolo_visual_encoder | sensory_input.yaml | sensory_input | (1,3,224,224)→(1,256) finite |

**invoke 93→100**；线 2 累计三批已装配 **11 条**（1+3+7，89→100）。90 条 pending_contract（vision 管线服务 ~60 / attention 未实证变体 27 / 抽象基类 3）。

## 二、任务 B（本轮核心）：OS 五机制 → 六层 schema v2

`configs/model/activity_layers.yaml` 升级 **schema v2**（`_meta.schema_version: "2.0"`，v1 完全兼容——items 仍为扁平 id 列表，旧读取方不受影响）：

| OS 机制 | 落字段 | 覆盖 |
|---|---|---|
| 契约先行（DriverEntry 门禁） | registered.detail[].contract ∈ contract_ok/no_di/service_or_io/abstract/unknown | **1427/1427 全覆盖**：contract_ok 743（A 526+C 217）/ service_or_io 584（B）/ unknown 100（D 24+判定表未覆盖 76）；abstract 实测 0（抽样 13 条 AST 复核未检出形式抽象，如实标不编造） |
| 按需装配（总线枚举→probe→绑定） | assembled.detail[].via = assembly文件#invoke#method#stage | 38/38 全量 |
| 依赖拓扑（systemd After=） | wired.detail[].via（文件:行号）+ .requires（关联 id） | 213/213 via 全量；requires 33 条有 wiring_rules 边、180 条空（仅被字符串命中无显式依赖，如实） |
| 分区异构 | 各层 groups 分组 | registered 按 contract 分 3 组；assembled 按 region 分脑区 |
| 活着可观测（健康检查） | alive.detail[].proven（实证方式+时间戳）+ .count_hook（配置声明） | 30/30 全量；count_hook={enabled:false,counter_key,sample_interval:100}——**只落配置结构，未改引擎代码** |

### 自动重归层脚本 `scripts/refresh_activity_layers.py`
- 扫描 assembly/*.yaml invoke 块 → 分片解析 class_path → probe 实例化 → forward 有限非 NaN → 绑定归层；自动字段扫描重生 + 手工字段（contract/requires）保留合并。
- **实跑验证**：当前态计数与 P602 基线完全一致（1427/213/38/32/30，count==items==detail）；**新增装配→重归层演示**：临时追加 demo invoke 块 → 扫描 98→99、via 正确解析 → 演示后已还原（git status 无残留）。
- 对账：activity_layers_detail.csv 2858 行，新列（contract/via/requires/proven/count_hook_enabled/group）齐全，层级分布与 yaml 一致。

## 三、任务 C：ag_only 归属清单（仅清单+建议，不落定）
- `data/audit/ag_only_attribution.csv` + `.md`：**实读 27 条唯一 id**（auto_discovered 10 + ag_only_unresolvable 23 去重 6；任务书预期 47，实读为准）。
- 按域分组：model/cognitive 12 / perception/visual 7 / physics 4 / service/infra 2 / training 1 / language bridge 1；16 条位于 `_component_set_backup`（建议挂起/归档）。
- 最终归属裁决留用户，未改任何 yaml。

## 四、验证证据

| 项 | 证据 |
|---|---|
| schema v2 yaml | configs/model/activity_layers.yaml（safe_load 通过，schema_version 2.0） |
| refresh 实跑 | scripts/refresh_activity_layers.py + 当前态计数与 P602 一致 + demo 重归层 98→99（已还原） |
| contract 抽样复核 | tmp/audit_out/contract_sample_verify.txt（13 条 AST） |
| 线 1 收尾 | tmp/audit_out/shardD_batch4_final.csv + shardD_fullload7.txt |
| 线 2 续推 | tmp/line2c_verify_out.txt（INVOKE 100）+ tmp/audit_out/line2c_report.md |

## 五、改动文件清单

- `configs/model/activity_layers.yaml`（重生成 v2）
- `data/audit/activity_layers_detail.csv`（升级列）、`data/audit/ag_only_attribution.csv` / `.md`（新增）
- `scripts/refresh_activity_layers.py`（新增）
- 线 1：`configs/model/module_registry/**/*.yaml`（12 分片，status 18 条）
- 线 2：`configs/model/cognitive/assembly/attention_gating.yaml`（+3）、`sensory_input.yaml`（+4）

未 git add/commit（主控收口）；未碰 P593/P594 在途文件；零删文件；未改算法源码；count_hook 未动引擎。

## 六、诚实边界

- abstract 枚举实测 0 条：抽样未检出 ABCMeta/abstractmethod，如实标 contract_ok 而非编造 abstract。
- wired 180 条 requires 为空（无显式依赖声明）如实；registered 100 条 unknown 待重判如实。
- 任务 C 以实读 27 条为准（47 预期不符已标注）；demo 演示已完成还原（git status 确认）。
- refresh 为生成器：自动字段扫描重生 + 手工字段保留合并；后续新增装配后跑 `scripts/refresh_activity_layers.py` 即自动重归层（机制自动化，非手工改计数）。

---

## 附录 A：ag_only 27 条归属裁决落盘（主控裁决，写死执行）

> 2026-10-11 | 对 `data/audit/ag_only_attribution.csv` 中 27 条唯一 id 做最终归属裁决，落盘进 `configs/model/activity_layers.yaml`（schema v2）。

### A.1 裁决表

**9 条 → registered 层 + contract=contract_ok + consumer_candidate（建议消费位点）**

| id | consumer_candidate（消费位点） |
|---|---|
| alignment_ensemble | encoder_alignment_layer |
| causal_reasoning | cognitive_matrix |
| depth_estimator | 视觉depth链 |
| diffusion_predictor | 世界模型预测链 |
| energy_model | 代谢链 |
| multimodal_language_bridge | 语言桥(已有世代权重) |
| recurrent_memory | hippocampus/memory链 |
| unified_multimodal_encoder | sensory编码链 |
| experience_replay_buffer | 训练引擎(training/infra) |

**2 条 → registered 层 + contract=service_or_io**（编排/校验设施，不进训练图）
- training_orchestrator_core、three_layer_checkpoint

**16 条 → special_archived（新增段，与 special_superseded_deprecated 并列）**
- 全部位于 `_component_set_backup/` deprecated，保留源码备份不删，归档段可查，不进训练图
- brush_stroke、camera_action、optical_flow_l412、perception_jepa_encoder、vision_encoder_vision、attention_memory、hierarchical_planner、jepa_trainer、freq_pinn_physics_engine、mujoco_physics、newtonian_physics、pde_physics、feature_aligner、multi_model_aligner、l4_wm_integration_ensemble、cognitive_ensemble

### A.2 落盘前后对账（2858 不变）

| 层 | 落盘前 | 落盘后 | 说明 |
|---|---|---|---|
| registered | 1427 | 1429 | +causal_reasoning(原wired) +experience_replay_buffer(原special) |
| wired | 213 | 212 | -causal_reasoning（裁决移入 registered） |
| special_superseded | 1118 | 1101 | -experience_replay_buffer -16 archived |
| special_archived | 0 | 16 | 新增归档段 |
| assembled/consumed/alive | 38/32/30 | 38/32/30 | 不变 |
| **合计** | **2858** | **2858** | **不变** |

registered contract 分布：contract_ok 752（+9）、service_or_io 586（+2）、unknown 91（-9，9 条从 unknown 升 contract_ok）。

### A.3 实现
- 裁决表固化进 `scripts/refresh_activity_layers.py`（ADJUDICATED_CONSUMER_CANDIDATE / ADJUDICATED_SERVICE_IO / ADJUDICATED_ARCHIVED），作为 relayer 证据归层后的强制改层步骤，可复现。
- special 对账兼容：`special_total = special_superseded_count + special_archived_count`。

---

## 附录 B：三线并行（契约装配续推 / count_hook 运行时落地 / refresh 快照校验）

> 2026-10-11 | 主控三线指令：线 1 续推 A 类契约装配（主）、线 2 count_hook 运行时计数（最小侵入）、线 3 refresh 全量重归层快照校验。

### B.1 线 1：视觉/感知域 A 类深挖（67 条 → 0 新增，诚实不充数）
- batch1-3 判定表 region=vision 且 A 类 67 条（4 条已在上批装配），深挖剩余 63 条三关实证（import→实例化→forward 有限非 NaN）**0 条通过**。
- 精确分类：numpy/OpenCV BaseModule→ToolBase 服务 6（ttt_block/ttt_visual_perception_encoder/vision_feature_encoder/visual_spike_encoder_cognitive/block_video_codec/yolo_vision_renderer，深度探针实证非 torch.nn.Module，喂 ndarray 也失败）/ 抽象基类 3（i_optical_accelerator/__optical_phase_base/shared_vision_backbone）/ 缺构造参数 5 / 无 forward 管线服务 49。
- **判断：视觉域 torch 节点已耗尽**，invoke 100 不变，累计真装配 11 条；后续增量应转向 language/motor/consciousness/reinforcement 域。
- 证据：tmp/line3_verify_out.txt（ASM_FAILS 0 / SHARD_FAILS 0 / INVOKE 100）+ tmp/audit_out/line3_report.md。

### B.2 线 2：count_hook 运行时计数（最小侵入落地，对账闭环 2/30）
- **挂载点论证**：alive.detail[] 30 条 count_hook 中仅 2 条（basal_ganglia/motor_cortex）在训练循环 trainable_components；28 条是认知/神经组件，真实运行时调用在装配器 invoke 链（dynamic.py 在途不可碰）。候选①训练循环挂载点（2/30，本轮落地，scheduler_hooks 同模式）；候选②装配器 invoke 执行处（30/30 但碰在途文件，待 dynamic.py 冻结）；候选③ UnifiedComputeGraph 否决（是编排/探针器不执行 invoke）。
- **落地**：`configs/services/training/unified/unified_training.yaml` 新增 `count_hooks.enabled: false`（默认关零回归）；`src/common/L5_1_system/training_step_mixin.py` 组件循环成功路径后加 `_apply_count_hook` 调用点（双门控：count_hooks.enabled AND 组件 count_hook.enabled，按 sample_interval 递增）+ `get_count_hook_counters()` 对账接口。
- **验证**（tmp/shard_A/out15.txt）：默认关 `_count_hook_counters=None`（零回归）；开启后 basal_ganglia 5 步 = 5 次、motor_cortex（组件级关）= None ✓。py_compile + YAML 校验通过。
- **对账闭环成立**：配置声明（activity_layers.yaml）→ 运行时计数（_count_hook_counters）→ 对账（get_count_hook_counters）；当前覆盖 2/30，全量待装配器 invoke 链接入。真正计数开始需把组件 count_hook.enabled 置 true（激活动作，非本线）。
- 记录：artifacts/shard_A/docking_execution_line2_count_hook.md。

### B.3 线 3：refresh 全量重归层快照校验（零漂移）
- 实跑 refresh 两遍：**字节级完全一致**（确定性），计数 registered 1429 / wired 212 / assembled 38 / consumed 32 / alive 30 / special 1117 = **2858 ✓**。
- 差异分类：裁决固化一致 **27/27**；新装配增长 **0**（线 1 无新挂）；**真漂移 0**（层位 + detail 字段级 contract/via/requires/proven/consumer_candidate/group 全零差异）。
- 已知精度边界：wired 行号正则定位 204/212（8 条行号漏定位，成员判定仍正确，非计数损坏）。
- 报告：data/audit/refresh_snapshot_diff.md + .csv。

### B.4 三线改动文件清单
- 线 2：`src/common/L5_1_system/training_step_mixin.py`（+56 行）、`configs/services/training/unified/unified_training.yaml`（+7 行 count_hooks 段）
- 线 3：`data/audit/refresh_snapshot_diff.md` / `.csv`（新增）
- 线 1：无文件改动（0 新增不充数）

未 git add/commit（主控收口）；未碰并发流在途文件；零删文件；未启动长训（线 2 为函数级单测验证）。
