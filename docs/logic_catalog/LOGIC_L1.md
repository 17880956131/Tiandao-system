# 逻辑清册 L1 层 (自动提取, 逻辑锚定物理位置)

> 由 scripts/extract_logic_inventory.py 生成 — 名字会变, 逻辑锚定在此

本层含真实逻辑连接文件: 10 个


## `config_loader`  [loader, ⚠孤立, 273行]
- 物理位置: `common/L1_0_definitions/config/module_registry/config_loader.py`
- 完整模块路径: `common.L1_0_definitions.config.module_registry.config_loader`
- 说明: 配置叠加加载器 — ConfigStack
  - `def _try_project_root()` 
  - `def _find_config_root()` 
  - `def _yaml_load(path)` 
  - `def _file_revision(paths)` — 基于文件列表的 mtime 生成版本标识
  - `def _load_directory(dir_path)` — 加载目录下所有 .yaml 文件, 按 _priority + 文件名排序
  - `def _shallow_merge(base, overlay)` — 浅合并: overlay 中的键覆盖 base
  - `def _deep_merge_dicts(base, overlay, path)` — 深度合并两个字典, overlay 覆盖 base
  - `def _merge_modules(base, overlay, path)` — 模块合并: 检查重复并报错
  - `def _scan_all_files(root, master_name, extra_dirs)` — 扫描主文件 + 子目录, 返回按优先级排序的配置片段列表
  - `def _merge_layers(layers)` — 按优先级合并多个配置层

## `manager`  [manager, 🔗被引用x3, 266行]
- 物理位置: `common/L1_0_definitions/permissions/permission/user/manager.py`
- 完整模块路径: `common.L1_0_definitions.permissions.permission.user.manager`
  - **class UserManager** — 
    - `def __init__(self, db_path)` 
    - `def _init_db(self)` 
    - `def _get_conn(self)` 
    - `def register_user(self, username, id_card, phone, email, company_id, position_id, employee_id, physical_key_serial)` 
    - `def authenticate(self, user_id, physical_key, password)` 
    - `def _load_user_from_row(self, row)` 
    - `def update_user_permission(self, user_id, operator_id, new_level, custom_permissions, reason)` 
    - `def get_user_info(self, user_id)` 
    - `def list_users_by_company(self, company_id)` 

## `integrator`  [integration, ⚠孤立, 264行]
- 物理位置: `common/L1_0_definitions/config/integrator.py`
- 完整模块路径: `common.L1_0_definitions.config.integrator`
- 说明: 配置集成器 — 将三套配置文件真正联动起来
  - **class ConfigIntegrator** — 三配置文件集成器:
    - `def __init__(self, integration_path, alias_path, shell_path)` 
    - `def get_instance(cls)` 
    - `def _load_yaml(self, path)` 
    - `def _load_all(self)` — 加载三个配置文件并建立联动索引
    - `def get_real_module(self, name)` — 统一入口: 给任意一个名字 → 返回可直接 import 的真实 python_path
    - `def resolve_class(self, class_name)` — 从类名 → 实际类对象。
    - `def get_all_registered_modules(self)` — 返回所有已注册的 module_id 列表
    - `def get_all_aliases(self)` — 返回别名→真实名映射
    - `def get_all_shell_mappings(self)` — 返回 shell_path → real_path 映射
    - `def diagnose_gaps(self)` — 找出"在空壳或别名中存在、但 module_integration 未注册"的模块。
    - `def auto_register_missing_modules(self, orchestrator)` — 将有真实实现但未在 module_integration.yaml 中注册的模块，
    - `def report(self)` 

## `_bridge`  [bridge, ⚠孤立, 188行]
- 物理位置: `common/L1_0_definitions/types/research/liquid/_bridge.py`
- 完整模块路径: `common.L1_0_definitions.types.research.liquid._bridge`
- 说明: 液态桥接层 — 通过液态神经元连接多个独立神经网络
  - **class BridgeChannel** — 液态桥中的一个通道 — 连接一个上游网络
  - **class BridgeTick** — 
  - **class LiquidNeuralBridge(BaseModule)** — 液态神经桥接器
    - `def __init__(self, n_neurons, max_connections, dt)` 
    - `def register(self, name, n_neurons, tau_base, priority)` — 注册一个上游网络通道
    - `def tick(self, signals, attention_weights)` — 一次液态桥接处理
    - `def _compute_merge_quality(self, output, signals)` 
    - `def get_topology_matrix(self)` 
    - `def get_connectivity_heatmap(self)` — 获取各通道之间的连接密度
    - `def get_stats(self)` 
    - `def _compute_stability(self)` 
    - `def reset(self)` 

## `manager`  [manager, 🔗被引用x3, 104行]
- 物理位置: `common/L1_0_definitions/config/manager.py`
- 完整模块路径: `common.L1_0_definitions.config.manager`
- 说明: ConfigManager — 统一配置管理器
  - **class ConfigEntry** — 
  - **class ConfigManager** — 
    - `def __init__(self, project_root)` 
    - `def load_all(self, config_dir)` 
    - `def get(self, config_name)` 
    - `def get_value(self, config_name, key, default)` 
    - `def reload(self, config_name)` 
    - `def list_configs(self)` 
    - `def is_loaded(self)` 
    - `def to_dict(self)` 
  - `def get_config(config_name, project_root)` — 便捷函数: 获取配置内容

## `aligner`  [align, ⚠孤立, 98行]
- 物理位置: `common/L1_0_definitions/types/language/chinese/multimodal/aligner.py`
- 完整模块路径: `common.L1_0_definitions.types.language.chinese.multimodal.aligner`
- 说明: 中文多模态对齐器 — 四模态余弦相似度 + 象形联想构建
  - **class ModalityVector** — 一个模态的编码结果
  - **class MultimodalAlignmentResult** — 四模态对齐结果
    - `def to_dict(self)` 
  - **class ChineseMultimodalAligner** — 四模态对比对齐器 — 验证四个模态(音/形/意/象形)是否收敛到同一概念。
    - `def __init__(self, tracker)` 
    - `def compute_similarity(self, vec_a, vec_b)` 
    - `def align(self, audio_vec, glyph_vec, semantic_vec)` 
    - `def _build_pictographic_vector(self, glyph_vec, semantic_vec)` 

## `pipeline`  [pipeline, ⚠孤立, 77行]
- 物理位置: `common/L1_0_definitions/types/vision/visual/pipeline.py`
- 完整模块路径: `common.L1_0_definitions.types.vision.visual.pipeline`
- 说明: 视觉认知管道 - 子模块3
  - **class SemanticFeature** — 
  - **class WaveValue** — 
  - **class SpikeSequence** — 
  - **class VisualCognitiveState** — 
  - **class SemanticExtractor(BaseModule)** — 
    - `def __init__(self, vector_dim)` 
    - `def extract(self, detections)` 
    - `def _spatial_importance(self, x, y)` 
  - **class WaveValueGenerator(BaseModule)** — 
    - `def generate(self, features)` 
  - **class SpikeGenerator(BaseModule)** — 
    - `def __init__(self, neuron_count, time_steps)` 
    - `def generate(self, waves)` 
  - **class CognitiveMatrixIntegrator(BaseModule)** — 
    - `def __init__(self, matrix_dim)` 
    - `def integrate(self, spikes)` 
  - **class VisualCognitivePipeline(BaseModule)** — 
    - `def __init__(self, vector_dim, neuron_count, time_steps)` 
    - `def process(self, detections)` 
    - `def _dominant(self, feats)` 
    - `def _focus(self, feats)` 
    - `def get_status(self)` 

## `agent_registry`  [registry, ⚠孤立, 58行]
- 物理位置: `common/L1_0_definitions/types/research/shannon/agent_registry.py`
- 完整模块路径: `common.L1_0_definitions.types.research.shannon.agent_registry`
  - **class AgentPhase(str, Enum)** — Shannon 五阶段管道
  - **class AgentDefinition(BaseModule)** — Shannon AgentDefinition — 声明式Agent元数据
  - **class AgentRegistry(BaseModule)** — Shannon AGENTS 注册表 — 声明式模块依赖 + DAG推导
    - `def __init__(self)` 
    - `def register(self, agent)` 
    - `def register_many(self, agents)` 
    - `def get_pipeline(self)` — Shannon getPipeline — DAG分层: 每层可并行
    - `def get_phase_agents(self, phase)` 
    - `def get_by_phase(self)` 
    - `def __getitem__(self, name)` 
    - `def __contains__(self, name)` 
    - `def stats(self)` 

## `pipeline_types`  [pipeline, ⚠孤立, 15行]
- 物理位置: `common/L1_0_definitions/types/render/pipeline_types.py`
- 完整模块路径: `common.L1_0_definitions.types.render.pipeline_types`
  - **class RationalTimestep** — HyperFrames Fps — 有理数时间步, 避免浮点精度损失
    - `def frame_index(self, time_seconds)` — HyperFrames quantizeTimeToFrame — 量化到帧索引
    - `def quantized_time(self, time_seconds)` — 量化到最近帧的时间
    - `def duration_frames(self, duration_seconds)` — 总帧数
    - `def frame_to_time(self, frame)` — 帧索引→时间
    - `def NTSC()` 
    - `def FILM()` 
    - `def PAL()` 
    - `def STANDARD_30()` 
    - `def fps(self)` 
    - `def __repr__(self)` 

## `integration_types`  [integration, 🔗被引用x1, 6行]
- 物理位置: `common/L1_0_definitions/types/integration_types.py`
- 完整模块路径: `common.L1_0_definitions.types.integration_types`
- 说明: 模型集成流程类型定义
  - **class IntegrationPhase(Enum)** — 集成阶段
  - **class ModelType(Enum)** — 模型类型
  - **class IntegrationTask** — 集成任务
  - **class IntegrationResult** — 集成结果
  - **class ExecutionOutcome** — 执行结果枚举类替代
  - `def create_task(task_id, task_type, inputs, **kwargs)` — 创建集成任务
  - `def create_result(task_id, success, output, model_id, **kwargs)` — 创建集成结果