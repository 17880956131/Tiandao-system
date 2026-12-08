# 逻辑清册 L3 层 (自动提取, 逻辑锚定物理位置)

> 由 scripts/extract_logic_inventory.py 生成 — 名字会变, 逻辑锚定在此

本层含真实逻辑连接文件: 26 个


## `snapshot_manager`  [manager, ⚠孤立, 686行]
- 物理位置: `common/L3_0_base/models_cognitive/weight/snapshot_manager.py`
- 完整模块路径: `common.L3_0_base.models_cognitive.weight.snapshot_manager`
  - **class SnapshotTier(Enum)** — 
  - **class SnapDiffMode(Enum)** — 
  - **class WeightSnapshot** — 
    - `def __post_init__(self)` 
    - `def to_meta_dict(self)` 
    - `def from_meta_dict(cls, data, weights)` 
  - **class WeightSnapshotManager(BaseModule)** — 权重快照管理器
    - `def __init__(self, data_dir, retention_days, max_full_snapshots, max_standard_snapshots, delta_threshold, light_interval_steps, standard_interval_steps, auto_cleanup)` 
    - `def _init_db(self)` 
    - `def _data_file_path(self, snapshot_id)` 
    - `def take_snapshot(self, weights, meta_params, tier, label, reason)` 
    - `def _compute_weight_delta(self, current, previous)` 
    - `def _encode_sparse_delta(self, delta, current, previous)` 
    - `def load_snapshot(self, snapshot_id)` 
    - `def load_snapshot_mmap(self, snapshot_id)` — 使用内存映射加载大切片，避免全部读入内存
    - `def compute_arch_hash(self, weights)` — 计算架构签名哈希。对形状和键名排序后取SHA256，确保同构切片可互验
    - `def compute_arch_signature(self, weights)` — 计算完整架构签名：层数、维度、注意力头数、FFN维度、词表大小
    - `def verify_arch_compat(self, snapshot_id, weights)` — 验证快照的架构哈希是否与当前权重匹配
    - `def _decode_sparse_delta(self, loaded, base_weights)` 
    - ... 另 9 个方法

## `iit_integration`  [integration, ⚠孤立, 656行]
- 物理位置: `common/L3_0_base/models_cognitive/iit_integration.py`
- 完整模块路径: `common.L3_0_base.models_cognitive.iit_integration`
  - **class PartitionSearchMethod(Enum)** — 
  - **class IITPartition** — 
  - **class IITState** — 
    - `def __post_init__(self)` 
  - **class PhiComputer** — 
    - `def __init__(self, max_nodes)` 
    - `def compute_phi_geometric(self, state_matrix)` 
    - `def compute_phi_stochastic(self, state_matrix, pi)` 
    - `def compute_phi_gaussian(self, state_matrix)` 
    - `def compute_phi_geometric_mixture(self, state_matrix, pi)` 
    - `def compute_phi_all(self, state_matrix, pi)` 
    - `def _effective_info(self, connectivity_matrix)` 
    - `def compute_standard_phi(self, whole_matrix, part_matrices)` 
  - **class MIPSearcher** — 
    - `def __init__(self, pc, max_nodes, method)` 
    - `def search(self, state_matrix)` 
    - `def _heuristic_search(self, state)` 
    - `def _spectral_partition(self, state)` 
    - `def _random_search(self, state, trials)` 
    - `def _exhaustive_search(self, state)` 
    - `def get_stats(self)` 
  - **class GNNPhiEstimator** — 
    - `def __init__(self, input_dim, hidden_dim)` 
    - `def _relu(self, x)` 
    - `def _message_passing(self, node_features, adj)` 
    - `def predict(self, state_matrix)` 
    - `def train(self, X_list, y, epochs, lr)` 
    - `def save(self)` 
    - `def load(self)` 
    - `def get_stats(self)` 
  - **class CognitiveMatrixIIT(BaseModule)** — 
    - `def __init__(self, n_nodes, partition_method)` 
    - `def update_from_agent_state(self, mental_state, concepts, memories)` 
    - `def compute_phi(self, explicit_state, pi)` 
    - `def reinforce(self, target_phi, learning_rate)` 
    - `def set_mode(self, mode)` 
    - `def get_consciousness_level(self)` 
    - `def to_dict(self)` 
    - `def get_phi_trajectory(self)` 
    - `def get_stats(self)` 
    - `def train_gnn(self, epochs)` 
  - `def _init_iit_paths()` 
  - `def _get_iit_data_dir()` 
  - `def _get_gnn_cache_path()` 
  - `def __getattr__(name)` 
  - `def _safe_log(x)` 
  - `def _build_tpm(state_matrix, noise)` 
  - `def _causal_strength(tpm)` 
  - `def phi_max_fitness(cognitive_matrix, state, n_trials)` 
  - `def demo_iit()` 

## `slice_manager`  [manager, ⚠孤立, 431行]
- 物理位置: `common/L3_0_base/models_cognitive/kg/slice_manager.py`
- 完整模块路径: `common.L3_0_base.models_cognitive.kg.slice_manager`
  - **class KGSliceStatus(Enum)** — 
  - **class QueryMode(Enum)** — 
  - **class KGSlice** — 
    - `def __post_init__(self)` 
    - `def to_dict(self)` 
  - **class KGSliceManager(BaseModule)** — 知识图谱切片管理器 — 不可变快照 + 哈希链 + WORM 存储
    - `def __init__(self, data_dir, max_slices, auto_snapshot_interval, auto_snapshot_enabled, worm_mode)` 
    - `def _init_db(self)` 
    - `def wire_kg(self, kg)` 
    - `def snapshot(self, label, reason, kg, source_layers)` 
    - `def _save_meta(self, slc)` 
    - `def link_weight_snapshot(self, kg_slice_id, weight_snapshot_id)` 
    - `def get_slice_by_weight_snapshot(self, weight_snapshot_id)` 
    - `def load_slice(self, slice_id)` 
    - `def load_nodes_edges(self, slice_id)` 
    - `def verify_integrity(self, slice_id)` 
    - `def get_snapshot_callback(self)` 
    - `def get_slice_at_time(self, target)` 
    - ... 另 11 个方法
  - `def prev_slice_end(mgr, prev_id)` 
  - `def _safe_dict(d)` 

## `parameter_manager`  [manager, ⚠孤立, 386行]
- 物理位置: `common/L3_0_base/models_base/parameter_manager.py`
- 完整模块路径: `common.L3_0_base.models_base.parameter_manager`
- 说明: 高级参数管理系统
  - **class AdvancedParameterManager(BaseModule)** — 高级参数管理系统
    - `def __init__(self, param_dir)` — 初始化参数管理器
    - `def extract_parameters(self, model_or_file, output_prefix)` — 从模型或参数文件中提取参数
    - `def _load_from_file(self, file_path)` — 从文件中加载参数
    - `def _extract_from_model(self, model)` — 从模型中提取参数
    - `def _split_parameters_by_component(self, parameters)` — 按组件分割参数
    - `def _save_parameters(self, parameters, output_path)` — 保存参数到文件
    - `def _create_version(self, parameters)` — 创建参数版本
    - `def load_parameters(self, param_files)` — 加载参数
    - `def load_version(self, version_id)` — 加载特定版本的参数
    - `def get(self, key, default)` — 获取参数值
    - `def get_all(self)` — 获取所有参数
    - `def update(self, updates)` — 更新参数
    - ... 另 8 个方法

## `integration_engine`  [integration, ⚠孤立, 326行]
- 物理位置: `common/L3_0_base/models_cognitive/research/integration_engine.py`
- 完整模块路径: `common.L3_0_base.models_cognitive.research.integration_engine`
- 说明: 前沿研究整合引擎
  - **class ResearchCategory(Enum)** — 研究分类
  - **class ResearchFinding** — 研究发现
  - **class SystemModule** — 系统模块
  - **class ResearchIntegrationEngine(BaseModule)** — 研究整合引擎
    - `def __init__(self, config)` 
    - `def _init_default_modules(self)` — 初始化默认系统模块
    - `def analyze_research(self, research_description, source)` — 分析研究并提取发现
    - `def _classify_research(self, description)` — 分类研究
    - `def _extract_insights(self, description, category)` — 提取关键洞察
    - `def _generate_title(self, description, category)` — 生成标题
    - `def _generate_integration_suggestions(self, insights, category)` — 生成整合建议
    - `def _calculate_relevance(self, insights, category)` — 计算相关性分数
    - `def get_integration_plan(self, finding_id)` — 获取整合计划
    - `def _find_relevant_modules(self, finding)` — 找到相关模块
    - `def _generate_integration_steps(self, finding, modules)` — 生成整合步骤
    - `def _estimate_effort(self, steps)` — 估算工作量
    - ... 另 2 个方法

## `manager`  [manager, ⚠孤立, 325行]
- 物理位置: `common/L3_0_base/models_cognitive/slice/manager.py`
- 完整模块路径: `common.L3_0_base.models_cognitive.slice.manager`
  - **class AutoSlicePolicy(Enum)** — 
  - **class SliceManagerState** — 
  - **class SliceManager(BaseModule)** — 切片自动化管理与检索
    - `def __init__(self, storage, data_dir, periodic_interval, auto_slice_enabled, compression_enabled, max_slices_before_compression, compression_max_age)` 
    - `def set_kg_snapshot_callback(self, callback)` 
    - `def set_weight_snapshot_callback(self, callback)` 
    - `def set_chronology_callback(self, callback)` 
    - `def set_web_learning_callback(self, callback)` 
    - `def tick(self, meta_state, features, concept_name, force_slice)` 
    - `def _maybe_compress(self)` 
    - `def _check_active_learning(self, meta_state, concept_name)` 
    - `def create_snapshot(self, meta_state, features, concept_name, label)` 
    - `def query_slices(self, time_start, time_end, concept, phase, min_maturity, min_energy, limit)` 
    - `def get_concept_trajectory(self, concept_name)` 
    - `def get_state_summary(self)` 

## `integration`  [integration, ⚠孤立, 259行]
- 物理位置: `common/L3_0_base/models_cognitive/verification/integration.py`
- 完整模块路径: `common.L3_0_base.models_cognitive.verification.integration`
- 说明: 三线并行验证机制 - 与现有认知系统的整合模块
  - **class VerificationCognitiveState** — 递归认知流程兼容的 VerificationCognitiveState 占位类
    - `def __init__(self, **kwargs)` 
  - **class VerificationResult** — 验证结果 - 兼容接口
  - **class ConsistencyCheck** — 一致性检查结果
  - **class VerificationIntegrationMode(str, Enum)** — 验证整合模式
  - **class IntegratedVerificationResult** — 整合的验证结果
  - **class VerificationIntegrator** — 三线验证机制与现有认知系统的整合器
    - `def __init__(self, mode)` 
    - `def integrate_with_cognition(self, cognitive_state, knowledge_graph_data, perception_data, prediction_data, scenario)` — 将三线验证与认知过程整合
    - `def _create_verification_result(self, line_type, data, confidence, metadata)` — 创建验证结果(内部辅助)
    - `def _data_to_vector(self, data)` — 将数据字典转换为向量表示
    - `def _generate_recommendations(self, consistency_check, cognitive_state)` — 根据验证结果生成建议
    - `def _learn_from_inconsistency(self, feature_vector, hint)` — 从不一致性中学习 - 调用ThreeWayVerifier的对齐训练
    - `def align_verification(self, concept_name, feature_vector)` — 手动触发三线对齐训练
    - `def get_integration_stats(self)` — 获取整合统计信息
    - `def adjust_cognition_flow(self, verification_result, cognitive_core, cognitive_state)` — 根据验证结果调整认知流程
  - `def create_verification_result(line_type, data, confidence, metadata)` — 创建验证结果(辅助函数)
  - `def _data_to_vector(data)` — 将数据字典转换为向量表示
  - `def create_integrated_cognition_system()` — 创建整合了三线验证机制的认知系统

## `tool_registry`  [registry, 🔗被引用x3, 225行]
- 物理位置: `common/L3_0_base/base/tool/tool_registry.py`
- 完整模块路径: `common.L3_0_base.base.tool.tool_registry`
- 说明: 工具注册中心基类 - 所有工具注册中心的基类
  - **class ToolCategory(Enum)** — 工具类别
  - **class ToolStatus(Enum)** — 工具状态
  - **class ToolParameter** — 工具参数定义
    - `def validate(self, value)` 
  - **class ToolMetadata** — 工具元数据
  - **class ToolStats** — 工具统计
  - **class BaseTool** — 工具基类
    - `def __init__(self, metadata)` 
    - `def execute(self, **kwargs)` — 执行工具
    - `def _execute_impl(self, **kwargs)` — 实际执行逻辑 - 子类必须重写
    - `def _validate_params(self, params)` — 验证参数
    - `def get_status(self)` 
    - `def get_stats(self)` 
  - **class FunctionTool(BaseTool)** — 函数工具 - 将普通函数包装为工具
    - `def __init__(self, name, description, func, category, parameters, tags)` 
    - `def _execute_impl(self, **kwargs)` 
  - **class BaseToolRegistry(BaseModule)** — 工具注册中心基类
    - `def __init__(self, name, config)` 
    - `def _initialize(self)` — 初始化 - 注册内建工具
    - `def _register_builtin_tools(self)` — 注册内建工具 - 子类可重写
    - `def register(self, tool)` — 注册工具
    - `def unregister(self, tool_name)` — 注销工具
    - `def get_tool(self, tool_name)` — 获取工具实例
    - `def has_tool(self, tool_name)` — 检查工具是否存在
    - `def execute(self, tool_name, **kwargs)` — 执行工具
    - `def list_tools(self, category, include_experimental)` — 列出工具
    - `def search_tools(self, query)` — 搜索工具
    - `def get_by_tag(self, tag)` — 按标签获取工具
    - `def get_all_stats(self)` — 获取所有工具的统计信息
    - ... 另 4 个方法

## `dimension_manager`  [manager, ⚠孤立, 222行]
- 物理位置: `common/L3_0_base/models_base/dimension_manager.py`
- 完整模块路径: `common.L3_0_base.models_base.dimension_manager`
- 说明: dimension_manager.py
  - **class HardwareProfile(Enum)** — 
  - **class DimensionTaskType(Enum)** — 
  - **class DimensionConfig** — 维度配置数据类
  - **class DimensionManager(BaseModule)** — 动态维度自适应配置管理器
    - `def __init__(self)` 
    - `def initialize(self, config_path)` — 初始化维度管理器
    - `def _load_config(self, config_path)` — 加载维度配置文件
    - `def _detect_hardware(self)` — 自动检测硬件配置
    - `def set_hardware_profile(self, profile)` — 设置硬件配置
    - `def set_task_type(self, task)` — 设置任务类型
    - `def get_config(self, section, sub_section)` — 获取指定部分的配置
    - `def get_transformer_config(self, variant)` — 获取Transformer配置
    - `def get_neural_config(self, model_type)` — 获取神经网络配置
    - `def get_spiking_config(self, model_type)` — 获取脉冲神经网络配置
    - `def get_cognitive_config(self, model_type)` — 获取认知模型配置
    - `def get_multimodal_config(self)` — 获取多模态配置
    - ... 另 10 个方法
  - `def get_dimension_manager()` — 获取维度管理器实例

## `manager`  [manager, 🔗被引用x2, 218行]
- 物理位置: `common/L3_0_base/base/entity/manager.py`
- 完整模块路径: `common.L3_0_base.base.entity.manager`
- 说明: 实体管理器基类 — 管理一组有状态实体的通用骨架
  - **class BaseEntityManager(Generic)** — 实体管理器基类
    - `def __init__(self, name, max_history, entity_id_prefix)` 
    - `def _create_entity(self, entity_id, **kwargs)` — 创建实体实例 — 子类必须实现
    - `def _generate_id(self, hint)` — 生成实体ID
    - `def deploy(self, **kwargs)` — 部署一个新实体
    - `def destroy(self, entity_id, record_history, success)` — 销毁一个实体
    - `def record_completion(self, entity, success)` — 记录实体完成历史（public 版本，供子类/调用方使用）
    - `def _record_completion(self, entity, success)` — 记录实体完成历史
    - `def get(self, entity_id)` — 获取实体
    - `def list_all(self)` — 列出所有实体
    - `def list_by_status(self, status)` — 按状态列出实体
    - `def count(self)` — 实体总数
    - `def count_by_status(self, status)` — 按状态计数
    - ... 另 8 个方法

## `config_manager`  [manager, ⚠孤立, 206行]
- 物理位置: `common/L3_0_base/models_base/model/config_manager.py`
- 完整模块路径: `common.L3_0_base.models_base.model.config_manager`
- 说明: 模型配置管理器 - 统一管理模型架构、参数和权重
  - **class ModelConfig** — 模型配置数据类
    - `def __post_init__(self)` 
    - `def to_dict(self)` — 转换为字典
    - `def from_dict(cls, data)` — 从字典创建
  - **class ModelConfigManager(BaseModule)** — 模型配置管理器
    - `def __init__(self)` 
    - `def initialize(cls, architecture_file, weights_dir)` — 初始化配置管理器
    - `def _load_architecture_config(cls)` — 加载架构配置文件
    - `def get_model_config(cls, model_id)` — 获取模型配置
    - `def get_all_configs(cls)` — 获取所有配置
    - `def get_default_parameters(cls, model_id)` — 获取模型的默认参数
    - `def get_architecture(cls, model_id)` — 获取模型架构
    - `def get_weight_spec(cls, model_id)` — 获取权重规格
    - `def register_custom_config(cls, config)` — 注册自定义模型配置
    - `def update_config(cls, model_id, updates)` — 更新模型配置
    - `def save_architecture_config(cls, filepath)` — 保存架构配置到文件
    - `def create_model_config(cls, model_id, module_path, class_name, description, architecture, parameters, weights, dependencies)` — 创建新的模型配置
  - `def get_config_manager()` — 获取配置管理器实例
  - `def get_model_default_config(model_id)` — 获取模型默认配置的便捷函数
  - `def get_model_architecture(model_id)` — 获取模型架构的便捷函数

## `multimodal_integration`  [integration, ⚠孤立, 198行]
- 物理位置: `common/L3_0_base/models_multimodal/multimodal_integration.py`
- 完整模块路径: `common.L3_0_base.models_multimodal.multimodal_integration`
- 说明: 多模态集成模型 - Multimodal Integration
  - **class MultimodalIntegration(IModel, BaseModule)** — 多模态集成模型 - 整合来自不同感知器的数据
    - `def __init__(self, config)` — 初始化多模态集成模型
    - `def initialize(self, config)` — 初始化多模态集成模型
    - `def process(self, input_data)` — 处理输入数据并执行多模态融合
    - `def _prepare_modalities(self, input_data)` — 准备模态数据
    - `def _parse_single_modality(self, item)` — 解析单个模态数据
    - `def _parse_dict_modality(self, modality_type_str, data)` — 解析字典格式的模态数据
    - `def get_status(self)` — 获取模型状态
    - `def shutdown(self)` — 关闭模型
    - `def register_perceptor(self, modality_type, name, callback)` — 注册感知器
    - `def update_modality_data(self, modality_type, data, confidence, metadata)` — 更新模态数据
    - `def fuse_all(self)` — 融合所有已注册模态的数据
  - `def register_model(model_type, model_class)` — 注册模型

## `camera_integration`  [integration, ⚠孤立, 183行]
- 物理位置: `common/L3_0_base/models_cognitive/camera_integration.py`
- 完整模块路径: `common.L3_0_base.models_cognitive.camera_integration`
- 说明: 摄像头集成模块
  - **class CameraFrame** — 摄像头帧数据类
  - **class CameraIntegration(BaseModule)** — 摄像头集成类
    - `def __init__(self, camera_id, config)` 
    - `def register_callback(self, callback)` — 注册回调函数
    - `def connect(self)` — 连接摄像头
    - `def capture_frame(self)` — 捕获一帧图像
    - `def extract_hieroglyphs(self, frame)` — 从图像中提取象形文字
    - `def release(self)` — 释放摄像头
    - `def get_camera_info(self)` — 获取摄像头信息
    - `def get_status(self)` — 获取摄像头状态
  - `def create_camera_integration(camera_id)` 

## `observation_bridge`  [bridge, ⚠孤立, 161行]
- 物理位置: `common/L3_0_base/models_cognitive/self/observation_bridge.py`
- 完整模块路径: `common.L3_0_base.models_cognitive.self.observation_bridge`
- 说明: 自我观察桥 — 闭环：自形象 → 认知矩阵反向注入
  - **class SelfObservationBridge** — 自我观察桥 — 将生成的 avatar 形象注入认知矩阵
    - `def __init__(self, size)` 
    - `def inject(self, avatar_rgba, system)` — 将自生成形象注入认知矩阵
    - `def _avatar_to_feature(self, rgba)` — RGBA 形象 → 256D 归一化特征向量
    - `def _get_learn_orchestrator(self, system)` 
    - `def get_statistics(self)` 

## `integrator`  [integration, 🔗被引用x1, 139行]
- 物理位置: `common/L3_0_base/base/tool/integrator.py`
- 完整模块路径: `common.L3_0_base.base.tool.integrator`
- 说明: BaseToolIntegrator - 通用工具集成基类
  - **class BaseToolIntegrator** — 通用工具集成器基类
    - `def _do_register(self)` — 子类必须实现：执行实际注册逻辑
    - `def _do_test(self)` — 子类可重写：测试逻辑
    - `def register(self)` — 执行注册（带重试和错误处理）
    - `def test(self)` — 执行测试（带错误处理）
    - `def run(cls, test_first)` — 标准入口：先测试后注册
    - `def main(cls)` — 脚本入口（if __name__ == "__main__" 的标准实现）
  - `def register_all(*integrator_classes)` — 批量注册多个工具集成器

## `config_loader`  [loader, ⚠孤立, 109行]
- 物理位置: `common/L3_0_base/base/config_loader.py`
- 完整模块路径: `common.L3_0_base.base.config_loader`
- 说明: BaseConfigLoader - 通用配置加载基类
  - **class BaseConfigLoader** — 通用 YAML 配置加载器
    - `def __init__(self, config_path, defaults, auto_reload)` 
    - `def load(self)` — 加载配置文件（带缓存和错误处理）
    - `def reload(self)` — 强制重新加载配置
    - `def _check_auto_reload(self)` — 自动检查文件变更
    - `def get(self, key, default, section)` — 获取配置项
    - `def get_section(self, section)` — 获取整个配置节
    - `def get_data(self)` — 获取完整配置数据
    - `def __getitem__(self, key)` 
    - `def __contains__(self, key)` 
    - `def __len__(self)` 
    - `def keys(self)` 
    - `def from_directory(cls, config_dir, defaults)` — 从目录加载多个 YAML 文件并合并

## `registry`  [registry, ⚠孤立, 100行]
- 物理位置: `common/L3_0_base/base/service/registry.py`
- 完整模块路径: `common.L3_0_base.base.service.registry`
- 说明: Base Service Registry - 通用服务注册基类
  - **class BaseServiceRegistry** — 通用服务注册基类
    - `def __init__(self, service_locator_module)` 
    - `def _get_providers(self)` — 子类重写：返回 {服务名: 提供者函数} 字典
    - `def _lazy_import(module_path, export_names, alias_map)` — 容错懒加载：从模块导入指定符号
    - `def _lazy_import_class(module_path, class_name)` — 容错懒加载：从模块导入单个类
    - `def _initialize_providers(self)` — 初始化提供者字典（子类可重写，默认调用 _get_providers）
    - `def register_all(self, providers, system_provider)` — 注册所有服务到 service_locator
    - `def get_registered_count(self)` — 获取已注册的提供者数量

## `orchestrator`  [orchestrator, ⚠孤立, 99行]
- 物理位置: `common/L3_0_base/closed/loop/orchestrator.py`
- 完整模块路径: `common.L3_0_base.closed.loop.orchestrator`
  - **class ClosedLoopOrchestrator(BaseModule)** — 训练→推理→反馈闭环编排器
    - `def __init__(self, max_epochs, weight_sync_every, feedback_window, convergence_threshold)` 
    - `def bind_train(self, model, train_fn)` 
    - `def bind_infer(self, model, infer_fn)` 
    - `def run(self, data_loader, val_loader)` 
    - `def _run_training(self, data_loader)` 
    - `def _run_inference(self, val_loader, epoch)` 
    - `def _compute_convergence_rate(self)` 
    - `def stop(self)` 
    - `def get_history(self)` 
    - `def get_status(self)` 

## `adapter`  [adapter, ⚠孤立, 99行]
- 物理位置: `common/L3_0_base/models_neural/universal/subspace/adapter.py`
- 完整模块路径: `common.L3_0_base.models_neural.universal.subspace.adapter`
- 说明: 通用子空间模型适配器
  - **class UniversalSubspaceAdapter(IModel)** — 通用子空间模型适配器
    - `def __init__(self)` 
    - `def initialize(self, config)` — 初始化通用子空间模型
    - `def process(self, input_data)` — 处理输入数据
    - `def get_status(self)` — 获取模型状态
    - `def shutdown(self)` — 关闭模型
    - `def project_to_subspace(self, features, modality)` — 投影到子空间
    - `def fuse_multimodal(self, features)` — 融合多模态特征
    - `def transfer_knowledge(self, source_features, target_features)` — 跨模型知识迁移
    - `def update_memory(self, features, importance)` — 更新记忆库

## `pipeline`  [pipeline, ⚠孤立, 60行]
- 物理位置: `common/L3_0_base/omni/pipeline.py`
- 完整模块路径: `common.L3_0_base.omni.pipeline`
- 说明: 全模态集成管道 — OmniModalPipeline
  - **class OmniPipelineResult** — 全模态管道输出
  - **class OmniModalPipeline(BaseModule)** — 全模态集成管道
    - `def __init__(self, config, encoder, fusion)` 
    - `def process(self, packets)` — 端到端处理传感器数据包
    - `def process_single(self, packet)` 
    - `def avg_latency(self)` 
    - `def stats(self)` 

## `registry`  [registry, ⚠孤立, 50行]
- 物理位置: `common/L3_0_base/base/feature/registry.py`
- 完整模块路径: `common.L3_0_base.base.feature.registry`
- 说明: BaseComponentRegistry - 组件注册表基类
  - **class BaseComponentRegistry** — 
    - `def __init__(self)` 
    - `def register(self, name, component_class)` 
    - `def register_lazy(self, name, provider)` 
    - `def register_lazy_import(self, name, module_path, class_name)` 
    - `def get(self, name)` 
    - `def create(self, name, config, **kwargs)` 
    - `def list(self)` 
    - `def is_registered(self, name)` 
    - `def clear(self)` 
    - `def _ensure_initialized(self)` 
    - `def _initialize_registry(self)` 
    - `def get_registered_count(self)` 

## `sensor_adapter`  [adapter, ⚠孤立, 49行]
- 物理位置: `common/L3_0_base/base/sensory/sensor_adapter.py`
- 完整模块路径: `common.L3_0_base.base.sensory.sensor_adapter`
- 说明: 传感器适配器基类 + 5 种新增模态适配器
  - **class SensorAdapter(BaseModule)** — 传感器适配器基类
    - `def __init__(self, sensor_id, sample_rate)` 
    - `def read(self)` 
    - `def calibrate(self)` 
    - `def packet(self, data, shape)` 
    - `def modality_name(self)` 
    - `def frame_count(self)` 
  - **class ThermalSensorAdapter(SensorAdapter)** — 温度/红外传感器适配器
    - `def modality_name(self)` 
    - `def read(self)` 
    - `def calibrate(self)` 
  - **class HapticSensorAdapter(SensorAdapter)** — 触觉/力反馈传感器适配器
    - `def modality_name(self)` 
    - `def read(self)` 
    - `def calibrate(self)` 
  - **class ChemoSensorAdapter(SensorAdapter)** — 化学/气体/嗅觉传感器适配器
    - `def modality_name(self)` 
    - `def read(self)` 
    - `def calibrate(self)` 
  - **class ProprioSensorAdapter(SensorAdapter)** — 本体感/IMU传感器适配器
    - `def modality_name(self)` 
    - `def read(self)` 
    - `def calibrate(self)` 
  - **class EmotionSensorAdapter(SensorAdapter)** — 情感信号传感器适配器
    - `def modality_name(self)` 
    - `def read(self)` 
    - `def calibrate(self)` 
  - **class InteroceptionSensorAdapter(SensorAdapter)** — 内脏感/生理传感器适配器
    - `def modality_name(self)` 
    - `def read(self)` 
    - `def calibrate(self)` 

## `base_orchestrator`  [orchestrator, ⚠孤立, 33行]
- 物理位置: `common/L3_0_base/base/feature/base_orchestrator.py`
- 完整模块路径: `common.L3_0_base.base.feature.base_orchestrator`
- 说明: BaseSkillOrchestrator - 技能编排器基类
  - **class OrchestrationMode(Enum)** — 三种统筹模式
  - **class CollaborationType(Enum)** — 协作流程类型
  - **class BaseSkillOrchestrator(BaseModule)** — 技能编排器基类
    - `def __init__(self, name, config)` 
    - `def set_feature_assembler(self, assembler)` — 注入 FeatureAssembler 实例
    - `def set_distiller(self, distiller)` — 注入 KnowledgeDistiller 实例
    - `def list_orchestrations(self)` — 列出所有已注册的编排名
    - `def get_orchestration_info(self, name)` — 获取编排配置信息
    - `def build_orchestration(self, name)` — 构建一次编排实例
    - `def orchestrate(self, name, input_data)` — 执行编排
    - `def get_stats(self)` — 获取编排统计
    - `def clear_cache(self)` — 清空缓存
    - `def _load_config(self)` 
    - `def _build_orchestration(self, name)` 

## `adapter`  [adapter, ⚠孤立, 30行]
- 物理位置: `common/L3_0_base/inference/loop/adapter.py`
- 完整模块路径: `common.L3_0_base.inference.loop.adapter`
  - **class InferenceLoopAdapter(BaseModule)** — 
    - `def __init__(self)` 
    - `def bind(self, model, infer_fn)` 
    - `def infer(self, input_data)` 
    - `def import_weights(self, weights)` 
    - `def get_throughput(self)` 
    - `def get_rejection_rate(self)` 

## `adapter`  [adapter, ⚠孤立, 23行]
- 物理位置: `common/L3_0_base/train/loop/adapter.py`
- 完整模块路径: `common.L3_0_base.train.loop.adapter`
  - **class TrainLoopAdapter(BaseModule)** — 
    - `def __init__(self)` 
    - `def bind(self, model, train_fn)` 
    - `def train_step(self, batch)` 
    - `def export_weights(self)` 
    - `def get_step_count(self)` 
    - `def get_last_loss(self)` 

## `system_registry`  [registry, 🔗被引用x6, 20行]
- 物理位置: `common/L3_0_base/base/module/system_registry.py`
- 完整模块路径: `common.L3_0_base.base.module.system_registry`
- 说明: 系统单例注册表 — 打破循环依赖的共享底层模块
  - `def get_system()` — 获取 TiandaoSystem 单例
  - `def set_system(system)` — 注册 TiandaoSystem 单例（启动时调用）
  - `def get_stream_server()` — 获取 StreamServer 单例
  - `def set_stream_server(server)` — 注册 StreamServer 单例（启动时调用）
  - `def get_orchestrator()` — 获取 SystemOrchestrator 单例
  - `def set_orchestrator(orch)` — 注册 SystemOrchestrator 单例（启动时调用）
  - `def get_integration_orchestrator()` — 获取 IntegrationOrchestrator 单例
  - `def set_integration_orchestrator(orch)` — 注册 IntegrationOrchestrator 单例（启动时调用）