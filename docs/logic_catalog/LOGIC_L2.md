# 逻辑清册 L2 层 (自动提取, 逻辑锚定物理位置)

> 由 scripts/extract_logic_inventory.py 生成 — 名字会变, 逻辑锚定在此

本层含真实逻辑连接文件: 62 个


## `manager`  [manager, ⚠孤立, 642行]
- 物理位置: `common/L2_0_tools/modeling/parameters/parameter/pass/manager.py`
- 完整模块路径: `common.L2_0_tools.modeling.parameters.parameter.pass.manager`
- 说明: 参数传递管理器 - 统一管理前端/后台/主模型之间的参数传递
  - **class ParameterValidationError(Exception)** — 参数验证失败
    - `def __init__(self, message, field, value)` 
  - **class ParameterPassManager(BaseModule)** — 参数传递管理器
    - `def get_instance(cls)` 
    - `def reset_instance(cls)` 
    - `def __init__(self)` 
    - `def initialize(self, config_path)` — 初始化参数管理器
    - `def _load_config(self, config_path)` — 加载 YAML 配置
    - `def is_ready(self)` — 管理器是否已就绪
    - `def get_frontend_endpoint(self, name)` — 获取前端 API 端点配置
    - `def validate_frontend(self, endpoint_name, params)` — 验证并规范化前端 API 输入参数
    - `def build_frontend_response(self, endpoint_name, data, error)` — 构建标准前端 API 响应
    - `def get_frontend_api_spec(self)` — 获取所有前端 API 的完整规格（供前端动态生成请求）
    - `def get_backend_endpoint(self, name)` — 获取后台路由配置
    - `def transform_to_backend(self, backend_name, frontend_params)` — 将前端参数转换为后台/模型期望的输入格式
    - ... 另 19 个方法
  - `def get_param_manager()` — 获取参数管理器单例（初始化后可用）
  - `def initialize_param_manager(config_path)` — 初始化并返回参数管理器
  - `def validate_params_frontend(endpoint_name, params)` — 便捷函数：验证前端参数
  - `def build_response(endpoint_name, data, error)` — 便捷函数：构建标准响应
  - `def get_api_spec()` — 便捷函数：获取前端 API 规格

## `pipeline`  [pipeline, ⚠孤立, 607行]
- 物理位置: `common/L2_0_tools/sanitizer/pipeline.py`
- 完整模块路径: `common.L2_0_tools.sanitizer.pipeline`
  - **class ValidationStatus(Enum)** — 
  - **class ValidationReport** — 
    - `def to_dict(self)` 
  - **class ExtractManifest** — 
    - `def to_dict(self)` 
  - **class ProcessManifest** — 
    - `def to_dict(self)` 
  - **class Adapter(ToolBase)** — 
    - `def __init__(self, target_arch)` 
    - `def adapt(self, cleaned_weights, vocab_size)` 
    - `def _adapt_cognitive_matrix(self, cleaned)` 
    - `def _adapt_language_decoder(self, cleaned, vocab_size)` 
    - `def _adapt_world_model(self, cleaned)` 
    - `def _adapt_generic(self, cleaned)` 
  - **class Validator(ToolBase)** — 
    - `def __init__(self, target_arch)` 
    - `def validate(self, adapted_weights, model_source)` 
    - `def quick_check(self, weights)` 
  - **class ProductionManager(ToolBase)** — 
    - `def __init__(self, weights_dir, params_dir)` 
    - `def backup_current(self)` 
    - `def promote(self, adapted_weights, cleaned_params, validation_report, label)` 
    - `def _save_promotion_log(self)` 
    - `def get_promotion_history(self)` 
    - `def get_stats(self)` 
  - **class SanitizeAndPromotePipeline(ToolBase)** — 
    - `def __init__(self, target_arch)` 
    - `def load_extract_manifest(self)` 
    - `def run_sanitize(self, raw_weights_dir, raw_params_file, raw_vocab_dir, model_source, model_name)` 
    - `def run_adapter(self, vocab_size)` 
    - `def run_validate(self, adapted, model_source)` 
    - `def run_promote(self, adapted, validation_report, label)` 
    - `def run_full_pipeline(self, raw_weights_dir, raw_params_file, raw_vocab_dir, model_source, model_name, vocab_size, label)` 
    - `def get_stats(self)` 
  - `def _ensure_dirs()` 
  - `def demo_pipeline()` 

## `model_bridge`  [bridge, ⚠孤立, 560行]
- 物理位置: `common/L2_0_tools/engines_toolkit/diffusion/model_bridge.py`
- 完整模块路径: `common.L2_0_tools.engines_toolkit.diffusion.model_bridge`
- 说明: 扩散模型桥接器 — 从 HuggingFace 下载开源扩散模型, 接入天道视觉管道
  - **class DiffusionModelType(Enum)** — 
  - **class DownloadSource(Enum)** — 
  - **class DiffusionModelConfig** — 扩散模型下载/加载配置
  - **class DiffusionModelBridge(ToolBase)** — 扩散模型桥接器 — 下载 + 推理
    - `def __init__(self, model_type, device, dtype)` 
    - `def check_dependencies(self)` 
    - `def install_missing_deps(self)` 
    - `def download_and_load(self, force_redownload)` 
    - `def _load_lcm_lora(self, device, torch_dtype, model_source)` 
    - `def _load_sd_turbo(self, device, torch_dtype, model_source)` 
    - `def _load_ssd_1b(self, device, torch_dtype, model_source)` 
    - `def _load_bk_sdm(self, device, torch_dtype, model_source)` 
    - `def predict_frame(self, image, prompt, guidance_scale, strength, num_inference_steps, negative_prompt, seed)` — 帧预测 — img2img 前向生成
    - `def predict_frame_with_flow(self, image, flow_field_u, flow_field_v, prompt, strength, guidance_scale)` — 光流引导帧预测 — 用光流场 warp 源帧后再扩散细化
    - `def predict_frame_oscillator_enhanced(self, image, prompt, guidance_scale, strength, num_inference_steps, negative_prompt, seed, oscillator_refinement, flow_field_u, flow_field_v)` — 振子增强的帧预测 — 扩散生成 + 振子动力学精化
    - `def generate(self, prompt, condition_image, guidance_scale, strength, num_inference_steps, negative_prompt, width, height, seed)` 
    - ... 另 5 个方法
  - `def _get_diffusion_cache()` 
  - `def __getattr__(name)` 
  - `def _download_from_modelscope(model_id, cache_dir)` 
  - `def _download_from_hf_mirror(model_id, cache_dir)` 
  - `def _download_from_huggingface(model_id, cache_dir)` 
  - `def download_model(model_id, cache_dir, sources)` 
  - `def create_diffusion_bridge(model_type)` 
  - `def list_available_models()` 
  - `def demo_diffusion_info()` 

## `pipeline`  [pipeline, ⚠孤立, 542行]
- 物理位置: `common/L2_0_tools/training/end/to/end/training/pipeline.py`
- 完整模块路径: `common.L2_0_tools.training.end.to.end.training.pipeline`
- 说明: EndToEndTrainingPipeline — 端到端统一训练管道 v2.0
  - **class PipelineStage(Enum)** — 
  - **class PipelineModule** — 
  - **class E2EResult** — 
  - **class EndToEndTrainingPipeline(BaseModule)** — 端到端统一训练管道
    - `def __init__(self, device)` 
    - `def register_front_end(self, module_id, module, trainable, lr_scale, **kwargs)` 
    - `def register_middle_ware(self, module_id, module, trainable, lr_scale, **kwargs)` 
    - `def register_back_end(self, module_id, module, trainable, lr_scale, **kwargs)` 
    - `def _register(self, module_id, module, stage, trainable, lr_scale)` 
    - `def get_all_modules(self)` 
    - `def get_module(self, module_id)` 
    - `def build_optimizer(self, lr, weight_decay, betas)` 
    - `def _ensure_proj_in_optimizer(self)` 
    - `def forward(self, sensory_input, targets)` 
    - `def _run_stage(self, stage_modules, input_data, prefix, outputs)` 
    - `def _fuse_outputs(self, stage_outputs, get_proj, extra)` 
    - ... 另 7 个方法
  - **class EndToEndTrainingPipelineConfigLoader(BaseModule)** — 端到端训练管道配置加载器
    - `def load(config_path, pipeline_name)` — 从配置文件加载端到端训练管道
    - `def load_from_config(pipeline_config, device)` — 从配置字典加载端到端训练管道
  - `def get_e2e_pipeline(device)` 
  - `def _dynamic_import_class(python_path, class_name)` — 动态导入类
  - `def _get_default_pipeline_config_path()` — 获取默认的管道配置文件路径
  - `def load_e2e_pipeline(config_path)` — 便捷函数：从 configs/layers/layer5_engines.yaml 加载 end_to_end_training 管道

## `orchestrator`  [orchestrator, ⚠孤立, 500行]
- 物理位置: `common/L2_0_tools/training/multi/module_registry/training/orchestrator.py`
- 完整模块路径: `common.L2_0_tools.training.multi.module_registry.training.orchestrator`
- 说明: MultiModuleTrainingOrchestrator — 多模块统一训练编排器 v1.0
  - **class ModuleRole(Enum)** — 模块角色
  - **class TrainableModule** — 可训练模块
    - `def __post_init__(self)` 
  - **class TrainingResult** — 训练结果
  - **class MultiModuleTrainingOrchestrator(BaseModule)** — 多模块统一训练编排器
    - `def __init__(self, device)` 
    - `def get_instance(cls)` 
    - `def reset_instance(cls)` — 重置单例（测试用）
    - `def register_module(self, module_id, module, role, trainable, lr_scale, loss_weight, version, **kwargs)` — 注册模块
    - `def unregister_module(self, module_id)` — 注销模块
    - `def get_module(self, module_id)` — 获取模块
    - `def set_module_trainable(self, module_id, trainable)` — 设置模块是否可训练
    - `def set_module_enabled(self, module_id, enabled)` — 设置模块是否启用
    - `def build_optimizer(self, lr, weight_decay, betas, scheduler_kind, scheduler_T_0, scheduler_eta_min_factor)` — 构建统一优化器
    - `def step(self, sensory_data, targets, compute_losses)` — 统一训练步骤
    - `def _forward(self, sensory, targets)` 
    - `def _compute_losses(self, forward_results, targets)` 
    - ... 另 5 个方法
  - `def get_training_orchestrator()` — 获取训练编排器单例

## `registry`  [registry, ⚠孤立, 482行]
- 物理位置: `common/L2_0_tools/plugins/agent/plugin/registry.py`
- 完整模块路径: `common.L2_0_tools.plugins.agent.plugin.registry`
- 说明: 算法插件注册表 — 可插拔模型组件管理系统 (re-export shell)
  - **class PluginManager(ToolBase)** — 
    - `def __init__(self, config_path)` 
    - `def discover(self)` 
    - `def _load_config(self)` 
    - `def _load_from_config(self)` 
    - `def _load_local(self, entry)` 
    - `def _load_subprocess(self, entry)` 
    - `def _load_remote(self, entry)` 
    - `def register(self, plugin)` 
    - `def unregister(self, plugin_id)` 
    - `def _sort_by_priority(self)` 
    - `def _check_conflicts(self, plugin)` 
    - `def _build_dag(self, phase)` 
    - ... 另 10 个方法

## `manager`  [manager, ⚠孤立, 439行]
- 物理位置: `common/L2_0_tools/modeling/checkpoint/manager.py`
- 完整模块路径: `common.L2_0_tools.modeling.checkpoint.manager`
- 说明: CheckpointManager — 训练周期多文件原子保存 + manifest校验 + 一致性加载
  - **class CheckpointIntegrityError(Exception)** — checkpoint完整性校验失败
  - **class CheckpointManager(ToolBase)** — 训练周期多文件原子保存 + manifest一致性校验
    - `def __init__(self, root_dir, max_shard_mb)` 
    - `def _ensure_dir(self)` 
    - `def save(self, ckpt_id, **components)` — 原子保存一个checkpoint的所有组件。
    - `def _save_ndarray(self, ckpt_dir, name, arr, manifest)` 
    - `def _save_sharded_ndarray(self, ckpt_dir, name, arr, manifest)` 
    - `def _save_dict(self, ckpt_dir, name, data, manifest)` 
    - `def _copy_file(self, ckpt_dir, name, src, manifest)` 
    - `def load(self, ckpt_id)` — 加载指定checkpoint, 自动校验完整性。
    - `def _load_sharded(self, ckpt_dir, name, info)` 
    - `def _load_json(self, ckpt_dir, info)` 
    - `def verify(self, ckpt_id)` — 校验checkpoint完整性 (不加载数据, 仅检查文件+哈希)。
    - `def list_checkpoints(self)` — 列出所有checkpoint (按时间排序)
    - ... 另 4 个方法
  - `def demo_checkpoint_manager()` 

## `integration`  [integration, ⚠孤立, 433行]
- 物理位置: `common/L2_0_tools/engines_toolkit/integration.py`
- 完整模块路径: `common.L2_0_tools.engines_toolkit.integration`
- 说明: ModuleIntegrationManager v1.0 — 模块动态配置集成运行时引擎
  - **class ModuleStatus(str, Enum)** — 
  - **class Profile(str, Enum)** — 
  - **class ModuleEntry** — 
  - **class LoadReport** — 
  - **class ModuleIntegrationManager(ToolBase)** — 模块动态配置集成运行时引擎
    - `def __init__(self, config_path, profile, auto_discover, project_root)` 
    - `def boot(self, profile, dependencies_only)` — 启动: 解析YAML → 拓扑排序 → 按需加载
    - `def _parse_yaml(self)` 
    - `def _filter_by_profile(self)` — 按部署 profile 过滤模块
    - `def _topological_sort(self)` — Kahn 算法拓扑排序
    - `def _load_module(self, entry)` — 加载单个模块（仅验证 import 路径，不实例化）
    - `def get(self, module_id)` — 延迟导入: 首次访问才真正 import + 实例化
    - `def get_all(self, layer)` 
    - `def enable(self, module_id)` — 热启用模块 + 级联激活全部依赖
    - `def disable(self, module_id)` — 热停用模块（检查下游依赖）
    - `def reload(self, module_id)` — 热重载模块
    - `def _auto_discover_modules(self)` — 扫描 src/systems/tiandao/ 目录树, 自动发现未注册模块
    - ... 另 3 个方法
  - `def get_manager(profile)` 

## `anysearch_adapter`  [adapter, ⚠孤立, 418行]
- 物理位置: `common/L2_0_tools/inference/search/anysearch_adapter.py`
- 完整模块路径: `common.L2_0_tools.inference.search.anysearch_adapter`
- 说明: AnySearch 统一搜索适配器 — KG → AnySearch → DuckDuckGo 三级 fallback
  - **class SourceLevel(ToolBase)** — 
  - **class SearchHit** — 搜索命中项
  - **class SmartSearchResult** — 智能搜索结果 — 对标 AnySearch 结构化输出
    - `def to_markdown(self)` — Markdown 结构输出 — 对标 AnySearch "减少 token 浪费"
    - `def to_context_chunk(self, max_chars)` — 紧凑上下文 — 对标 AnySearch token 优化
    - `def to_dict(self)` 
  - **class BatchSearchResult** — 
  - **class AnySearchAdapter(ToolBase)** — AnySearch 统一搜索适配器 — 三级 fallback + Markdown 输出
    - `def __init__(self, max_workers)` 
    - `def get_instance(cls)` 
    - `def reset_instance(cls)` 
    - `def set_api_key(self, key)` 
    - `def set_kg(self, kg)` 
    - `def _get_router(self)` 
    - `def _get_fetcher(self)` 
    - `def smart_search(self, query, domain_name, max_hits, use_cache)` — 智能搜索 — 对标 AnySearch UnifiedSearch 入口
    - `def scenario_search(self, query, scenario, max_hits)` — 场景化搜索 — 对标 AnySearch 5 场景评测
    - `def batch_search(self, queries, domain, max_workers)` — 批量并行搜索 — 对标 AnySearch batch search
    - `def _search_kg(self, query, domain, limit)` — Level 1: KnowledgeGraph 搜索
    - `def _search_anysearch(self, query, route, max_hits)` — Level 2: AnySearch API 搜索
    - ... 另 7 个方法

## `manager`  [manager, 🔗被引用x1, 394行]
- 物理位置: `common/L2_0_tools/training/teaching/multi/teacher/manager.py`
- 完整模块路径: `common.L2_0_tools.training.teaching.multi.teacher.manager`
- 说明: 多教师管理器 — 支持多个 Ollama 教师模型进行蒸馏
  - **class TeacherRole(Enum)** — 教师角色
  - **class EnsembleMethod(Enum)** — 多教师集成方法
  - **class TeacherModel** — 单个教师模型
    - `def success_rate(self)` 
    - `def __post_init__(self)` 
  - **class MultiTeacherConfig** — 多教师配置
  - **class MultiTeacherManager(ToolBase)** — 多教师管理器
    - `def __init__(self, config)` 
    - `def add_teacher(self, model_name, weight, role)` — 添加教师模型
    - `def remove_teacher(self, model_name)` — 移除教师模型
    - `def set_weight(self, model_name, weight)` — 设置教师权重
    - `def get_ready_teachers(self)` — 获取就绪的教师列表
    - `def auto_discover(self)` — 自动发现可用的 Ollama 教师模型
    - `def auto_setup(self, max_teachers)` — 自动配置多个教师模型
    - `def distill_with_teachers(self, student, topic, method)` — 使用多个教师进行蒸馏
    - `def _get_teacher_output(self, teacher, topic)` — 获取单个教师的输出
    - `def _weighted_average_distill(self, teacher_outputs, student, topic)` — 加权平均蒸馏
    - `def _consensus_distill(self, teacher_outputs, student, topic)` — 共识蒸馏
    - `def _bootstrap_distill(self, teacher_outputs, student, topic)` — 自举蒸馏：随机选择教师组合
    - ... 另 3 个方法
  - **class _TestAdapter** — 快速测试适配器
    - `def __init__(self, model_name)` 
    - `def check(self)` 
  - `def get_multi_teacher_manager()` — 获取多教师管理器单例

## `export_bridge`  [bridge, ⚠孤立, 387行]
- 物理位置: `common/L2_0_tools/weights/export_bridge.py`
- 完整模块路径: `common.L2_0_tools.weights.export_bridge`
- 说明: 权重导出桥接器 — 分离架构 ↔ llama.cpp GGUF 对齐层
  - **class ExportFormat(Enum)** — 
  - **class ExportQuantLevel(Enum)** — 
  - **class ExportEntry** — 
    - `def age_seconds(self)` 
  - **class WeightExportBridge(ToolBase)** — 权重导出桥接器 — 将分离架构的权重快照导出为可被外部引擎加载的格式
    - `def __init__(self, export_dir)` 
    - `def _index_path(self)` 
    - `def _load_index(self)` 
    - `def _save_index(self)` 
    - `def export(self, weights, source_snapshot_id, format, quant, arch_config, label)` 
    - `def _apply_quantization(self, weights, quant)` 
    - `def _write_safetensors(self, path, weights)` 
    - `def _infer_arch_config(self, weights)` 
    - `def _build_metadata(self, arch, fmt, quant, weights)` 
    - `def _to_gguf_compat(self, arch)` 
    - `def _checksum(self, weights)` 
    - `def list_exports(self)` 
    - ... 另 5 个方法
  - **class HybridInferenceOrchestrator(ToolBase)** — 混合推理编排器 — Python学习 ↔ 定期导出 ↔ llama.cpp推理 三模自动切换
    - `def __init__(self, snapshot_manager, llm_engine, composer, export_dir, auto_export_interval)` 
    - `def ensure_exported(self, force)` 
    - `def generate(self, user_query, kg_facts, cognitive_state, time_context)` 
    - `def _generate_external_llm(self, user_query, kg_facts, cognitive_state, time_context)` 
    - `def _generate_rule_fallback(self, user_query, kg_facts, cognitive_state, time_context)` 
    - `def _ensure_self_export(self)` 
    - `def get_current_backend(self)` 
    - `def get_statistics(self)` 
    - `def get_export_history(self)` 
  - **class WeightSyncScheduler(ToolBase)** — 权重同步调度器 — 定期将学习到的权重推送到导出层
    - `def __init__(self, orchestrator, interval, auto_start)` 
    - `def start(self)` 
    - `def stop(self)` 
    - `def _sync_loop(self)` 
    - `def export_count(self)` 
    - `def get_statistics(self)` 

## `pipeline`  [pipeline, ⚠孤立, 375行]
- 物理位置: `common/L2_0_tools/training/evaluation/moore/eval/pipeline.py`
- 完整模块路径: `common.L2_0_tools.training.evaluation.moore.eval.pipeline`
- 说明: MooreEval 执行期验证管道 — 对标 MusaCoder 的编译→执行→反作弊→评分
  - **class Stage(Enum)** — 
  - **class StageReport** — 
  - **class MooreEvalResult** — 对标 MooreEval 的完整验证结果
    - `def to_dict(self)` 
  - **class MooreEvalPipeline(ToolBase)** — MooreEval 执行期验证管道
    - `def __init__(self)` 
    - `def evaluate_module(self, python_path, class_name, test_data)` — 执行完整的 MooreEval 管道
    - `def evaluate_architecture(self, arch_config)` — 对架构配置中所有模块执行 MooreEval
    - `def _stage_import(self, python_path, class_name)` — Stage 1: 导入 + 实例化 — 对标编译检查
    - `def _stage_correctness(self, instance, test_data)` — Stage 2: 正确性 — 前向传播 + 非NaN + 非退化
    - `def _stage_anti_cheat(self, instance, python_path)` — Stage 3: 反作弊 — 检测投机取巧
    - `def _stage_performance(self, instance, test_data)` — Stage 4: 性能基准 — 推理延迟 + 吞吐量
    - `def get_statistics(self)` 

## `encoding_manager`  [manager, ⚠孤立, 361行]
- 物理位置: `common/L2_0_tools/encoding_manager.py`
- 完整模块路径: `common.L2_0_tools.encoding_manager`
- 说明: 统一编码管理转换器
  - **class EncodingManager(ToolBase)** — 编码管理转换器类
    - `def __init__(self, target_encoding, remove_bom)` — 初始化编码管理器
    - `def detect_encoding(self, file_path)` — 检测文件编码
    - `def fix_file_encoding(self, file_path)` — 修复单个文件的编码问题
    - `def process_directory(self, directory, file_extensions)` — 处理目录下的所有文件
    - `def _generate_report(self)` — 生成处理报告
    - `def create_prevention_script(self, output_path)` — 创建编码预防脚本
  - `def _get_logs_dir()` 
  - `def __getattr__(name)` 
  - `def main()` — 主函数

## `loader`  [loader, ⚠孤立, 361行]
- 物理位置: `common/L2_0_tools/modeling/weights/auto_loader/loader.py`
- 完整模块路径: `common.L2_0_tools.modeling.weights.auto_loader.loader`
- 说明: 权重自动扫描加载器 — 扫 data/weights/*.npy → 匹配架构参数 → 自动加载
  - **class MatchResult** — 
  - **class ScanReport** — 
    - `def loaded_count(self)` 
    - `def summary(self)` 
  - **class WeightAutoLoader(ToolBase)** — 扫描权重目录 → 模糊匹配参数名 → 自动加载 → 形状验证
    - `def __init__(self, model, weight_dir)` 
    - `def scan_and_load(self, directory)` — 扫描目录下所有 .npy/.npz → 模糊匹配模型参数 → 自动加载。
    - `def load_single(self, param_name, file_path)` — 明确指定: 把某个文件加载到某个参数
    - `def _scan_files(self, directory)` 
    - `def _get_param_shapes(self)` 
    - `def _match_exact(self, fname, full_path, params)` 
    - `def _match_fuzzy(self, fname, full_path, params)` 
    - `def _try_load(self, param_name, fname, full_path, expected_shape)` 
    - `def _try_load_with_arr(self, param_name, fname, arr, expected_shape)` 
    - `def _load_array(self, path)` 
    - `def _load_sharded(self, shard_dir)` 
    - `def _set_param(self, param_name, arr, expected_shape)` 
  - `def demo_auto_loader()` 

## `snapshot_exporter`  [exporter, 🔗被引用x1, 308行]
- 物理位置: `common/L2_0_tools/snapshot_exporter.py`
- 完整模块路径: `common.L2_0_tools.snapshot_exporter`
- 说明: 模型快照导出器 — 将天道自演化的权重/参数/词表打包为可分发的"模型尸体"
  - **class SnapshotFormat(Enum)** — 
  - **class Provenance** — 
    - `def to_dict(self)` 
  - **class SnapshotReport** — 
    - `def success(self)` 
  - **class SnapshotExporter(ToolBase)** — 模型快照导出器 — 仅响应显式调用, 不自动执行
    - `def __init__(self, system_report, project_root)` 
    - `def export(self, output_dir, name, fmt, include_readme, include_license)` 
    - `def _collect_weights(self, project_root, snapshot_dir, warnings)` 
    - `def _collect_params(self, project_root, snapshot_dir, warnings)` 
    - `def _collect_vocab(self, project_root, snapshot_dir, warnings)` 
    - `def _generate_readme(self, snapshot_dir, provenance, weight_count, param_count, vocab_size)` 
    - `def _copy_license(self, project_root, snapshot_dir)` 
    - `def _make_zip(self, dir_path)` 
  - `def _compute_dir_size_mb(path)` 
  - `def demo_export()` 

## `weight_registry`  [registry, 🔗被引用x3, 306行]
- 物理位置: `common/L2_0_tools/modeling/weights/weight_registry.py`
- 完整模块路径: `common.L2_0_tools.modeling.weights.weight_registry`
- 说明: WeightRegistry — 统一权重/参数/数据配置表
  - **class WeightRegistry(ToolBase)** — 
    - `def __new__(cls, *args, **kwargs)` 
    - `def __init__(self, config_path)` 
    - `def _get_storage(self)` 
    - `def load(self)` 
    - `def resolve_model(self, model_key, preferred)` — 解析模型权重文件路径
    - `def resolve_model_path(self, model_key)` — 获取单文件模型权重绝对路径
    - `def resolve_hf_model_id(self, model_key)` — 获取 HuggingFace 模型 ID
    - `def resolve_files(self, model_key)` — 解析模型的所有权重文件路径
    - `def resolve_param(self, param_key)` 
    - `def resolve_checkpoint_path(self, filename)` — 获取检查点目录下的文件绝对路径
    - `def resolve_data(self, data_key)` 
    - `def _resolve_section(self, section, key)` 
    - ... 另 13 个方法

## `manager`  [manager, ⚠孤立, 305行]
- 物理位置: `common/L2_0_tools/modeling/weights/synchronization/manager.py`
- 完整模块路径: `common.L2_0_tools.modeling.weights.synchronization.manager`
- 说明: WeightSynchronizationManager — 跨模块权重同步管理器 v2.0
  - **class SyncMode(Enum)** — 
  - **class SyncEvent** — 
    - `def to_dict(self)` 
  - **class ModuleWeightNamespace** — 
    - `def snapshot(self)` 
    - `def checksum(self)` 
  - **class WeightSynchronizationManager(ToolBase)** — 跨模块权重同步管理器
    - `def __init__(self, snapshot_dir)` 
    - `def register_module(self, module_id, initial_weights, frozen_keys, metadata)` 
    - `def unregister_module(self, module_id)` 
    - `def get_weights(self, module_id)` 
    - `def get_weight(self, module_id, key)` 
    - `def set_weight(self, module_id, key, value)` 
    - `def set_weights(self, module_id, weights)` 
    - `def freeze_keys(self, module_id, keys)` 
    - `def unfreeze_keys(self, module_id, keys)` 
    - `def sync_weights(self, source_module, target_module, mode, alpha, key_filter, dry_run)` 
    - `def _align_shapes(self, src, tgt)` 
    - `def broadcast(self, source_module, target_modules, mode, alpha)` 
    - ... 另 7 个方法
  - `def get_sync_manager()` 

## `data_pipeline`  [pipeline, 🔗被引用x2, 300行]
- 物理位置: `common/L2_0_tools/training/trainer/data_pipeline.py`
- 完整模块路径: `common.L2_0_tools.training.trainer.data_pipeline`
- 说明: 训练数据管道 — 数据加载、分词、批次划分
  - **class DataPipeline(ToolBase)** — 
    - `def __init__(self, project_root, tokenizer, max_seq_len, batch_size, max_items, _yaml_cfg)` 
    - `def from_config(cls, tokenizer, config_path)` 
    - `def load_from_files(self, file_paths, max_items, build_vocab)` 
    - `def unload_data(self)` 
    - `def discover_and_load(self)` 
    - `def _load_file(self, fpath)` 
    - `def _extract_texts(obj)` 
    - `def _builtin_corpus()` 
    - `def build_vocabulary(self)` 
    - `def tokenize_all(self)` 
    - `def pad_all_items(self, pad_to)` 
    - `def split(self, seed)` 
    - ... 另 4 个方法

## `reloader`  [loader, ⚠孤立, 289行]
- 物理位置: `common/L2_0_tools/module_registry/hot/reloader.py`
- 完整模块路径: `common.L2_0_tools.module_registry.hot.reloader`
- 说明: Python模块热加载器 - 支持运行时动态重载Python模块
  - **class ModuleHotReloader(ToolBase)** — Python模块热加载器
    - `def __init__(self)` 
    - `def monitor_module(self, module_name, on_reload)` — 监控指定模块
    - `def _get_file_hash(self, file_path)` — 计算文件哈希
    - `def _get_last_modified(self, file_path)` — 获取文件最后修改时间
    - `def start(self)` — 启动监控线程
    - `def stop(self)` — 停止监控线程
    - `def _check_all_modules(self)` — 检查所有监控的模块是否有变更
    - `def _reload_module(self, module_name)` — 重载指定模块
    - `def _update_class_instances(self, old_module, new_module)` — 更新类实例（将旧实例的属性迁移到新类）
    - `def _invoke_callbacks(self, module_name, new_module)` — 触发重载回调
    - `def register_instance(self, class_name, instance)` — 注册实例用于热更新
    - `def unregister_instance(self, class_name, instance)` — 取消注册实例
    - ... 另 5 个方法
  - `def hot_reload_decorator(module_name)` — 装饰器：标记类需要支持热更新
  - `def reload_module(module_name)` — 便捷函数：手动重载指定模块
  - `def start_hot_reloader()` — 便捷函数：启动热加载器
  - `def stop_hot_reloader()` — 便捷函数：停止热加载器

## `model_adapter`  [adapter, ⚠孤立, 279行]
- 物理位置: `common/L2_0_tools/seeds/model_adapter.py`
- 完整模块路径: `common.L2_0_tools.seeds.model_adapter`
- 说明: 种子模型适配器 - Seed Model Adapter
  - **class SeedImportResult** — 种子导入结果
  - **class SeedModelAdapter(ToolBase)** — 种子模型适配器 — 外部模型到天道系统的统一入口
    - `def __init__(self, storage_dir)` 
    - `def detect_format(self, model_path)` — 检测模型格式
    - `def import_model(self, model_path, model_name, label, commercial_use, explicit_license, attribution, license_url, target_dim, skip_compliance)` — 导入外部模型作为天道种子
    - `def quick_import(self, model_path, model_name, commercial_use, skip_compliance)` — 快速导入（自动检测所有信息）
    - `def get_import_history(self, limit)` 
    - `def get_stats(self)` 

## `pipeline`  [pipeline, ⚠孤立, 265行]
- 物理位置: `common/L2_0_tools/training/model/refinement/pipeline.py`
- 完整模块路径: `common.L2_0_tools.training.model.refinement.pipeline`
- 说明: 模型精炼流水线 — 剪枝 + 量化 + 蒸馏 + 速度基准对比
  - **class RefinementStage** — 
  - **class RefinementReport** — 
  - **class ModelRefinementPipeline(ToolBase)** — 模型精炼流水线 — 自动化三步走
    - `def __init__(self, prune_threshold, quantize_bits, distill_temperature)` 
    - `def run(self, model, dummy_input, prune, quantize, distill, student_model)` 
    - `def _stage_prune(self, model, dummy_input)` 
    - `def _stage_quantize(self, model, dummy_input)` 
    - `def _stage_distill(self, teacher, student, dummy_input)` 
    - `def _count_params(model)` 
    - `def _benchmark_forward(model, dummy, warmup, runs)` 
    - `def _infer(model, dummy)` 
    - `def _save_report(self, report)` 

## `oss_connector`  [connector, ⚠孤立, 263行]
- 物理位置: `common/L2_0_tools/communication/networking/oss_connector.py`
- 完整模块路径: `common.L2_0_tools.communication.networking.oss_connector`
- 说明: 开源组件连接适配层 — OpenSourceConnector v2.0
  - **class OSSScreenCapture(ToolBase)** — 
    - `def __init__(self, monitor, fps)` 
    - `def capture(self, ctx)` 
    - `def capture_frame(self)` 
    - `def get_frame(self)` 
    - `def read(self)` 
  - **class _NumPyLIFReplacement** — NumPy LIF — 零依赖回退, 当 SpikingJelly/snnTorch 不可用时
    - `def __init__(self, n_units, threshold, tau, dt)` 
    - `def forward(self, visual_features)` 
    - `def learn_from_feedback(self, inputs)` 
    - `def reset(self)` 
  - **class OSSSNNActionGenerator(ToolBase)** — 
    - `def __init__(self, device)` 
    - `def forward(self, visual_features)` 
    - `def decode_action(self, spikes)` 
    - `def decode(self, spikes)` 
    - `def decode_spikes(self, spikes)` 
    - `def generate(self, spikes)` 
    - `def learn_from_feedback(self, inputs)` 
  - **class OSSActionExecutor(ToolBase)** — 
    - `def __init__(self)` 
    - `def execute(self, action_command)` 
    - `def run(self, x)` 
    - `def call(self, x)` 
    - `def trigger(self, x)` 
  - **class OSSKnowledgeGraph(ToolBase)** — 
    - `def __init__(self, name)` 
    - `def _reset(self)` 
    - `def get_all_nodes(self)` 
    - `def get_all_edges(self)` 
    - `def add_node(self, node_id, attrs)` 
    - `def add_edge(self, src, dst, attrs)` 
    - `def save_snapshot(self, graph_update)` 
    - `def inject_knowledge(self, graph_update)` 
  - **class OSSWorldModel(ToolBase)** — 
    - `def __init__(self, dim)` 
    - `def get_current_state(self, ctx)` 
    - `def simulate(self, current_state, steps)` 
    - `def verify_prediction(self, predicted_state, current_state)` 
    - `def update(self, verification_result)` 
    - `def predict(self, state)` 
    - `def forward(self, state)` 
    - `def rollout(self, state, steps)` 
    - `def run(self, state)` 
    - `def verify(self, *args)` 
    - `def compare(self, *args)` 
    - `def check(self, *args)` 
    - ... 另 1 个方法
  - `def inject_all_to_scheduler(scheduler, system)` 

## `pipeline`  [pipeline, ⚠孤立, 261行]
- 物理位置: `common/L2_0_tools/training/kernel/optimization/pipeline.py`
- 完整模块路径: `common.L2_0_tools.training.kernel.optimization.pipeline`
- 说明: 核函数优化管道 — 硬件感知编码 + 约束解码 + MooreEval 完整闭环
  - **class KernelTaskType(Enum)** — 
  - **class KernelOptimizationResult** — 对标 MusaCoder 的核函数优化结果
  - **class KernelOptimizationPipeline(ToolBase)** — 核函数优化管道 — 完整硬件感知→约束→验证闭环
    - `def __init__(self, target_arch)` 
    - `def optimize_block_config(self, problem_size, task_type, shared_mem_per_thread, target_regs, max_candidates)` — 硬件感知优化 — 对标 MusaCoder 核函数生成前的配置搜索
    - `def optimize_for_tensor_core(self, m, n, k, dtype)` — 张量核心优化 — 利用 MMA 指令的最优分块搜索
    - `def full_moore_eval_loop(self, kernel_source, reference_pytorch_fn, test_input)` — 完整 MooreEval 闭环 — 编译→执行→反作弊→性能
    - `def _score_config(self, report, task_type)` 
    - `def _generate_block_candidates(self, problem_size, task_type)` 
    - `def _check_source_compilation(self, source)` 
    - `def _verify_correctness(self, kernel_source, reference_fn, test_input)` 
    - `def get_best_config(self, task_type, problem_size)` 
    - `def get_statistics(self)` 

## `trunk_pipeline`  [pipeline, 🔗被引用x1, 255行]
- 物理位置: `common/L2_0_tools/training/trunk_pipeline.py`
- 完整模块路径: `common.L2_0_tools.training.trunk_pipeline`
- 说明: TiandaoTrunkPipeline — 单主干训练管道 v1.0 (re-export 壳)
  - **class TiandaoTrunkPipeline(ForwardMixin, GradientMixin, ExporterMixin)** — 
    - `def __init__(self, device)` 
    - `def attach_branch(self, module_id, module, role, trainable, lr_scale, loss_weight, forward_fn)` 
    - `def detach_branch(self, module_id)` 
    - `def set_trunk(self, trunk_model)` 
    - `def configure(self, lr, weight_decay, grad_clip, merge_dim)` 
    - `def fit(self, data_loader, epochs, sensory_dim, batch_size)` 
    - `def save_checkpoint(self, path)` 
    - `def load_checkpoint(self, path, strict)` 
  - `def create_trunk_pipeline(device)` 
  - `def load_trunk_from_config(config_path, device)` 

## `manager`  [manager, 🔗被引用x1, 234行]
- 物理位置: `common/L2_0_tools/path/manager.py`
- 完整模块路径: `common.L2_0_tools.path.manager`
  - **class PathManager(ToolBase)** — 
    - `def __new__(cls, config_path)` 
    - `def __init__(self, config_path)` 
    - `def _resolve(self, config_path)` 
    - `def _get_project_root_default(self)` — 获取项目根目录（不依赖其他模块）
    - `def _load_path_registry(self)` — 从 path_registry.yaml 加载路径配置
    - `def _get_machine_name(cls)` 
    - `def reload(cls, config_path)` 
    - `def get(self, key, default)` — 统一路径获取接口
    - `def get_or_create(self, key)` — 获取路径并确保目录存在
    - `def get_project_root(self)` 
    - `def get_src_dir(self)` 
    - `def get_data_dir(self)` 
    - ... 另 30 个方法

## `manager`  [manager, 🔗被引用x1, 231行]
- 物理位置: `common/L2_0_tools/modeling/weights/core/manager.py`
- 完整模块路径: `common.L2_0_tools.modeling.weights.core.manager`
  - **class WeightDiffManager(ToolBase)** — 
    - `def __init__(self, manager)` 
    - `def load_weight_diff(self, name)` 
    - `def apply_weight_diff(self, base, diff)` 
  - **class _VersionStore** — 
    - `def __init__(self, base_dir)` 
    - `def add(self, name, version, filepath)` 
    - `def latest_version(self, name)` 
    - `def latest_path(self, name)` 
    - `def history(self, name)` 
    - `def dir(self)` 
  - **class WeightManager(ToolBase)** — 
    - `def __init__(self, weights_dir)` 
    - `def _make_path(self, name, ext)` 
    - `def _hash_bytes(self, data)` 
    - `def _throttle_check(self, name)` 
    - `def save(self, name, weights, async_save)` 
    - `def load(self, name)` 
    - `def merge_weights_ema(self, weight_names, output_name, alpha)` 
    - `def save_with_version(self, name, weights)` 
    - `def get_version_history(self, name)` 
    - `def load_latest_version(self, name)` 
    - `def save_sharded_weights(self, name, weights, shard_size)` 
    - `def load_sharded_weights(self, name)` 
    - ... 另 14 个方法

## `compat`  [compat, ⚠孤立, 222行]
- 物理位置: `common/L2_0_tools/compat.py`
- 完整模块路径: `common.L2_0_tools.compat`
- 说明: Python版本兼容性工具模块
  - `def check_python_version()` — 检查Python版本是否符合要求
  - `def format_string(fmt, *args, **kwargs)` — 跨版本字符串格式化,兼容f-strings和传统格式化
  - `def get_python_version_str()` — 获取Python版本字符串
  - `def check_latest_version_compatibility()` — 检查最新Python版本的兼容性 - 自动检测并验证最新Python版本的兼容性
  - `def get_compatible_dependency_versions()` — 获取兼容的依赖包版本 - 根据Python版本自动选择兼容的依赖包版本
  - `def auto_adapt_to_new_version()` — 自动适应新版本Python - 提供自动兼容性适配建议
  - `def is_compatible()` — 检查当前Python版本是否兼容 - 自动支持Python 3.8及以上所有版本

## `tunnel_manager`  [manager, ⚠孤立, 216行]
- 物理位置: `common/L2_0_tools/communication/networking/tunnel_manager.py`
- 完整模块路径: `common.L2_0_tools.communication.networking.tunnel_manager`
- 说明: 天道公网隧道管理器 — 多引擎自动降级
  - **class TunnelInfo(ToolBase)** — 
    - `def __init__(self)` 
  - **class TunnelManager(ToolBase)** — 
    - `def get_instance(cls)` 
    - `def __init__(self)` 
    - `def _resolve_tools_dir()` 
    - `def get_status(self)` 
    - `def get_tools_available(self)` 
    - `def start(self, port, tool)` 
    - `def stop(self)` 
    - `def _resolve_tools(self, tool)` 
    - `def _frp_cmd(self, exe, port)` 
    - `def _generate_frp_config(self, port)` 
    - `def _try_start(self, tool_name, cmd_builder, port)` 
  - `def get_tunnel_manager()` 

## `adapter`  [adapter, ⚠孤立, 213行]
- 物理位置: `common/L2_0_tools/inference/search/unified/search/adapter.py`
- 完整模块路径: `common.L2_0_tools.inference.search.unified.search.adapter`
- 说明: 统一搜索适配器 — 参考 AnySearch 分层路由架构
  - **class SearchDomain(Enum)** — 
  - **class SearchSource(Enum)** — 
  - **class SearchResult** — 
    - `def to_dict(self)` 
  - **class BatchSearchResult** — 
  - **class UnifiedSearchAdapter(ToolBase)** — 统一搜索适配器 — 单例模式
    - `def __init__(self, max_workers)` 
    - `def get_instance(cls)` 
    - `def reset_instance(cls)` 
    - `def _get_fetcher(self)` 
    - `def _get_kg(self)` 
    - `def classify_intent(self, query)` — 自动识别查询意图 → 返回最佳搜索域
    - `def select_source(self, domain)` — 根据意图域选择最优搜索源
    - `def search(self, query, domain, max_results)` — 单一查询 — 自动意图路由
    - `def batch_search(self, queries, shared_domain)` — 批量并行搜索 — 最多 5 个查询
    - `def search_by_domain(self, query, domain)` — 按指定域搜索 — 跳过意图分类
    - `def get_sub_domains(self)` — 列出可用搜索域及其子域
    - `def _search_kg(self, query)` 
    - ... 另 3 个方法

## `pipeline_controller`  [pipeline, ⚠孤立, 213行]
- 物理位置: `common/L2_0_tools/training/pipeline_controller.py`
- 完整模块路径: `common.L2_0_tools.training.pipeline_controller`
  - **class TrainingPipelineBatchState** — 
    - `def __post_init__(self)` 
  - **class TrainingPipelineController(ToolBase)** — 
    - `def __init__(self, config)` 
    - `def from_config(cls, config_path)` 
    - `def enabled(self)` 
    - `def dual_line_interval_epochs(self)` 
    - `def brain_fluid_loss_weight(self)` 
    - `def attach_system(self, system)` 
    - `def attach_trainer(self, trainer)` 
    - `def attach_bridge(self, bridge)` 
    - `def set_dual_line_factory(self, factory)` 
    - `def stage_enabled(self, name)` 
    - `def on_batch(self, lm_loss, batch_size, coherence, entropy, purity)` 
    - `def on_epoch_end(self, epoch, train_loss, val_loss, val_acc)` 
    - ... 另 9 个方法

## `config_loader`  [loader, 🔗被引用x2, 210行]
- 物理位置: `common/L2_0_tools/training/config_loader.py`
- 完整模块路径: `common.L2_0_tools.training.config_loader`
- 说明: 统一训练配置加载器 — TrainingConfigLoader
  - **class OptimizerConfig** — 
  - **class SchedulerConfig** — 
  - **class PhaseConfig** — 
  - **class ComponentConfig** — 
  - **class OrchestratorConfig** — 
  - **class TrainingConfigLoader** — 统一训练配置加载器
    - `def __new__(cls)` 
    - `def initialize(self)` 
    - `def _load_all_configs(self)` 
    - `def _load_unified_training(self)` 
    - `def _load_train_topology(self)` 
    - `def _get_default_unified_config(self)` 
    - `def get_orchestrator_config(self)` 
    - `def get_optimizer_config(self)` 
    - `def get_scheduler_config(self)` 
    - `def get_phases(self)` 
    - `def get_components(self)` 
    - `def get_topology_nodes(self)` 
    - ... 另 6 个方法
  - `def get_training_config()` — 获取全局训练配置实例（单例）

## `data_manager`  [manager, ⚠孤立, 194行]
- 物理位置: `common/L2_0_tools/training/train_system/data_manager.py`
- 完整模块路径: `common.L2_0_tools.training.train_system.data_manager`
- 说明: 数据管理器模块
  - **class DataRecord** — 数据记录
  - **class DatasetInfo** — 数据集信息
  - **class DataManager(ToolBase)** — 数据管理器
    - `def __init__(self, data_dir, cache_dir)` 
    - `def _compute_checksum(self, file_paths)` — 计算文件校验和
    - `def discover_datasets(self, patterns)` — 自动发现数据集
    - `def load_dataset(self, name, max_samples)` — 加载数据集（迭代器方式）
    - `def _load_jsonl(self, file_path, max_samples, current_count)` — 加载JSONL文件
    - `def _load_parquet(self, file_path, max_samples, current_count)` — 加载Parquet文件
    - `def get_dataset_info(self, name)` — 获取数据集信息
    - `def list_datasets(self)` — 列出所有数据集名称
    - `def has_new_data(self, name)` — 检查数据集是否有新数据
    - `def _load_cache(self)` — 加载缓存
    - `def _save_cache(self)` — 保存缓存
    - `def clear_cache(self)` — 清除缓存
    - ... 另 1 个方法

## `data_pipeline`  [pipeline, 🔗被引用x1, 190行]
- 物理位置: `common/L2_0_tools/training/data_pipeline.py`
- 完整模块路径: `common.L2_0_tools.training.data_pipeline`
- 说明: TrainingDataPipeline — 统一训练数据加载管道 v1.0
  - **class TextDataset** — 
    - `def __init__(self, data_paths, max_seq_len, max_samples, min_text_len)` 
    - `def _load_file(self, path, min_len, max_remaining)` 
    - `def _load_txt(self, path, min_len, max_count)` 
    - `def _load_jsonl(self, path, min_len, max_count)` 
    - `def _load_parquet(self, path, min_len, max_count)` 
    - `def _generate_synthetic(self, n)` 
    - `def __len__(self)` 
    - `def __getitem__(self, idx)` 
    - `def collate_fn(self, batch)` 
  - **class MultimodalDataset** — 
    - `def __init__(self, texts, images, audio_paths, max_samples)` 
    - `def __len__(self)` 
    - `def __getitem__(self, idx)` 
  - `def create_train_dataloader(data_paths, max_seq_len, batch_size, shuffle, num_workers)` 
  - `def quick_train_dataset(batch_size, n_batches)` 

## `pipeline_core`  [pipeline, ⚠孤立, 184行]
- 物理位置: `common/L2_0_tools/training/render/pipeline_core.py`
- 完整模块路径: `common.L2_0_tools.training.render.pipeline_core`
  - **class FrameAdapter(ABC, BaseModule)** — HyperFrames FrameAdapter — 统一动画/渲染后端的帧接口
    - `def __init__(self, adapter_id)` 
    - `def init(self)` — 初始化 — HyperFrames: 暂停所有动画, 准备确定性seek
    - `def get_duration_frames(self, timestep)` — 返回总帧数 — HyperFrames getDurationFrames()
    - `def seek(self, frame)` — 跳到指定帧 — HyperFrames seekFrame(frame)
    - `def render_frame(self, frame, context)` — 渲染指定帧 + 可选上下文
    - `def snapshot(self, frame)` — 获取当前帧快照
    - `def reset(self)` 
    - `def __repr__(self)` 
  - **class PaintingFrameAdapter(FrameAdapter)** — 画图帧适配器 — HyperFrames GSAP FrameAdapter 等价物
    - `def __init__(self, painting_session)` 
    - `def init(self)` 
    - `def set_strokes(self, strokes)` 
    - `def get_duration_frames(self, timestep)` 
    - `def seek(self, frame)` 
    - `def render_frame(self, frame, context)` 
    - `def snapshot(self, frame)` 
  - **class CognitiveFrameAdapter(FrameAdapter)** — 认知状态帧适配器 — 认知循环→帧接口
    - `def __init__(self, cognitive_state)` 
    - `def init(self)` 
    - `def get_duration_frames(self, timestep)` 
    - `def seek(self, frame)` 
    - `def record_state(self, state)` 
    - `def render_frame(self, frame, context)` 
    - `def snapshot(self, frame)` 
  - **class TripleEvaluationFrameAdapter(FrameAdapter)** — 三线评估帧适配器 — KG/TF/NN 评估→帧接口
    - `def __init__(self, evaluator)` 
    - `def init(self)` 
    - `def get_duration_frames(self, timestep)` 
    - `def seek(self, frame)` 
    - `def record_result(self, kg_score, tf_score, nn_score, total, round_idx)` 
    - `def snapshot(self, frame)` 
  - **class DeterministicSnapshot(BaseModule)** — HyperFrames 确定性强渲染 — 帧量化 + 确定性种子
    - `def __init__(self, timestep, seed)` 
    - `def next_frame(self)` — 进入下一帧 — HyperFrames seekFrame 调用
    - `def random(self, size)` — 确定性随机数 — HyperFrames 禁止 Math.random()
    - `def seed_random(self, seed)` 
    - `def quantize_time(self, seconds)` — HyperFrames quantizeTimeToFrame
    - `def frame_index(self, seconds)` 
    - `def update_content_hash(self, data)` — 内容哈希更新 — HyperFrames content signature
    - `def content_sig(self)` 
    - `def reset(self)` 
  - **class MultiPassPipeline(BaseModule)** — HyperFrames 多阶段管道 — 静态Phase1 + 动态Phase2
    - `def __init__(self)` 
    - `def add_pass(self, name, fn, requires_io, is_optional)` — 添加处理通 — HyperFrames Phase 注册
    - `def run(self, input_data)` — HyperFrames compile() — 运行所有处理通
    - `def get_phase_names(self)` 
  - **class ParallelEvaluator(BaseModule)** — HyperFrames parallelCoordinator — 三线并行评估
    - `def __init__(self, max_workers)` 
    - `def parallel_evaluate(self, tasks)` — 并行执行多个评估任务
    - `def shutdown(self)` 
    - `def stats(self)` 

## `adapter`  [adapter, 🔗被引用x1, 173行]
- 物理位置: `common/L2_0_tools/training/teaching/ollama/teacher/adapter.py`
- 完整模块路径: `common.L2_0_tools.training.teaching.ollama.teacher.adapter`
- 说明: Ollama 教师模型适配器 — 教师-学生蒸馏训练
  - **class OllamaTeacherAdapter(ToolBase)** — 
    - `def __init__(self, model, temperature, timeout)` 
    - `def check_model(self)` 
    - `def generate(self, prompt, max_tokens)` 
    - `def generate_logits(self, text, vocab_size, num_samples)` — 生成教师软标签向量 — 用于蒸馏损失计算
    - `def generate_embedding(self, text, dim)` — 生成教师语义嵌入向量 — 使用教师LM隐藏状态近似
    - `def generate_training_example(self, topic)` — 生成完整训练样本: 问题 + 教师答案 + 软标签
  - `def discover_working_models()` — 发现所有可用作教师的 Ollama 模型
  - `def create_teacher_batch(topics, model)` — 批量生成教师训练样本

## `novel_downloader`  [loader, ⚠孤立, 171行]
- 物理位置: `common/L2_0_tools/tools_top/novel_downloader.py`
- 完整模块路径: `common.L2_0_tools.tools_top.novel_downloader`
- 说明: 番茄小说网站文本下载工具（可选依赖）
  - **class NovelDownloader(ToolBase)** — 番茄小说下载器（可选依赖 selenium）
    - `def __init__(self, download_dir)` 
    - `def _init_driver(self)` 
    - `def open_website(self, url)` 
    - `def search_novel(self, keyword)` 
    - `def select_novel(self, novel_url)` 
    - `def watch_ad_for_download(self)` 
    - `def download_novel(self, novel_title)` 
    - `def close(self)` 
    - `def download_novel_by_keyword(self, keyword)` 
  - `def download_novel(keyword, download_dir)` — 下载小说的便捷函数
  - `def main()` 

## `exporter`  [exporter, 🔗被引用x1, 163行]
- 物理位置: `common/L2_0_tools/modeling/weights/core/exporter.py`
- 完整模块路径: `common.L2_0_tools.modeling.weights.core.exporter`
- 说明: 权重导出器 — 从 UnifiedSingularTrainer 中提取的权重管理职责
  - **class WeightExporter(ToolBase)** — 权重导出器 — 管理模型权重的导出、保存与加载
    - `def __init__(self, device)` 
    - `def export_npy_weights(self, model, epoch, step, history)` — 导出模型权重为 NPY 格式，附带 manifest.json
    - `def save_checkpoint(self, path, model, reconstruction_head, optimizer_manager, history, token_freq)` — 保存完整训练检查点
    - `def load_checkpoint(self, path, model, reconstruction_head, optimizer_manager, history, token_freq)` — 加载训练检查点，自动处理兼容性问题
    - `def _epoch_result_from_checkpoint(raw)` — 从检查点字典构造 EpochResult
    - `def _compatible_state_dict(ckpt_sd, target_sd)` — 过滤检查点中与目标形状不匹配的张量
    - `def get_embedding_matrix(model)` — 获取嵌入层权重矩阵（numpy 格式）

## `registry`  [registry, ⚠孤立, 147行]
- 物理位置: `common/L2_0_tools/agent/tool/registry.py`
- 完整模块路径: `common.L2_0_tools.agent.tool.registry`
- 说明: 统一 Agent 工具注册表 + Skill 系统 - Unified Agent Tool Registry
  - **class ToolCategory(Enum)** — 
  - **class ToolDef** — 
  - **class CommandDef** — 
  - **class AgentToolRegistry(ToolBase)** — 统一 Agent 工具注册表 + Skill 系统
    - `def __init__(self)` 
    - `def register(self, tool)` 
    - `def register_many(self, tools)` 
    - `def unregister(self, name)` 
    - `def get(self, name)` 
    - `def check_available(self, name)` 
    - `def list_tools(self, toolset, category)` 
    - `def list_available(self, toolset, category)` 
    - `def get_tool_schemas(self, toolset)` 
    - `def call_tool(self, name, args)` 
    - `def get_toolsets(self)` 
    - `def register_command(self, cmd)` 
    - ... 另 7 个方法

## `optimizer_manager`  [manager, 🔗被引用x1, 136行]
- 物理位置: `common/L2_0_tools/training/optimization/optimizer_manager.py`
- 完整模块路径: `common.L2_0_tools.training.optimization.optimizer_manager`
- 说明: 优化器管理器 — 从 UnifiedSingularTrainer 中提取的优化器管理职责
  - **class OptimizerManager(BaseModule)** — 优化器管理器 — 管理优化器和学习率调度
    - `def __init__(self, model, lr, weight_decay, warmup_steps, device)` 
    - `def _setup_optimizer(self, weight_decay)` — 设置 AdamW 优化器，区分 decay/no-decay 参数组
    - `def _setup_scheduler(self)` — 设置余弦退火预热重启调度器
    - `def zero_grad(self)` — 清零梯度
    - `def step(self, loss, extra_params)` — 执行完整的优化步骤：反向传播 + 梯度裁剪 + 优化器 + 调度器
    - `def conditional_step(self, loss, condition, extra_params)` — 条件性优化步骤：满足条件时执行 step，否则清零梯度
    - `def current_lr(self)` — 当前学习率
    - `def set_lr(self, lr)` — 设置所有参数组的学习率
    - `def adjust_lr(self, factor)` — 按因子调整学习率，返回新 LR
    - `def current_step(self)` 
    - `def current_step(self, value)` 
    - `def state_dict(self)` 
    - ... 另 3 个方法

## `loader`  [loader, ⚠孤立, 120行]
- 物理位置: `common/L2_0_tools/training/e2e/pipeline/loader.py`
- 完整模块路径: `common.L2_0_tools.training.e2e.pipeline.loader`
- 说明: EndToEndTrainingPipeline 配置加载器
  - `def _dynamic_import_class(python_path, class_name)` 
  - `def _get_default_pipeline_config_path()` 
  - `def load_e2e_pipeline(config_path, pipeline_name, device)` — 从配置文件加载端到端训练管道
  - `def _build_from_config(pipeline_config, device)` 

## `render_pipeline`  [pipeline, ⚠孤立, 104行]
- 物理位置: `common/L2_0_tools/training/render_pipeline.py`
- 完整模块路径: `common.L2_0_tools.training.render_pipeline`
  - **class RenderPipeline(ToolBase)** — HyperFrames producer 等价物 — 端到端渲染管道
    - `def __init__(self, timestep)` 
    - `def register_adapter(self, adapter)` 
    - `def get_adapter(self, name)` 
    - `def prepare(self, input_state)` — HyperFrames lint+validate — 预检
    - `def run_frame(self, frame, input_state)` — 单帧渲染 — HyperFrames frameCapture
    - `def render_sequence(self, input_state, num_frames)` — 渲染帧序列 — HyperFrames producer()
    - `def cleanup(self)` — HyperFrames cleanup — 清理层吞异常
    - `def stats(self)` 
  - `def get_render_pipeline()` 

## `pipeline`  [pipeline, ⚠孤立, 103行]
- 物理位置: `common/L2_0_tools/inference/pipeline.py`
- 完整模块路径: `common.L2_0_tools.inference.pipeline`
  - **class InferencePipeline(ToolBase)** — 轻量推理管道
    - `def __init__(self, model, tokenizer, config)` 
    - `def bind(self, model, tokenizer)` 
    - `def warmup(self, sample_text)` 
    - `def _compile_model(self)` 
    - `def generate(self, prompt, max_new_tokens)` 
    - `def generate_stream(self, prompt, max_new_tokens)` 
    - `def batch_inference(self, prompts, max_new_tokens)` 
    - `def _tokenize(self, text)` 
    - `def _detokenize(self, token)` 
    - `def _forward(self, tokens)` 
    - `def _sample_logits(self, logits)` 
    - `def _is_eos_token(self, token)` 
    - ... 另 1 个方法

## `data_loader`  [loader, ⚠孤立, 101行]
- 物理位置: `common/L2_0_tools/memmap/data_loader.py`
- 完整模块路径: `common.L2_0_tools.memmap.data_loader`
- 说明: MemMap 数据加载器 — 零拷贝大数据集加载
  - **class MemMapConfig** — MemMap 数据加载器配置
  - **class MemMapDataLoader(ToolBase)** — MemMap 零拷贝数据加载器
    - `def __init__(self, config)` 
    - `def load(self, train_path, val_path)` — 加载 memmap 文件
    - `def _load_bin(self, path)` 
    - `def get_batch_count(self, data_type)` 
    - `def prepare_batch(self, start_idx, data_type)` — 准备一个 batch 的 input/target
    - `def iter_batches(self, data_type)` — 迭代所有 batch
    - `def iter_batches_infinite(self, data_type)` — 无限迭代（训练循环用）
    - `def get_val_batch(self)` 
    - `def estimate_epoch_tokens(self)` 
    - `def estimate_batches_per_epoch(self)` 
    - `def is_loaded(self)` 
    - `def train_tokens(self)` 
    - ... 另 1 个方法

## `bridge`  [bridge, ⚠孤立, 90行]
- 物理位置: `common/L2_0_tools/modeling/weights/integrations/bridge.py`
- 完整模块路径: `common.L2_0_tools.modeling.weights.integrations.bridge`
- 说明: WeightInjectionBridge — 训练权重注入系统主模型 v1.0
  - **class InjectionResult** — 
    - `def __repr__(self)` 
  - **class WeightInjectionBridge(ToolBase)** — 
    - `def __init__(self, checkpoint_dir)` 
    - `def find_best_checkpoint(self)` 
    - `def inject(self, model, checkpoint_path, device)` 
    - `def _adapt_embedding_size(model, state_dict)` 
    - `def verify_injection(self, model)` 
  - `def load_and_verify(checkpoint_dir)` 

## `bridge`  [bridge, ⚠孤立, 78行]
- 物理位置: `common/L2_0_tools/modeling/predictor/bridge.py`
- 完整模块路径: `common.L2_0_tools.modeling.predictor.bridge`
- 说明: 认知矩阵 ↔ 分支预测器 桥接层
  - **class CognitiveStateDiscretizer(ToolBase)** — 
    - `def __init__(self, num_clusters, dim)` 
    - `def discretize(self, attention_vector, energy_spectrum)` 
    - `def get_recent_pattern(self, length)` 
  - **class ConfidenceBooster(ToolBase)** — 
    - `def __init__(self, window)` 
    - `def boost(self, prediction_conf, energy_spectrum)` 
  - **class CognitivePredictionBridge(ToolBase)** — 
    - `def __init__(self, state_dim, num_states)` 
    - `def on_cognitive_update(self, attention_vector, energy_spectrum, predicted_state_id, actual_state_id)` 
    - `def get_prior(self, state_id)` 
    - `def get_state_history(self, n)` 

## `pipeline`  [pipeline, ⚠孤立, 78行]
- 物理位置: `common/L2_0_tools/research/shannon/pipeline.py`
- 完整模块路径: `common.L2_0_tools.research.shannon.pipeline`
  - `def create_tiandao_cognitive_pipeline()` — 创建天道认知管道 — 五阶段认知→动作→验证→记忆→报告
  - `def get_shannon_engine()` 

## `integrator`  [integration, ⚠孤立, 75行]
- 物理位置: `common/L2_0_tools/plugins/packages/meta/feature/integrator.py`
- 完整模块路径: `common.L2_0_tools.plugins.packages.meta.feature.integrator`
- 说明: 元学习特征包 - 滑动窗口衰减积分器
  - **class SlidingWindowDecayIntegrator(ToolBase)** — 滑动窗口衰减积分器
    - `def __init__(self, window_size, decay_rate)` 
    - `def add_sample(self, feature_name, value, timestamp)` — 添加样本到滑动窗口
    - `def compute_integral(self, feature_name)` — 计算衰减积分
    - `def get_window_stats(self, feature_name)` — 获取窗口统计信息
    - `def clear_window(self, feature_name)` — 清除指定特征的窗口
    - `def clear_all(self)` — 清除所有窗口

## `data_loader`  [loader, ⚠孤立, 70行]
- 物理位置: `common/L2_0_tools/training/trunk/data_loader.py`
- 完整模块路径: `common.L2_0_tools.training.trunk.data_loader`
  - **class TrunkDataLoader(ToolBase)** — 
    - `def load_jsonl_files(pattern, max_samples)` 
    - `def load_txt_files(pattern, max_samples)` 
    - `def build_tensor_loader(texts, batch_size, max_seq_len)` 
    - `def load_all(max_samples)` 

## `multipack_adapter`  [adapter, ⚠孤立, 50行]
- 物理位置: `common/L2_0_tools/multipack_adapter.py`
- 完整模块路径: `common.L2_0_tools.multipack_adapter`
- 说明: Multipack采样器训练适配器
  - **class MultipackDataLoaderAdapter(ToolBase)** — Multipack 训练 DataLoader 适配器
    - `def __init__(self, sequences, batch_max_length, batch_size, shuffle, pad_token, seed)` 
    - `def pack_sequences(self, indices)` 
    - `def iter_batches(self)` 
    - `def estimate_efficiency(self)` 

## `loader`  [loader, ⚠孤立, 47行]
- 物理位置: `common/L2_0_tools/modeling/weights/core/loader.py`
- 完整模块路径: `common.L2_0_tools.modeling.weights.core.loader`
  - **class WeightLoader(ToolBase)** — 
    - `def __init__(self, weight_manager)` 
    - `def load_large_weights(self, name, use_mmap)` 
    - `def load_all_large_weights(self, patterns, use_mmap)` 
    - `def load_all_weights(self, patterns)` 
    - `def get_weights_summary(self, weights_dict)` 
    - `def _match_patterns(self, patterns)` 

## `kg_loader`  [loader, ⚠孤立, 38行]
- 物理位置: `common/L2_0_tools/knowledge/graph/kg_loader.py`
- 完整模块路径: `common.L2_0_tools.knowledge.graph.kg_loader`
- 说明: 知识图谱批量加载器
  - `def load_from_file(filepath)` 
  - `def import_to_kg(kg, triples)` 
  - `def load_all(kg)` 

## `compatibility`  [compat, 🔗被引用x1, 37行]
- 物理位置: `common/L2_0_tools/dependency/compatibility.py`
- 完整模块路径: `common.L2_0_tools.dependency.compatibility`
- 说明: 依赖兼容性管理器 — 检查 TensorFlow / JAX 共存兼容性
  - **class DependencyCompatibilityManager(ToolBase)** — 依赖兼容性管理器（单例）
    - `def __init__(self)` 
    - `def check_tensorflow_jax_compatibility(self)` — 检查 TensorFlow 与 JAX 的共存兼容性。
    - `def _probe(name)` 
  - `def get_dependency_compatibility_manager()` — 获取依赖兼容性管理器单例

## `config_loader`  [loader, ⚠孤立, 37行]
- 物理位置: `common/L2_0_tools/world/model/config_loader.py`
- 完整模块路径: `common.L2_0_tools.world.model.config_loader`
- 说明: 配置加载器 - Config Loader
  - `def load_world_model_config(config_path)` — 加载世界模型配置
  - `def get_optical_flow_config(mode)` — 获取光流配置

## `registry`  [registry, ⚠孤立, 31行]
- 物理位置: `common/L2_0_tools/path/registry.py`
- 完整模块路径: `common.L2_0_tools.path.registry`
- 说明: 路径注册表 — 从 configs/path_registry.yaml 加载路径映射
  - **class PathRegistry(ToolBase)** — 路径注册表 — 从 path_registry.yaml 权威配置加载
    - `def __init__(self, base_dir)` 
    - `def _load_from_yaml(self)` — 从 configs/path_registry.yaml 加载路径
    - `def register(self, key, path)` 
    - `def resolve(self, key)` 
    - `def list_all(self)` 
  - `def _resolve_project_root()` 

## `manager`  [manager, 🔗被引用x1, 24行]
- 物理位置: `common/L2_0_tools/dependency/manager.py`
- 完整模块路径: `common.L2_0_tools.dependency.manager`
- 说明: 依赖管理器 — 检查运行时依赖是否满足，按事件触发更新
  - **class DependencyManager(ToolBase)** — 依赖管理器（单例）
    - `def __init__(self)` 
    - `def check_and_update_on_event(self, event_name)` — 事件触发依赖检查。返回 True 表示所有已知依赖可用。
    - `def is_satisfied(self, name)` — 查询某个依赖是否满足（需先调用 check_and_update_on_event）。
    - `def _probe(name)` 
  - `def get_dependency_manager()` — 获取依赖管理器单例

## `loader`  [loader, ⚠孤立, 17行]
- 物理位置: `common/L2_0_tools/simple/resource/loader.py`
- 完整模块路径: `common.L2_0_tools.simple.resource.loader`
- 说明: 简化版资源加载器
  - **class SimpleResourceLoader(ToolBase)** — 简化版资源加载器: 支持加载配置文件
    - `def __init__(self, resources_dir)` 
    - `def load_config(self, config_name)` — 加载配置文件
    - `def save_config(self, config_name, config_data)` — 保存配置文件
    - `def get_config_path(self, config_name)` — 获取配置文件路径
    - `def list_configs(self)` — 列出所有配置文件

## `learn_orchestrator`  [orchestrator, 🔗被引用x4, 5行]
- 物理位置: `common/L2_0_tools/training/learn_orchestrator.py`
- 完整模块路径: `common.L2_0_tools.training.learn_orchestrator`
  - `def get_learn_orchestrator(data_dir)` 

## `bridge`  [bridge, ⚠孤立, 1行]
- 物理位置: `common/L2_0_tools/communication/federated/bridge.py`
- 完整模块路径: `common.L2_0_tools.communication.federated.bridge`
  - **class FederatedBridge(ToolBase)** — 
    - `def __init__(self, **kw)` 

## `bridge`  [bridge, ⚠孤立, 1行]
- 物理位置: `common/L2_0_tools/evolution/continuous/bridge.py`
- 完整模块路径: `common.L2_0_tools.evolution.continuous.bridge`
  - `def get_continuous_bridge()` 

## `coordinator`  [coordinator, ⚠孤立, 1行]
- 物理位置: `common/L2_0_tools/infra/integration/coordinator.py`
- 完整模块路径: `common.L2_0_tools.infra.integration.coordinator`
  - `def get_integration_coordinator()` 

## `adapter`  [adapter, ⚠孤立, 1行]
- 物理位置: `common/L2_0_tools/language/tts/adapter.py`
- 完整模块路径: `common.L2_0_tools.language.tts.adapter`
  - `def get_tts_adapter()` 

## `cspell_manager`  [manager, ⚠孤立, 1行]
- 物理位置: `common/L2_0_tools/tools_top/cspell_manager.py`
- 完整模块路径: `common.L2_0_tools.tools_top.cspell_manager`
- 说明: cSpell 词典管理器
  - `def update_cspell_dictionary()` — 更新 cSpell 词典
  - `def main()` 