# 逻辑清册 L5 层 (自动提取, 逻辑锚定物理位置)

> 由 scripts/extract_logic_inventory.py 生成 — 名字会变, 逻辑锚定在此

本层含真实逻辑连接文件: 57 个


## `system_orchestrator`  [orchestrator, ⚠孤立, 844行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/system_orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.system_orchestrator`
- 说明: 系统主流程编排器 v3 — 内→外 启动链 (v8.4 unified-perception)
  - **class OrchestratorReport** — 
  - **class SystemOrchestrator(BaseModule)** — 主流程编排器 — 内→外 串联启动全链
    - `def __init__(self)` 
    - `def initialize(self, enable_training)` 
    - `def _load_phase_config()` 
    - `def _phase_memory_preload(self)` 
    - `def _phase_weight_scan(self)` 
    - `def _phase_core_init(self)` 
    - `def _phase_weight_inject(self)` 
    - `def _phase_training_start(self)` 
    - `def _phase_stream_server(self)` 
    - `def _phase_weight_watcher(self)` 
    - `def _phase_consciousness(self)` 
    - `def _phase_video_perception(self)` 
    - ... 另 8 个方法
  - `def run_system(enable_training)` 
  - `def get_system_orchestrator()` 

## `integration_orchestrator`  [integration, 🔗被引用x1, 747行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/integration_orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.integration_orchestrator`
- 说明: 集成编排器 - 从 module_integration.yaml 动态构建整个系统
  - **class IntegrationOrchestrator(BaseModule)** — 统一集成编排器 - 系统的系统
    - `def __new__(cls, config_path)` 
    - `def __init__(self, config_path)` 
    - `def get_instance(cls)` — 获取编排器单例
    - `def get_system(cls)` — 获取 TiandaoSystem 单例 - 统一入口
    - `def reset_system(cls)` — 重置系统单例（用于测试或重载）
    - `def load_config(self)` — 加载统一集成配置（含 _import_dir 子文件目录）
    - `def _merge_sub_config(self, sub_cfg)` — 合并子配置到 self.config（顶层 dict 合并嵌套，列表追加）
    - `def validate_config(self)` — 验证配置完整性
    - `def compute_init_order(self)` — 拓扑排序计算初始化顺序
    - `def detect_hardware_profile(self)` — 自动检测硬件配置并匹配最优profile
    - `def build_system(self)` — 构建整个系统
    - `def _init_module(self, module_key)` — 初始化单个模块
    - ... 另 16 个方法
  - `def create_orchestrator(config_path)` — 工厂函数 - 创建集成编排器

## `bootstrap`  [bootstrap, ⚠孤立, 596行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.self.evolving.orchestrator.bootstrap`
- 说明: 天道自演化架构 — Bootstrap 初始化逻辑
  - **class SelfEvolvingOrchestratorBootstrapMixin(BaseModule)** — Bootstrap 初始化逻辑 Mixin
    - `def __init__(self, load_existing)` 
    - `def _load_yaml_config(self)` — [v17 合并] 读取 configs/unified_training.yaml
    - `def _get_topology_executor(self)` — [v7 新增] 延迟初始化动态自适应拓扑执行器
    - `def bootstrap(self, from_seed)` 
    - `def _unified_init_optimizer(self)` — [v17 合并] 统一训练: 所有子系统用同一个 optimizer 训练

## `manager_core`  [manager, ⚠孤立, 482行]
- 物理位置: `systems/tiandao/L5_2_services/plugin/manager_core.py`
- 完整模块路径: `systems.tiandao.L5_2_services.plugin.manager_core`
- 说明: PluginManager 核心实现
  - **class PluginManager(BaseModule)** — 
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

## `orchestrator`  [orchestrator, ⚠孤立, 479行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/unified/training/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.unified.training.orchestrator`
- 说明: UnifiedTrainingOrchestrator + TrainerRegistry — 统一训练编制 v1.0
  - **class ComponentEntry** — 
    - `def from_dict(d)` 
  - **class OrchestratorConfig** — 
    - `def from_file(path)` 
    - `def from_dict(d)` 
  - **class RegisteredComponent** — 
    - `def parameters(self)` 
  - **class TrainerRegistry(BaseModule)** — 
    - `def __init__(self)` 
    - `def register(self, name, module, lr, weight_decay, lr_scale, priority, train_forward)` 
    - `def unregister(self, name)` 
    - `def get(self, name)` 
    - `def disable(self, name)` 
    - `def components(self)` 
    - `def collect_param_groups(self, default_lr, default_wd)` 
    - `def state_dict(self)` 
    - `def load_state_dict(self, state)` 
    - `def train(self)` 
    - `def eval(self)` 
    - `def to(self, device)` 
    - ... 另 1 个方法
  - **class UnifiedTrainingOrchestrator(BaseModule)** — 
    - `def __init__(self, device)` 
    - `def register(self, name, module, **kwargs)` 
    - `def attach_pipeline_controller(self, controller)` 
    - `def load_registry_from_config(self, config, existing_instances)` 
    - `def build_optimizer(self, lr, weight_decay, betas, scheduler_kind, scheduler_T_0, scheduler_eta_min_factor)` 
    - `def unified_forward(self, sensory, text_tokens, consciousness_state)` 
    - `def _encode_sensory_to_consciousness(self, sensory)` 
    - `def compute_consciousness_modulation(self, coherence, entropy, purity)` 
    - `def train_step(self, sensory, text_tokens, coherence, entropy, purity)` 
    - `def save_checkpoint(self, path, extra)` 
    - `def load_checkpoint(self, path)` 
    - `def get_statistics(self)` 
  - `def _resolve_device(device_str)` 
  - `def _import_and_instantiate(class_path, init_kwargs)` 
  - `def create_unified_orchestrator(device, config_path, existing_instances)` 

## `api_registry`  [registry, 🔗被引用x1, 473行]
- 物理位置: `systems/tiandao/L5_2_services/api/integration/api_registry.py`
- 完整模块路径: `systems.tiandao.L5_2_services.api.integration.api_registry`
  - **class APIEntry** — public-apis 单个 API 条目
    - `def to_dict(self)` 
    - `def from_dict(cls, d)` 
  - **class AuthType(BaseModule)** — 
  - **class APIMarkdownParser(BaseModule)** — public-apis README.md 解析器 — Markdown表格→结构化数据
    - `def __init__(self)` 
    - `def parse_file(self, filepath)` — 解析 README.md → {category: [APIEntry, ...]}
    - `def _add_error(self, line_num, msg)` 
    - `def get_all_entries(self)` — 扁平化所有条目
    - `def errors(self)` 
    - `def stats(self)` 
  - **class APIFormatValidator(BaseModule)** — public-apis 格式校验器 — 5列完整性 + 合法值 + 字母序
    - `def __init__(self)` 
    - `def validate(self, entries)` 
    - `def get_valid_entries(self, entries)` — 过滤: 仅返回通过校验的条目
  - **class URLChecker(BaseModule)** — public-apis HTTP存活检测 — 真实请求验证 (urllib + requests双后端)
    - `def __init__(self, timeout_s, max_workers, sample_size)` 
    - `def check_batch(self, entries)` — 批量检测 — 并发HTTP请求
    - `def _check_one(self, entry)` — 检测单个URL (移植自 check_if_link_is_working)
    - `def _check_requests(self, url)` 
    - `def _check_urllib(self, url)` 
    - `def _is_cloudflare(self, code, resp)` 
    - `def _get_host(url)` 
    - `def stats(self)` 
  - **class APIKnowledgeBase(BaseModule)** — public-apis 知识库 — 分类索引 + 全字段搜索 + 存活过滤
    - `def __init__(self, entries)` 
    - `def _build_index(self)` 
    - `def load_from_dict(self, data)` 
    - `def load_json(self, path)` 
    - `def search(self, query, top_k, alive_only, https_only)` — 关键词搜索 → 返回最匹配的API
    - `def by_category(self, category)` — 按分类浏览
    - `def get_categories(self)` 
    - `def get_alive_ratio(self)` — 已验证存活的占比
    - `def to_dict(self)` 
    - `def save_json(self, path)` 
    - `def stats(self)` 
  - **class APIKnowledgePipeline(BaseModule)** — public-apis 完整数据管线 — 一步到位
    - `def __init__(self, readme_path)` 
    - `def _find_readme()` — 查找 public-apis README — 本地缓存 > GitHub下载
    - `def _download_readme(project_root)` — 从 GitHub 下载 public-apis README.md 并缓存
    - `def run(self, sample_size)` — 运行完整管线
    - `def _get_output_dir(self)` — 获取输出目录
    - `def stats(self)` 
  - `def get_api_kb()` — 获取API知识库 (惰性加载JSON缓存)
  - `def _find_registry_json()` 
  - `def get_api_registry()` 

## `bridge`  [bridge, ⚠孤立, 387行]
- 物理位置: `systems/tiandao/L5_2_services/weight/export/bridge.py`
- 完整模块路径: `systems.tiandao.L5_2_services.weight.export.bridge`
- 说明: 权重导出桥接器 — 分离架构 ↔ llama.cpp GGUF 对齐层
  - **class ExportFormat(Enum)** — 
  - **class ExportQuantLevel(Enum)** — 
  - **class ExportEntry** — 
    - `def age_seconds(self)` 
  - **class WeightExportBridge(BaseModule)** — 权重导出桥接器 — 将分离架构的权重快照导出为可被外部引擎加载的格式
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
  - **class HybridInferenceOrchestrator(BaseModule)** — 混合推理编排器 — Python学习 ↔ 定期导出 ↔ llama.cpp推理 三模自动切换
    - `def __init__(self, snapshot_manager, llm_engine, composer, export_dir, auto_export_interval)` 
    - `def ensure_exported(self, force)` 
    - `def generate(self, user_query, kg_facts, cognitive_state, time_context)` 
    - `def _generate_external_llm(self, user_query, kg_facts, cognitive_state, time_context)` 
    - `def _generate_rule_fallback(self, user_query, kg_facts, cognitive_state, time_context)` 
    - `def _ensure_self_export(self)` 
    - `def get_current_backend(self)` 
    - `def get_statistics(self)` 
    - `def get_export_history(self)` 
  - **class WeightSyncScheduler(BaseModule)** — 权重同步调度器 — 定期将学习到的权重推送到导出层
    - `def __init__(self, orchestrator, interval, auto_start)` 
    - `def start(self)` 
    - `def stop(self)` 
    - `def _sync_loop(self)` 
    - `def export_count(self)` 
    - `def get_statistics(self)` 

## `orchestrator`  [orchestrator, ⚠孤立, 372行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/dual/line/verification/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.dual.line.verification.orchestrator`
- 说明: 双线验证训练编排器 — 数据集学习 + 物理环境感知 + 联网搜索验证
  - **class DualLineStepMetrics** — 
  - **class DualLineReport** — 
  - **class WebSearchVerifier(BaseModule)** — 联网搜索验证器 — 封装 RealWebFetcher 作为训练验证源
    - `def __init__(self, enable_web, cache_size)` 
    - `def fetch_attributes(self, concepts)` — 对概念列表联网搜索，返回聚合特征向量
    - `def _search_concept(self, concept)` — 联网搜索单个概念 → 返回 128 维特征
    - `def _text_to_feature(text, dim)` — 文本 → 128维哈希特征
    - `def _local_fallback(concept)` — 无法联网时用词哈希作为回退
    - `def query_count(self)` 
  - **class DualLineTrainingOrchestrator(BaseModule)** — 双线验证训练编排器
    - `def __init__(self, data_dir, enable_web_search, enable_triple_line, batch_size, dim)` 
    - `def bind_trainer(self, trainer)` — 绑定 PhysicalDataTrainer 实例
    - `def run_step(self)` — 执行单步双线验证训练
    - `def run_training(self, max_steps)` — 执行多步双线验证训练
    - `def _build_line1(self, sensory, items)` 
    - `def _line1_quality(self, features)` 
    - `def _extract_concepts(items)` 
    - `def _run_triple_check(self, line1, line2)` 
    - `def _aggregate_features(features)` 
    - `def _save_report(self, report)` 
  - `def _cos_sim(a, b)` 
  - `def _pad_to_dim(arr, dim)` 
  - `def create_dual_line_orchestrator(enable_web, enable_triple, data_dir)` 
  - `def run_dual_line_training(max_steps, enable_web, enable_triple)` 
  - `def get_dual_line_verification_orchestrator()` 

## `manager_handler`  [manager, ⚠孤立, 363行]
- 物理位置: `systems/tiandao/L5_2_services/parameter/pass/manager_handler.py`
- 完整模块路径: `systems.tiandao.L5_2_services.parameter.pass.manager_handler`
- 说明: 参数传递管理器 - 处理器相关
  - **class ParameterPassHandlerMixin(BaseModule)** — 参数处理器混合类
    - `def get_frontend_endpoint(self, name)` — 获取前端 API 端点配置
    - `def validate_frontend(self, endpoint_name, params)` — 验证并规范化前端 API 输入参数
    - `def build_frontend_response(self, endpoint_name, data, error)` — 构建标准前端 API 响应
    - `def get_frontend_api_spec(self)` — 获取所有前端 API 的完整规格（供前端动态生成请求）
    - `def get_backend_endpoint(self, name)` — 获取后台路由配置
    - `def transform_to_backend(self, backend_name, frontend_params)` — 将前端参数转换为后台/模型期望的输入格式
    - `def route_backend(self, backend_name, params)` — 调用后台处理器（基于配置中的 routing 字段）
    - `def get_system_module(self, name)` — 获取系统模块配置
    - `def validate_system_params(self, module_name, section, params)` — 验证系统模块参数
    - `def get_validation_rule(self, rule_name)` — 获取验证规则
    - `def apply_validation_rule(self, rule_name, value)` — 应用验证规则
    - `def get_frontend_component_config(self, component)` — 获取前端组件配置
    - ... 另 2 个方法

## `orchestrator`  [orchestrator, ⚠孤立, 340行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/tiandao/stc/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.tiandao.stc.orchestrator`
  - **class BuildStage(Enum)** — 
  - **class STCBlueprint** — 
    - `def to_dict(self)` 
  - **class TiandaoSTCOrchestrator(BaseModule)** — Tiandao STC — Warhammer 40K STC 三位一体映射
    - `def __init__(self, pipeline)` 
    - `def attach_pipeline(self, pipeline)` 
    - `def submit_build_request(self, task, domain, constraints)` 
    - `def _get_cognitive_signal(self)` 
    - `def _query_game_theory(self)` 
    - `def _query_template_library(self, task)` 
    - `def _generate_dna(self, arch_type, task)` 
    - `def _generate_patches(self, signal)` 
    - `def _hatch_from_dna(self, dna, patches)` 
    - `def _get_imprint_hash(self)` 
    - `def _run_quality_gates(self, dna, hatched, signal)` 
    - `def _infer_component_deps(self, arch_type, hatched)` 
    - ... 另 3 个方法

## `orchestrator`  [orchestrator, ⚠孤立, 340行]
- 物理位置: `systems/tiandao/L5_2_services/tiandao/stc/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.tiandao.stc.orchestrator`
  - **class BuildStage(Enum)** — 
  - **class STCBlueprint** — 
    - `def to_dict(self)` 
  - **class TiandaoSTCOrchestrator(BaseModule)** — Tiandao STC — Warhammer 40K STC 三位一体映射
    - `def __init__(self, pipeline)` 
    - `def attach_pipeline(self, pipeline)` 
    - `def submit_build_request(self, task, domain, constraints)` 
    - `def _get_cognitive_signal(self)` 
    - `def _query_game_theory(self)` 
    - `def _query_template_library(self, task)` 
    - `def _generate_dna(self, arch_type, task)` 
    - `def _generate_patches(self, signal)` 
    - `def _hatch_from_dna(self, dna, patches)` 
    - `def _get_imprint_hash(self)` 
    - `def _run_quality_gates(self, dna, hatched, signal)` 
    - `def _infer_component_deps(self, arch_type, hatched)` 
    - ... 另 3 个方法

## `bridge`  [bridge, ⚠孤立, 340行]
- 物理位置: `systems/tiandao/L5_2_services/tianlao/dream/bridge.py`
- 完整模块路径: `systems.tiandao.L5_2_services.tianlao.dream.bridge`
  - **class DreamScheduleEntry** — 
    - `def is_due(self, now)` 
    - `def advance(self, interval_seconds)` 
  - **class DreamVisualLog** — 
    - `def to_markdown(self)` 
  - **class TianlaoDreamBridge(BaseModule)** — 
    - `def __init__(self, consolidation_pipeline, anchoring_system, creativity_booster, diary_generator, output_dir, sleep_interval_seconds)` 
    - `def _lazy_init(self, dep)` 
    - `def is_sleep_time(self)` 
    - `def run_nightly_cycle(self, tianlao_experiences, recall_entries, force)` 
    - `def _collect_recent_experiences(self)` 
    - `def _extract_tags_from_tianlao(self, experiences)` 
    - `def _compose_dream_narrative(self, consolidation)` 
    - `def _log_visual(self, phase, content_type, summary_text, content, tags, emotion, severity)` 
    - `def _write_sleep_report(self, consolidation, novelty_guidance, noise_count, had_nightmare)` 
    - `def get_visual_log(self, n_entries)` 
    - `def get_statistics(self)` 

## `endpoint_registry`  [registry, ⚠孤立, 321行]
- 物理位置: `systems/tiandao/L5_2_services/api_registry/registry/endpoint_registry.py`
- 完整模块路径: `systems.tiandao.L5_2_services.api_registry.registry.endpoint_registry`
- 说明: APIRegistry — 统一 API 端点注册表
  - **class EndpointEntry** — 
  - **class APIRegistry(BaseModule)** — 
    - `def __init__(self, config_path)` 
    - `def load(self)` 
    - `def register(self, path, methods, handler, description, group, auth, enabled, config)` 
    - `def unregister(self, path, method)` 
    - `def get_endpoint(self, path, method)` 
    - `def list_endpoints(self, group)` 
    - `def get_status(self)` 
    - `def build_flask_routes(self, app, loop, kg_ref, override_handlers)` — 从注册表自动注册所有已启用端点到 Flask app
    - `def _default_handlers(self, loop, kg_ref)` 
  - `def _need_request(f)` — 装饰器: 标记处理器需要 Flask request 对象
  - `def _json_resp(data, status)` 
  - `def _health_handler(reg)` 
  - `def _metrics_handler(loop)` 
  - `def _perceive_handler(loop)` 
  - `def _perceive_status_handler(loop)` 
  - `def _learn_handler(loop)` 
  - `def _export_handler(loop)` 
  - `def _kg_pending_handler(loop)` 
  - `def _kg_confirm_handler(loop)` 

## `config_loader`  [loader, ⚠孤立, 273行]
- 物理位置: `systems/tiandao/L5_2_services/module_registry/config_loader.py`
- 完整模块路径: `systems.tiandao.L5_2_services.module_registry.config_loader`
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

## `manager`  [manager, ⚠孤立, 266行]
- 物理位置: `systems/tiandao/L5_0_core/permissions/user/manager.py`
- 完整模块路径: `systems.tiandao.L5_0_core.permissions.user.manager`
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

## `config_integrator`  [integration, ⚠孤立, 264行]
- 物理位置: `systems/tiandao/L5_2_services/loader/config_integrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.loader.config_integrator`
- 说明: 配置集成器 — 将三套配置文件真正联动起来
  - **class ConfigIntegrator(BaseModule)** — 三配置文件集成器:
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

## `orchestrator`  [orchestrator, ⚠孤立, 262行]
- 物理位置: `systems/tiandao/L5_2_services/feature_assembler/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.feature_assembler.orchestrator`
- 说明: SkillOrchestrator - 技能编排器实现
  - **class OrchestrationInstance** — 一次编排实例 - 已构建好的可执行编排
    - `def describe(self)` — 生成人类可读的编排说明
  - **class SkillOrchestrator(BaseSkillOrchestrator)** — 技能编排器 - 配置驱动的 Skill/Feature 协同调度
    - `def __init__(self, config_path, feature_assembler, distiller)` 
    - `def _default_config_path()` 
    - `def _load_config(self)` 
    - `def reload_config(self)` — 重新加载配置并清空缓存
    - `def list_orchestrations(self)` 
    - `def get_orchestration_info(self, name)` 
    - `def has_orchestration(self, name)` 
    - `def _build_orchestration(self, name)` 
    - `def orchestrate(self, name, input_data)` — 执行一次编排
    - `def _run_pipeline_with_feedback(self, instance, input_data)` — 管道+反馈：按 feature_slots 顺序执行，置信度不足时回溯
    - `def _run_parallel_voting(self, instance, input_data)` — 并行投票：所有 feature 并行执行，对结果投票/聚合
    - `def _run_hierarchical(self, instance, input_data)` — 层级协作：按 role 字段分层级，从底层到高层
    - ... 另 7 个方法

## `pipeline`  [pipeline, ⚠孤立, 257行]
- 物理位置: `systems/tiandao/L5_0_core/annotation/pipeline.py`
- 完整模块路径: `systems.tiandao.L5_0_core.annotation.pipeline`
- 说明: 标注引擎流水线 — PointToLineSequencer 与 LineToNetInducer
  - **class PointToLineSequencer** — 以点成线 — 时序关联 + 轨迹追踪 + 因果序列抽取
    - `def __init__(self, iou_threshold, max_gap_frames)` 
    - `def _next_id(self)` 
    - `def process_frame(self, detections, frame_time, frame_id)` 
    - `def _match_point_to_track(self, point, last_point_id)` 
    - `def _extract_spatial_relations(self, detections, frame_time)` 
    - `def _infer_spatial(self, bbox_a, bbox_b)` 
    - `def _iou(self, a, b)` 
    - `def _get_point_time(self, point_id)` 
    - `def flush_all_tracks(self)` 
    - `def get_active_count(self)` 
  - **class LineToNetInducer** — 以线成网 — 序列→模式→三元组归纳 + KG自动注入
    - `def __init__(self, min_occurrence, min_confidence)` 
    - `def _next_id(self)` 
    - `def _ensure_kg_builder(self)` 
    - `def _ensure_kg(self)` 
    - `def consume_lines(self, lines, store)` 
    - `def consume_text_description(self, text, store)` 
    - `def _extract_simple_triples(self, text)` 
    - `def _inject_to_kg(self, s, r, o, confidence)` 
    - `def get_pattern_statistics(self)` 
    - `def reset_patterns(self)` 

## `pipeline`  [pipeline, ⚠孤立, 253行]
- 物理位置: `systems/tiandao/L5_2_services/trunk/pipeline.py`
- 完整模块路径: `systems.tiandao.L5_2_services.trunk.pipeline`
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

## `orchestrator`  [orchestrator, ⚠孤立, 241行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/runtime/merge/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.runtime.merge.orchestrator`
- 说明: RuntimeMergeOrchestrator — 运行时参数合并协调器 v1.0
  - **class MergeStrategy(Enum)** — 
  - **class MergeEvent** — 
    - `def to_dict(self)` 
  - **class MergeConfig** — 
  - **class RuntimeMergeOrchestrator(BaseModule)** — 运行时参数合并协调器
    - `def __init__(self, config_path)` 
    - `def register_weights(self, module_id, weights, importance)` 
    - `def set_strategy(self, module_id, strategy, alpha, divergence_threshold)` 
    - `def get_divergence(self, source, target)` 
    - `def merge(self, source_id, target_id, strategy, alpha)` 
    - `def _ema_merge(self, src, tgt, alpha)` 
    - `def _ewc_merge(self, src, tgt, importance, alpha)` 
    - `def _delta_merge(self, src, tgt)` 
    - `def _highway_merge(self, src, tgt, alpha)` 
    - `def _kl_merge(self, src, tgt, alpha)` 
    - `def _adaptive_merge(self, src, tgt)` 
    - `def _soup_merge(self, source_id, target_id, initial_merged, n_samples)` 
    - ... 另 3 个方法
  - `def get_merge_orchestrator()` 

## `orchestrator`  [orchestrator, ⚠孤立, 241行]
- 物理位置: `systems/tiandao/L5_2_services/runtime/merge/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.runtime.merge.orchestrator`
- 说明: RuntimeMergeOrchestrator — 运行时参数合并协调器 v1.0
  - **class MergeStrategy(Enum)** — 
  - **class MergeEvent** — 
    - `def to_dict(self)` 
  - **class MergeConfig** — 
  - **class RuntimeMergeOrchestrator(BaseModule)** — 运行时参数合并协调器
    - `def __init__(self, config_path)` 
    - `def register_weights(self, module_id, weights, importance)` 
    - `def set_strategy(self, module_id, strategy, alpha, divergence_threshold)` 
    - `def get_divergence(self, source, target)` 
    - `def merge(self, source_id, target_id, strategy, alpha)` 
    - `def _ema_merge(self, src, tgt, alpha)` 
    - `def _ewc_merge(self, src, tgt, importance, alpha)` 
    - `def _delta_merge(self, src, tgt)` 
    - `def _highway_merge(self, src, tgt, alpha)` 
    - `def _kl_merge(self, src, tgt, alpha)` 
    - `def _adaptive_merge(self, src, tgt)` 
    - `def _soup_merge(self, source_id, target_id, initial_merged, n_samples)` 
    - ... 另 3 个方法
  - `def get_merge_orchestrator()` 

## `orchestrator`  [orchestrator, ⚠孤立, 240行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/tianbing/vm/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.tianbing.vm.orchestrator`
  - **class TianbingNode** — 
    - `def is_alive(self, max_idle_ms)` 
  - **class TianbingTaskResult** — 
  - **class TianbingVMOrchestrator(BaseModule)** — 
    - `def __init__(self, smolvm_adapter, max_nodes, default_role)` 
    - `def provision_node(self, role, node_id, image, gpu, net)` 
    - `def dispatch_task(self, node_id, command, task_id, callback)` 
    - `def broadcast_task(self, command, roles, task_id_prefix)` 
    - `def scale_nodes(self, role, count)` 
    - `def pack_node_as_artifact(self, node_id)` 
    - `def generate_deployment_manifest(self)` 
    - `def get_statistics(self)` 

## `orchestrator`  [orchestrator, ⚠孤立, 239行]
- 物理位置: `systems/tiandao/L5_2_services/tianbing/vm/orchestrator.py`
- 完整模块路径: `systems.tiandao.L5_2_services.tianbing.vm.orchestrator`
  - **class TianbingNode** — 
    - `def is_alive(self, max_idle_ms)` 
  - **class TianbingTaskResult** — 
  - **class TianbingVMOrchestrator(BaseModule)** — 
    - `def __init__(self, smolvm_adapter, max_nodes, default_role)` 
    - `def provision_node(self, role, node_id, image, gpu, net)` 
    - `def dispatch_task(self, node_id, command, task_id, callback)` 
    - `def broadcast_task(self, command, roles, task_id_prefix)` 
    - `def scale_nodes(self, role, count)` 
    - `def pack_node_as_artifact(self, node_id)` 
    - `def generate_deployment_manifest(self)` 
    - `def get_statistics(self)` 

## `fusion`  [fusion, ⚠孤立, 237行]
- 物理位置: `systems/tiandao/L5_2_services/neuro/visual/fusion.py`
- 完整模块路径: `systems.tiandao.L5_2_services.neuro.visual.fusion`
- 说明: 脑电-视觉跨模态融合引擎
  - **class VisualEncoder(BaseModule)** — 视觉编码模块 - 从视频帧提取多尺度特征
    - `def __init__(self)` 
    - `def _lazy_init(self)` 
    - `def encode(self, frame)` 
  - **class EEGProcessor(BaseModule)** — 脑电信号处理模块 - 提取频段功率和行波特征
    - `def __init__(self, n_electrodes)` 
    - `def _lazy_init(self)` 
    - `def process(self, eeg_signal, action_phase)` 
  - **class CrossModalFuser(BaseModule)** — 跨模态融合模块 - 脑电+视觉特征融合
    - `def __init__(self, config)` 
    - `def fuse(self, visual, eeg)` 
  - **class NeuroVisualFusionEngine(BaseModule)** — 脑电-视觉跨模态融合引擎
    - `def __init__(self, config)` 
    - `def process(self, frame, eeg_signal, action_phase)` 
    - `def _early_fusion(self, visual, eeg)` 
    - `def _late_fusion(self, visual, eeg)` 
    - `def _hybrid_fusion(self, visual, eeg)` 
    - `def modulate_visual_attention(self, features, eeg_state)` — 用脑电信号调制视觉注意力权重
    - `def get_fusion_statistics(self)` 
  - `def get_neuro_visual_fusion(config)` 

## `loader`  [loader, ⚠孤立, 232行]
- 物理位置: `systems/tiandao/L5_2_services/unified/pipeline/loader.py`
- 完整模块路径: `systems.tiandao.L5_2_services.unified.pipeline.loader`
- 说明: UnifiedPipelineConfigLoader — 统一管道配置加载器 v1.0
  - **class UnifiedPipelineConfigLoader(BaseModule)** — 统一管道配置加载器 — 单一入口加载三个配置文件。
    - `def get_instance(cls, configs)` 
    - `def reset_instance(cls)` 
    - `def __init__(self, configs)` 
    - `def _find_project_root()` — 从当前文件向上查找项目根目录 (含 configs/ 目录)。
    - `def _resolve_path(self, config_key)` — 解析配置文件绝对路径。
    - `def _load_yaml(self, config_key)` — 加载并缓存 YAML 配置。
    - `def load_architecture(self)` — 加载 layer5_engines.yaml — 8 层 121 个模块定义。
    - `def load_pipelines(self)` — 加载 layer5_engines.yaml — 7 条运行时管道 + end_to_end_training。
    - `def load_trunk(self)` — 加载 trunk_pipeline.yaml — 主干训练桥。
    - `def load_all(self)` — 加载全部三个配置，返回统一配置字典。
    - `def get_architecture_summary(self)` — 返回架构概览摘要。
    - `def get_pipeline_summary(self)` — 返回管道概览摘要。
    - ... 另 2 个方法
  - `def get_unified_loader()` — 获取 UnifiedPipelineConfigLoader 单例。
  - `def get_architecture_summary()` — 便捷函数：获取架构概览。
  - `def get_pipeline_summary()` — 便捷函数：获取管道概览。

## `interface_registry`  [registry, ⚠孤立, 231行]
- 物理位置: `systems/tiandao/L5_2_services/loader/interface_registry.py`
- 完整模块路径: `systems.tiandao.L5_2_services.loader.interface_registry`
- 说明: InterfaceRegistry — 统一接口注册管理器 v1.0
  - **class InterfaceRegistry(BaseModule)** — 统一接口注册管理器。
    - `def __init__(self, config_path)` 
    - `def _load(self)` — 从 YAML 文件加载接口注册表。
    - `def resolve_alias(self, name)` — 将历史别名解析为规范名。
    - `def is_canonical(self, name)` — 判断 name 是否为规范名（而非别名）。
    - `def is_registered(self, name)` — 判断 name 是否已注册（规范名或别名）。
    - `def get_spec(self, canonical_name)` — 获取某个规范接口的完整规格说明。
    - `def get_aliases(self, canonical_name)` — 获取某个规范接口的所有历史别名。
    - `def get_canonical_method(self, module_name, canonical_name)` — 获取某个模块实现某个规范接口时的实际方法名。
    - `def list_canonical(self)` — 列出所有规范接口名。
    - `def list_aliases(self)` — 列出所有历史别名。
    - `def list_by_category(self, category)` — 列出某个类别下的所有规范接口。
    - `def list_categories(self)` — 列出所有接口类别。
    - ... 另 6 个方法
  - `def get_registry()` — 获取 InterfaceRegistry 全局单例。

## `detector_adapter`  [adapter, ⚠孤立, 230行]
- 物理位置: `systems/tiandao/L5_2_services/strip/rcnn/detector_adapter.py`
- 完整模块路径: `systems.tiandao.L5_2_services.strip.rcnn.detector_adapter`
  - **class OrientedDetectionBox** — 
    - `def area(self)` 
    - `def is_elongated(self)` 
    - `def cx(self)` 
    - `def cy(self)` 
    - `def to_dict(self)` 
  - **class DetectionResult** — 
    - `def to_dict(self)` 
  - **class StripRCNDetectorAdapter(BaseModule)** — 
    - `def __init__(self, strip_conv_layer, spatialclaw_kernel, backbone, in_channels, n_classes, confidence_threshold, nms_iou_threshold, use_decoupled_head)` 
    - `def detect(self, image, result_id)` 
    - `def _oriented_nms(self, boxes)` 
    - `def _compute_oriented_iou(self, a, b)` 
    - `def evaluate_on_benchmark(self, benchmark, variant)` 
    - `def _get_benchmark_rankings(self)` 
    - `def get_aspect_ratio_distribution(self)` 
    - `def get_statistics(self)` 

## `chain_pipeline`  [pipeline, 🔗被引用x1, 203行]
- 物理位置: `systems/tiandao/L5_0_core/vision/yolo/chain_pipeline.py`
- 完整模块路径: `systems.tiandao.L5_0_core.vision.yolo.chain_pipeline`
- 说明: YOLO视觉检测链 - 流水线组件
  - **class YOLOVisionRenderer(BaseModule)** — 视觉渲染器 — 将检测结果绘制到帧上
    - `def __init__(self, bbox_color, thickness, font_scale, show_confidence, max_detections)` 
    - `def render(self, image, detections)` 
    - `def render_centers(self, image, detections)` 
  - **class CognitiveVisionBridge(BaseModule)** — 认知视觉桥 — 将YOLO检测结果映射为认知矩阵可消费的状态
    - `def __init__(self, history_size)` 
    - `def to_cognitive(self, detections, frame_timestamp)` 
    - `def get_attention_mode(self)` 
    - `def get_category_trend(self, label, n)` 
    - `def get_statistics(self)` 
  - **class YOLOVisionChain(BaseModule)** — YOLO视觉检测链 — 检测→渲染→认知 一键管道
    - `def __init__(self, model_path, confidence_thresh, nms_thresh, input_size, device, render, auto_weights)` 
    - `def _try_auto_weights(self)` 
    - `def detect(self, image)` 
    - `def _detect_yolo(self, image)` 
    - `def detect_to_dict(self, image)` 
    - `def process_frame(self, image)` 
    - `def to_cognitive(self, detections)` 
    - `def get_statistics(self)` 
  - `def create_yolo_chain(model_path, confidence, nms, render)` 

## `gate`  [gate, ⚠孤立, 197行]
- 物理位置: `systems/tiandao/L5_2_services/multimodal/fusion/gate.py`
- 完整模块路径: `systems.tiandao.L5_2_services.multimodal.fusion.gate`
- 说明: 多模态注意力门控融合 — 替代硬编码 5 通道 Z-score 拼接
  - **class ChannelQuality** — 
  - **class MultimodalFusionGate(BaseModule)** — 可学习多模态注意力门控融合
    - `def __init__(self, num_channels, dim_per_channel, output_dim)` 
    - `def set_channels(self, names)` — 设置通道名称（首次使用前调用）
    - `def forward(self, channels)` — 前向融合 — 注意力门控 + 质量评估
    - `def _compute_attention_weights(self, input_stack)` — 计算每个通道的注意力权重
    - `def _estimate_snr(self, feat, name)` — 估计信号质量 (近似的 SNR)
    - `def get_channel_mask(self)` — 获取哪些通道是活跃的
    - `def get_weights(self)` 
    - `def get_statistics(self)` 

## `fusion`  [fusion, ⚠孤立, 191行]
- 物理位置: `systems/tiandao/L5_2_services/chinese/semantic/fusion.py`
- 完整模块路径: `systems.tiandao.L5_2_services.chinese.semantic.fusion`
- 说明: 中文多模态语义融合 — 顶层编排: 音+形+意+象→融合波值+概念收敛验证
  - **class MultimodalConceptResult** — 四模态融合后的完整概念表示
    - `def to_dict(self)` 
  - **class ChineseSemanticFusion(BaseModule)** — 中文多模态语义融合 — 顶层编排: 音+形+意+象→融合波值+概念收敛验证。
    - `def __init__(self, registry, tracker)` 
    - `def fuse(self, pinyin, text, concept_id)` 
    - `def encode_all_modalities(self, object_name, concept_id, tone_map)` 
    - `def _infer_tones(chars)` 
    - `def _char_to_pinyin(ch)` 
    - `def export_state(self)` 

## `bridge_learner`  [bridge, ⚠孤立, 168行]
- 物理位置: `systems/tiandao/L5_2_services/concept_label/bridge_learner.py`
- 完整模块路径: `systems.tiandao.L5_2_services.concept_label.bridge_learner`
- 说明: 概念标签桥接 — 中文标签学习器子模块
  - **class ChineseLabelLearner(ConceptLabelBase)** — 中文标签交互学习器 — 通过少样本交互建立中文标签→概念映射。
    - `def __init__(self, registry)` 
    - `def teach(self, concept_id, label, lang, source)` — 直接教学 — 明确告知系统: 这个标签对应那个概念。
    - `def teach_with_attributes(self, concept_id, label, attributes, lang)` — 教学的同时注入概念属性 (如颜色/形状)
    - `def teach_aliases(self, concept_id, aliases, lang)` — 教学同义词/别名
    - `def guess_and_confirm(self, text, lang)` — 交互确认模式 — 系统猜测文本中的概念, 返回结果供用户确认。
    - `def confirm(self, concept_id, label, accept, lang)` — 用户确认/拒绝系统的猜测
    - `def preload_basic_vocabulary(self)` — 批量预载基础中文词表 — 快速启动中文支持。
    - `def learning_progress(self)` — 报告学习进度
    - `def get_stats(self)` 

## `bridge_registry`  [bridge, ⚠孤立, 168行]
- 物理位置: `systems/tiandao/L5_2_services/concept_label/bridge_registry.py`
- 完整模块路径: `systems.tiandao.L5_2_services.concept_label.bridge_registry`
- 说明: 概念标签桥接 — 注册表核心逻辑子模块
  - **class ConceptLabelRegistry(ConceptLabelBase)** — 多语种概念标签注册表 — 概念与语言标签之间的双向映射。
    - `def __init__(self)` 
    - `def register(self, concept_id, label, lang, is_alias, category, confidence, attributes)` — 注册一个语言标签到概念。
    - `def lookup(self, label, lang)` — 查找标签对应的概念ID。
    - `def get_concept(self, concept_id)` 
    - `def get_labels(self, concept_id, lang)` — 获取概念在指定语言中的所有标签
    - `def get_primary_label(self, concept_id, lang)` 
    - `def has_language_support(self, concept_id, lang)` 
    - `def fuzzy_lookup(self, text, lang)` — 模糊查找 — 在标签中查找包含关键词的概念。
    - `def list_concepts(self, lang)` 
    - `def concept_count(self)` 
    - `def labels_count(self, lang)` 
    - `def summary(self)` 

## `manager`  [manager, ⚠孤立, 167行]
- 物理位置: `systems/tiandao/L5_2_services/deployment/tier/manager.py`
- 完整模块路径: `systems.tiandao.L5_2_services.deployment.tier.manager`
- 说明: 跨尺度部署优化 — 管理器
  - **class CrossDeviceBridge(BaseModule)** — 跨设备桥接 — 主控芯片(Micro) ↔ 协处理器(PC/Server) 的 JSON-over-file 通信
    - `def __init__(self, mode, shared_dir, timeout, poll_interval)` 
    - `def _new_msg_id(self)` 
    - `def _msg_path(self, msg_id)` 
    - `def _write_msg(self, msg_type, payload)` 
    - `def _read_msg(self, msg_id)` 
    - `def _clean_msg(self, msg_id)` 
    - `def send_query(self, query, facts, cognitive_state)` 
    - `def send_result(self, query_msg_id, result_text, metadata)` 
    - `def send_heartbeat(self)` 
    - `def send_sync_time(self, know_time, pub_time, learn_time)` 
    - `def wait_result(self, query_msg_id, timeout)` 
    - `def start_listening(self, handler)` 
    - ... 另 4 个方法
  - **class DeploymentOrchestrator(BaseModule)** — 一键部署编排器 — 硬件检测→选层→构建内核→启动桥接
    - `def __init__(self)` 
    - `def deploy(self, enable_bridge)` 
    - `def get_statistics(self)` 
  - `def auto_deploy(enable_bridge)` — 一键自动部署

## `exporter`  [exporter, ⚠孤立, 163行]
- 物理位置: `systems/tiandao/L5_2_services/weight/exporter.py`
- 完整模块路径: `systems.tiandao.L5_2_services.weight.exporter`
- 说明: 权重导出器 — 从 UnifiedSingularTrainer 中提取的权重管理职责
  - **class WeightExporter(BaseModule)** — 权重导出器 — 管理模型权重的导出、保存与加载
    - `def __init__(self, device)` 
    - `def export_npy_weights(self, model, epoch, step, history)` — 导出模型权重为 NPY 格式，附带 manifest.json
    - `def save_checkpoint(self, path, model, reconstruction_head, optimizer_manager, history, token_freq)` — 保存完整训练检查点
    - `def load_checkpoint(self, path, model, reconstruction_head, optimizer_manager, history, token_freq)` — 加载训练检查点，自动处理兼容性问题
    - `def _epoch_result_from_checkpoint(raw)` — 从检查点字典构造 EpochResult
    - `def _compatible_state_dict(ckpt_sd, target_sd)` — 过滤检查点中与目标形状不匹配的张量
    - `def get_embedding_matrix(model)` — 获取嵌入层权重矩阵（numpy 格式）

## `meme_bridge`  [bridge, ⚠孤立, 162行]
- 物理位置: `systems/tiandao/L5_2_services/consciousness/meme_bridge.py`
- 完整模块路径: `systems.tiandao.L5_2_services.consciousness.meme_bridge`
- 说明: ConsciousnessMemeBridge — 模因↔意识态 直连桥接 (修正设计)
  - **class ConsciousnessMeme(BaseModule)** — 直连 Hilbert 态的模因 — 不再是工具，而是训练调制器
    - `def __init__(self, name, dimension, strategy_vector)` 
    - `def _normalize(self)` 
    - `def fitness(self)` — 适应度 = 成功率 (目标 self_p 区间 [0.3, 0.7])
    - `def mutate(self, rate)` — 模因变异 — 微调策略向量
  - **class ConsciousnessMemePool(BaseModule)** — Hilbert 态直连模因池
    - `def __init__(self, max_memes, target_self_p_range)` 
    - `def _seed(self)` 
    - `def select_active(self, n)` — 选择活跃模因 — 按适应度 + 传播力排序
    - `def record_outcome(self, meme, self_p_delta)` — 记录模因效果
    - `def inject_to_hilbert(self, H)` — 将活跃模因策略注入 Hilbert 态。
  - **class ConsciousnessMemeOrchestrator(BaseModule)** — 模因↔意识 编排器 — 替代原有 MemeEngine 的集成方式
    - `def __init__(self, dim)` 
    - `def cycle(self, H, self_p_delta, external_signals)` — 每个 train_step 后运行一次。
    - `def _evolve(self)` — 模因种群演化 — 选择 + 变异 + 淘汰
    - `def get_status(self)` 
  - `def get_consciousness_meme_orch()` 

## `bridge`  [bridge, ⚠孤立, 161行]
- 物理位置: `systems/tiandao/L5_2_services/orchestrators/federated/orchestrator/bridge.py`
- 完整模块路径: `systems.tiandao.L5_2_services.orchestrators.federated.orchestrator.bridge`
- 说明: 联邦学习 → 统一编制器桥接 — 将手机端联邦梯度回馈到主训练管道
  - **class FederatedGradient** — 
  - **class AggregationReport** — 
  - **class FederatedOrchestratorBridge(BaseModule)** — 联邦学习与统一编制器的桥梁
    - `def __init__(self, orchestrator, min_clients, clip_threshold, privacy_epsilon)` 
    - `def attach_orchestrator(self, orch)` 
    - `def submit(self, client_id, gradients, metrics)` — 手机端提交梯度到服务器
    - `def _clip_gradients(self, grads)` 
    - `def _add_privacy_noise(self, grads)` 
    - `def _aggregate_and_inject(self)` — 安全聚合梯度并注入编制器
    - `def _inject_into_orchestrator(self, merged)` — 将聚合梯度注入到编制器的optimizer中
    - `def _save_gradients_to_disk(self, merged)` 
    - `def get_history(self, limit)` 
    - `def load_saved_gradients(self)` — 加载磁盘上保存的梯度 (编制器可用后调用)
  - `def _get_federated_gradient_dir()` 
  - `def __getattr__(name)` 

## `preloader`  [loader, ⚠孤立, 157行]
- 物理位置: `systems/tiandao/L5_0_core/memory/ops/preloader.py`
- 完整模块路径: `systems.tiandao.L5_0_core.memory.ops.preloader`
- 说明: 记忆预加载器 — 启动时从磁盘恢复认知状态
  - **class MemoryPreloadReport** — 
  - **class MemoryPreloader(BaseModule)** — 启动时按内→外顺序加载所有持久化记忆
    - `def __init__(self, project_root)` 
    - `def preload(self)` — 执行全部预加载，返回报告
    - `def _load_mem_files(self, report)` 
    - `def _extract_energy(content)` 
    - `def _load_knowledge_graph(self, report)` 
    - `def _load_cognitive_state(self, report)` 
    - `def _load_knowledge_db(self, report)` 
    - `def report(self)` 
  - `def preload_memories(project_root)` — 便捷入口: 启动前预加载所有记忆

## `bridges`  [bridge, ⚠孤立, 144行]
- 物理位置: `systems/tiandao/L5_2_services/pipeline/scheduler/bridges.py`
- 完整模块路径: `systems.tiandao.L5_2_services.pipeline.scheduler.bridges`
  - **class _ScreenCaptureBridge** — 
    - `def capture(self, ctx)` 
  - **class _KGAdapter** — 
    - `def __init__(self)` 
    - `def _get_kg(self)` 
    - `def save_snapshot(self, graph_update)` 
    - `def inject_knowledge(self, graph_update)` 
  - **class _CognitiveBridge** — 
    - `def __init__(self)` 
    - `def set_model(self, model)` 
    - `def extract_features(self, ctx)` 
    - `def detect_objects(self, ctx)` 
    - `def update_knowledge_graph(self, scene_objects)` 
    - `def process_frame(self, inputs)` 
    - `def learn_from_feedback(self, inputs)` 
  - **class _WorldModelBridge** — 
    - `def get_current_state(self, ctx)` 
    - `def simulate(self, current_state)` 
    - `def verify_prediction(self, inputs)` 
    - `def update(self, verification_result)` 
  - **class _TripleVerificationBridge** — 
    - `def receive_input(self, ctx)` 
    - `def verify(self, multimodal_input)` 
    - `def run_loop(self, verified_input)` 
    - `def process(self, verified_state)` 
  - **class _DataCollectorBridge** — 
    - `def collect(self, ctx)` 
    - `def ingest(self, behavior_batch)` 
    - `def notify_model_updated(self, learning_result)` 

## `runtime_adapter`  [adapter, ⚠孤立, 130行]
- 物理位置: `systems/tiandao/L5_2_services/opencli/runtime/runtime_adapter.py`
- 完整模块路径: `systems.tiandao.L5_2_services.opencli.runtime.runtime_adapter`
- 说明: OpenCLI Dual-Mode Adapter — YAML配置 + Python函数双模式
  - **class ModuleMode(str)** — 
  - **class ModuleDef** — OpenCLI CliCommand 等价 — 模块定义
  - **class DualModeAdapter(BaseModule)** — OpenCLI 双模式适配器 — YAML配置 + Python函数
    - `def __init__(self)` 
    - `def register(self, module)` — OpenCLI cli() — 注册模块定义
    - `def register_yaml(self, yaml_path)` — OpenCLI YAML 适配器 — 从文件注册
    - `def register_python(self, name, func, module_path, **kwargs)` — OpenCLI TS 适配器 — 注册Python函数模块
    - `def get(self, name)` 
    - `def list_by_category(self)` 
    - `def execute(self, name, **kwargs)` — OpenCLI executeCommand — 统一执行入口
    - `def _load_lazy(self, name)` — OpenCLI 延迟加载 — 首次执行时才import
    - `def _execute_yaml_pipeline(self, pipeline, **kwargs)` — OpenCLI 管道执行 — 声明式步骤链
    - `def _resolve_template(self, context, config)` — OpenCLI 模板替换 — ${{ args.limit }} 或 ${{ item.field }}
    - `def _eval_expr(self, expr, context)` — 评估上下文表达式
    - `def _execute_pipeline_step(self, step_name, context, config)` — 执行单个管道步骤
    - ... 另 1 个方法

## `bridge`  [bridge, ⚠孤立, 127行]
- 物理位置: `systems/tiandao/L5_2_services/perception/subscription/bridge.py`
- 完整模块路径: `systems.tiandao.L5_2_services.perception.subscription.bridge`
- 说明: PerceptionSubscriptionBridge — 将感知订阅管道接入启动流程
  - `def bootstrap_subscriptions(config_path)` — 启动感知订阅管道 — 应在 SystemOrchestrator core_init 后调用。
  - `def _count_channels(mgr)` — 统计配置中的通道数
  - `def get_subscription_status()` — 获取订阅管道运行状态
  - `def inject_to_hilbert(H, mgr)` — 将订阅管道的最新感知数据注入 Hilbert 意识态。

## `router`  [router, ⚠孤立, 121行]
- 物理位置: `systems/tiandao/L5_2_services/routers/search/intent/router.py`
- 完整模块路径: `systems.tiandao.L5_2_services.routers.search.intent.router`
- 说明: 智能意图路由器 — 对标 AnySearch 的 Smart Intent Routing
  - **class SearchDomain(Enum)** — 
  - **class IntentRouteResult** — 意图路由结果 — 对标 AnySearch 智能路由输出
    - `def to_dict(self)` 
  - **class SearchIntentRouter(BaseModule)** — 智能意图路由器 — 对标 AnySearch 的 Smart Intent Routing
    - `def __init__(self)` 
    - `def route(self, query)` — 路由查询到最佳领域
    - `def route_batch(self, queries)` 
    - `def get_domain_info(self, domain)` 
    - `def list_all_domains(self)` 
    - `def _keyword_scan(self, query)` — 关键词扫描 — TF 累加
    - `def get_statistics(self)` 

## `router`  [router, ⚠孤立, 121行]
- 物理位置: `systems/tiandao/L5_2_services/search/intent/router.py`
- 完整模块路径: `systems.tiandao.L5_2_services.search.intent.router`
- 说明: 智能意图路由器 — 对标 AnySearch 的 Smart Intent Routing
  - **class SearchDomain(Enum)** — 
  - **class IntentRouteResult** — 意图路由结果 — 对标 AnySearch 智能路由输出
    - `def to_dict(self)` 
  - **class SearchIntentRouter(BaseModule)** — 智能意图路由器 — 对标 AnySearch 的 Smart Intent Routing
    - `def __init__(self)` 
    - `def route(self, query)` — 路由查询到最佳领域
    - `def route_batch(self, queries)` 
    - `def get_domain_info(self, domain)` 
    - `def list_all_domains(self)` 
    - `def _keyword_scan(self, query)` — 关键词扫描 — TF 累加
    - `def get_statistics(self)` 

## `pipeline`  [pipeline, ⚠孤立, 115行]
- 物理位置: `systems/tiandao/L5_2_services/api_registry/utils/pipeline.py`
- 完整模块路径: `systems.tiandao.L5_2_services.api_registry.utils.pipeline`
- 说明: API Registry 管线与全局函数
  - **class APIKnowledgePipeline(BaseModule)** — public-apis 完整数据管线 — 一步到位
    - `def __init__(self, readme_path)` 
    - `def _find_readme()` — 查找 public-apis README — 本地缓存 > GitHub下载
    - `def _download_readme(project_root)` — 从 GitHub 下载 public-apis README.md 并缓存
    - `def run(self, sample_size)` — 运行完整管线
    - `def _get_output_dir(self)` — 获取输出目录
    - `def stats(self)` 
  - `def get_api_kb()` — 获取API知识库 (惰性加载JSON缓存)
  - `def _find_registry_json()` 

## `system_manager`  [manager, ⚠孤立, 96行]
- 物理位置: `systems/tiandao/L5_1_system/system_manager.py`
- 完整模块路径: `systems.tiandao.L5_1_system.system_manager`
- 说明: SystemManager — 系统生命周期管理器
  - **class SystemState(Enum)** — 
  - **class SystemStatus** — 
  - **class SystemManager(BaseModule)** — 
    - `def __init__(self, project_root)` 
    - `def initialize(self, init_order)` 
    - `def _init_component(self, module_name)` 
    - `def register_init_hook(self, hook, priority)` 
    - `def register_shutdown_hook(self, hook)` 
    - `def register_component(self, name, instance)` 
    - `def get_component(self, name)` 
    - `def status(self)` 
    - `def _sigint_handler(self, signum, frame)` 
    - `def _sigterm_handler(self, signum, frame)` 
    - `def shutdown(self)` 
    - `def pause(self)` 
    - ... 另 2 个方法
  - `def create_system_manager(project_root, init_order)` 

## `integration`  [integration, ⚠孤立, 74行]
- 物理位置: `systems/tiandao/L5_2_services/api/kb/integration.py`
- 完整模块路径: `systems.tiandao.L5_2_services.api.kb.integration`
  - `def register_api_kb_tools()` 
  - `def upgrade_intent_router_for_api()` 
  - `def apply_all_api_kb_integrations()` 

## `kb_integration`  [integration, ⚠孤立, 74行]
- 物理位置: `systems/tiandao/L5_2_services/api_registry/knowledge/kb_integration.py`
- 完整模块路径: `systems.tiandao.L5_2_services.api_registry.knowledge.kb_integration`
  - `def register_api_kb_tools()` 
  - `def upgrade_intent_router_for_api()` 
  - `def apply_all_api_kb_integrations()` 

## `module_loader`  [loader, ⚠孤立, 74行]
- 物理位置: `systems/tiandao/L5_2_services/loader/module_loader.py`
- 完整模块路径: `systems.tiandao.L5_2_services.loader.module_loader`
- 说明: 配置驱动的模块加载器 — 从 module_integration.yaml 真实加载模块
  - **class ModuleLoader(BaseModule)** — 配置驱动的模块加载器
    - `def __init__(self)` 
    - `def load_config(self, config_path)` — 加载 YAML 配置文件
    - `def load_enabled_modules(self)` — 加载所有 enabled=True 的模块
    - `def _load_module(self, name, cfg)` 
    - `def get_load_report(self)` 
    - `def get_module(self, name)` 
    - `def unload_module(self, name)` 

## `bridge_pipeline`  [bridge, 🔗被引用x1, 68行]
- 物理位置: `systems/tiandao/L5_0_core/vision/cognitive/bridge_pipeline.py`
- 完整模块路径: `systems.tiandao.L5_0_core.vision.cognitive.bridge_pipeline`
- 说明: 视觉→认知脉冲桥 — 主管道
  - **class VisualToCognitiveBridge** — 视觉→认知脉冲桥 — 四层串联
    - `def __init__(self, entity_dim, time_steps, tau, pop_size, encoding)` 
    - `def pipe(self, detections)` 
    - `def process_multiple_frames(self, frames_detections)` 
    - `def get_statistics(self)` 
    - `def reset(self)` 
  - `def create_visual_cognitive_bridge(entity_dim, time_steps, tau, encoding)` 

## `llama_integration`  [integration, ⚠孤立, 68行]
- 物理位置: `systems/tiandao/L5_2_services/api/integration/llama_integration.py`
- 完整模块路径: `systems.tiandao.L5_2_services.api.integration.llama_integration`
  - `def register_graph_tools()` 
  - `def upgrade_intent_router_for_graph()` 
  - `def apply_all_llama_integrations()` 

## `config_loader`  [loader, ⚠孤立, 58行]
- 物理位置: `systems/tiandao/L5_1_system/initializer/config_loader.py`
- 完整模块路径: `systems.tiandao.L5_1_system.initializer.config_loader`
  - **class ConfigError(Exception)** — 配置错误
    - `def __str__(self)` 
  - **class ConfigLoader(BaseModule)** — 专门负责配置文件的加载和解析
    - `def __init__(self, config_path)` 
    - `def load_config(self)` — 加载并验证配置文件
    - `def get_module_configs(self)` — 获取所有模块配置
    - `def get_init_order(self)` — 获取初始化顺序
    - `def _read_yaml_file(self)` — 读取 YAML 文件
    - `def _validate_config_structure(self, config)` — 验证配置结构
    - `def clear_cache(self)` — 清除配置缓存
    - `def get_mount_config(self)` — 获取系统挂载配置
    - `def reload(self)` — 重新加载配置

## `integration`  [integration, ⚠孤立, 54行]
- 物理位置: `systems/tiandao/L5_2_services/opencli/integration.py`
- 完整模块路径: `systems.tiandao.L5_2_services.opencli.integration`
  - `def register_opencli_tools()` 
  - `def upgrade_intent_router_for_opencli()` 
  - `def apply_all_opencli_integrations()` 

## `service_registry`  [registry, ⚠孤立, 45行]
- 物理位置: `systems/tiandao/L5_2_services/registry/service_registry.py`
- 完整模块路径: `systems.tiandao.L5_2_services.registry.service_registry`
- 说明: 服务注册器 — runtime 层启动时注册所有服务到 foundation.service_locator
  - **class RuntimeServiceRegistry(BaseServiceRegistry)** — Runtime 层服务注册器
    - `def _get_providers(self)` 
    - `def _get_system_provider(self)` 
  - `def register_all_services()` 

## `loader`  [loader, ⚠孤立, 42行]
- 物理位置: `systems/tiandao/L5_0_core/kg/ops/loader.py`
- 完整模块路径: `systems.tiandao.L5_0_core.kg.ops.loader`
- 说明: 知识图谱批量加载器
  - `def load_from_file(filepath)` 
  - `def import_to_kg(kg, triples)` 
  - `def load_all(kg)` 

## `manager`  [manager, ⚠孤立, 33行]
- 物理位置: `systems/tiandao/L5_1_system/core/communication/manager.py`
- 完整模块路径: `systems.tiandao.L5_1_system.runtime.communication.manager`
- 说明: 通信管理器
  - **class ComponentType(Enum)** — 组件类型枚举
  - **class MessageType(Enum)** — 消息类型枚举
  - **class Message(BaseModule)** — 消息类
    - `def __init__(self, message_type, sender, receiver, content)` 
  - **class CommunicationManager(BaseModule)** — 通信管理器
    - `def __init__(self)` 
    - `async def send_message(self, message)` — 发送消息
    - `async def process_messages(self)` — 处理消息队列
    - `async def _deliver_message(self, message)` — 分发消息
    - `def subscribe(self, component_type, callback)` — 订阅消息
    - `def unsubscribe(self, component_type, callback)` — 取消订阅

## `lifecycle_manager`  [manager, ⚠孤立, 31行]
- 物理位置: `systems/tiandao/L5_1_system/initializer/lifecycle_manager.py`
- 完整模块路径: `systems.tiandao.L5_1_system.initializer.lifecycle_manager`
  - **class LifecycleManager(BaseModule)** — 专门管理对象生命周期
    - `def __init__(self, logger)` 
    - `def call_post_init(self, instance, method_name, args)` — 调用后初始化方法
    - `def register_instance(self, key, instance)` — 注册已初始化的实例
    - `def get_instance(self, key)` — 获取已注册的实例
    - `def cleanup(self)` — 清理资源
    - `def get_initialized_keys(self)` — 获取已初始化的键列表
    - `def has_instance(self, key)` — 检查实例是否已注册

## `L5_1_system_registry`  [registry, 🔗被引用x1, 15行]
- 物理位置: `systems/tiandao/L5_1_system_registry.py`
- 完整模块路径: `systems.tiandao.L5_1_system_registry`
- 说明: 系统注册表 - 全局单例注册中心（兼容存根）
  - `def get_system()` 
  - `def set_system(sys)` 
  - `def get_orchestrator()` 
  - `def set_orchestrator(orch)` 
  - `def get_stream_server()` 
  - `def set_stream_server(srv)` 
  - `def get_integration_orchestrator()` 
  - `def set_integration_orchestrator(orch)` 

## `config_manager`  [manager, ⚠孤立, 1行]
- 物理位置: `systems/tiandao/L5_1_system/config/centralized/config_manager.py`
- 完整模块路径: `systems.tiandao.L5_1_system.config.centralized.config_manager`
- 说明: 集中式配置管理器（占位实现）
  - **class CentralizedConfigManager(BaseModule)** — 集中式配置管理器（占位实现）
    - `def __init__(self)` 