# 逻辑清册 L4 层 (自动提取, 逻辑锚定物理位置)

> 由 scripts/extract_logic_inventory.py 生成 — 名字会变, 逻辑锚定在此

本层含真实逻辑连接文件: 160 个


## `bootstrap`  [bootstrap, ⚠孤立, 621行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/edge/bootstrap.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.edge.bootstrap`
- 说明: 天道 边缘节点引导代理 + 服务端编排器 v22.0
  - **class EdgeMessageType(BaseModule)** — 消息类型枚举
  - **class BootstrapAgent(BaseModule)** — 边缘节点上的引导代理 — 自检硬件 → 连服务器 → 采集+上传+执行
    - `def __init__(self, node_id, node_type, server_url)` 
    - `def _probe_hardware(self)` — 自检硬件 — 发现传感器和执行器
    - `def _connect(self)` — 建立 WebSocket 连接到服务器
    - `def _connect_http(self)` — HTTP后备: 用简单 TCP socket
    - `def _send(self, msg_type, payload)` 
    - `def _recv(self, timeout)` — 接收服务器消息
    - `def _collect_telemetry(self)` — 采集传感器遥测
    - `def _capture_visual(self)` — 采集一帧摄像头 → JPEG bytes
    - `def _execute_command(self, cmd)` — 执行服务器下发的控制指令
    - `def register(self)` — 向服务器注册
    - `def run(self)` — 主循环: 注册 → 遥测 → 视觉 → 指令 → 循环
    - `def cleanup(self)` 
  - **class EdgeNode** — 
  - **class EdgeOrchestrator(BaseModule)** — 服务端边缘管理器。
    - `def __init__(self, H, tokenizer, visual_encoder, world_model, host, port)` 
    - `def start(self)` — 启动 TCP 服务器 (兼容 websockets 客户端)
    - `def _accept_loop(self)` 
    - `def _handle_client(self, conn, addr)` 
    - `def _on_register(self, nid, payload, conn)` 
    - `def _on_telemetry(self, nid, payload)` 
    - `def _on_visual(self, nid, payload)` — 摄像头帧 → 缓存 + 可选视觉处理
    - `def _on_heartbeat(self, nid)` 
    - `def _on_compute_result(self, nid, payload)` 
    - `def _on_disconnect(self, nid)` 
    - `def _telemetry_loop(self)` — 每5秒检查节点健康 + Born注入
    - `def _inject_edge_telemetry(self, all_telem)` — 边缘节点遥测 → Hilbert意识注入
    - ... 另 5 个方法
  - `def pack_message(msg_type, node_id, payload, seq)` — 打包消息 → bytes
  - `def unpack_header(data)` — 解析4字节包头 → 正文长度
  - `def start_server(host, port, with_consciousness)` — 启动边缘编排服务器
  - `def main()` 

## `ppvctrl_bridge`  [bridge, ⚠孤立, 612行]
- 物理位置: `systems/tiandao/L4_1_models/multimodal/bridges/ppvctrl_bridge.py`
- 完整模块路径: `systems.tiandao.L4_1_models.multimodal.bridges.ppvctrl_bridge`
- 说明: PP-VCtrl 模型桥接器
  - **class ControlType(Enum)** — PP-VCtrl 控制类型
  - **class ControlSignal** — 控制信号数据
  - **class VCtrlConditionEncoder(BaseModule)** — VCtrl 条件编码器
    - `def __init__(self, in_channels, hidden_channels, num_res_blocks, control_types)` 
    - `def _init_weights(self)` — 初始化编码器权重（模拟 PP-VCtrl 设计）
    - `def _xavier_init(shape)` 
    - `def _spatial_pool(self, x, target_h, target_w)` — 空间池化到目标分辨率
    - `def encode(self, control_signal, target_shape)` — 编码控制信号为条件特征
    - `def _conv2d(x, kernel)` — 简单 2D 卷积（padding='same'）
  - **class CogVideoXTransformer3D(BaseModule)** — CogVideoX 3D Transformer 精简版
    - `def __init__(self, config_path)` 
    - `def _load_config(self, config_path)` 
    - `def _init_from_config(self)` 
    - `def get_architecture_summary(self)` — 获取架构摘要（提炼的核心参数）
  - **class VideoControlPipeline(BaseModule)** — 视频控制生成管道
    - `def __init__(self, model_dir, device)` 
    - `def _load_scheduler(self)` — 加载调度器配置
    - `def _init_noise_schedule(self)` — 初始化噪声调度（与 local_diffusion_engine 兼容）
    - `def extract_control_signal(self, video_frames, control_type, reference_frame)` — 从视频帧提取控制信号
    - `def _extract_canny_edges(self, frames)` — 提取 Canny 边缘（简化版）
    - `def _extract_motion_mask(self, frames)` — 提取运动蒙版（帧间差分）
    - `def _extract_pose_keypoints(self, frames)` — 提取姿态关键点（简化版 - 使用梯度方向模拟）
    - `def _extract_depth(self, frames)` — 深度估计（简化版 - 使用梯度幅度近似）
    - `def generate(self, control_signal, reference_image, num_inference_steps, guidance_scale, seed)` — 生成视频（控制引导）
    - `def _predict_noise(self, latents, condition, timestep, guidance_scale)` — 噪声预测（简化版 Transformer 推理）
    - `def _decode_latents(self, latents)` — 解码潜变量为视频帧（向量化实现）
    - `def _bilinear_upsample(img, target_h, target_w)` — 双线性上采样（向量化实现）
  - **class PPVCtrlTiandaoBridge(BaseModule)** — PP-VCtrl 到天道系统的集成桥接
    - `def __init__(self, model_dir, enable_cognitive_bridge)` 
    - `def process_cognitive_vision(self, video_input, control_type, consciousness_level)` — 认知视觉处理接口
    - `def connect_to_diffusion_engine(self)` — 连接到本地扩散引擎
    - `def connect_to_multimodal_system(self)` — 连接到多模态系统
    - `def get_cognitive_diffusion_interface(self)` — 获取认知扩散接口
  - `def load_ppvctrl_weights(model_dir)` — 加载 PP-VCtrl-5B 权重并转换为 NumPy 格式
  - `def get_model_info()` — 获取模型信息

## `orchestrator`  [orchestrator, ⚠孤立, 588行]
- 物理位置: `common/L4_1_models/snn/brain/fluid/orchestrator.py`
- 完整模块路径: `common.L4_1_models.snn.brain.fluid.orchestrator`
- 说明: 脑液架构编排器 — 认知矩阵·频率↔SNN编码↔液态神经网络↔SNN解码↔认知更新
  - **class BrainFluidTick** — 
    - `def to_dict(self)` 
  - **class FrequencyToCurrentEncoder(BaseModule)** — 频率→电流编码: 将认知矩阵的频率波动谱转换为 SNN 输入电流
    - `def __init__(self, entity_dim, gain, baseline)` 
    - `def encode(self, freq_spectrum)` 
    - `def encode_from_dict(self, freq_dict)` 
  - **class SNNEncoder(BaseModule)** — SNN编码器: 输入电流 → LIF神经元 → 脉冲序列
    - `def __init__(self, num_neurons, tau, threshold, dt, refractory_period, time_steps)` 
    - `def encode(self, input_current)` 
    - `def reset(self)` 
  - **class SNNDecoder(BaseModule)** — SNN解码器: 液态神经网络的状态 → 输入电流 → LIF → 发放率 → 认知更新
    - `def __init__(self, num_neurons, tau, threshold, dt, time_steps, alpha)` 
    - `def decode(self, liquid_state_vector)` 
    - `def reset(self)` 
  - **class BrainFluidOrchestrator(BaseModule)** — 脑液编排器 — 认知·频率 ↔ SNN编码 ↔ 液态 ↔ SNN解码 ↔ 认知
    - `def __init__(self, entity_dim, state_dim, relation_dim, encoder_time_steps, decoder_time_steps, freq_gain)` 
    - `def bind_upper_matrix(self, matrix)` 
    - `def bind_lower_matrix(self, matrix)` 
    - `def bind_concept_storage(self, storage)` 
    - `def register_concept(self, entity_idx, concept_name)` 
    - `def tick(self, freq_input, freq_dict)` 
    - `def _extract_matrix_frequency(self)` 
    - `def process_sequence(self, freq_sequence, stride)` 
    - `def process_frequency_dicts(self, freq_dicts)` 
    - `def get_liquid_state(self)` 
    - `def get_connection_stats(self)` 
    - `def get_firing_rates(self, window)` 
    - ... 另 4 个方法
  - **class SNNInputEncoder(BaseModule)** — 输入脉冲编码层 (SNN_1) — 置于认知矩阵上层外侧
    - `def __init__(self, input_dim, pop_size, entity_dim, tau, threshold, time_steps, gain)` 
    - `def encode(self, sensory_input)` 
    - `def reset(self)` 
  - **class SNNOutputDecoder(BaseModule)** — 输出脉冲解码层 (SNN_3) — 置于认知矩阵下层外侧
    - `def __init__(self, entity_dim, output_dim, tau, threshold, time_steps)` 
    - `def decode(self, cognitive_state)` 
    - `def reset(self)` 
  - **class PulseFeedbackLoop(BaseModule)** — 双向脉冲反馈回路
    - `def __init__(self, entity_dim, alpha, beta, gamma, delay_steps)` 
    - `def step(self, up_spikes, down_spikes)` 
    - `def reset(self)` 
  - **class DualPulseTick** — 
    - `def to_dict(self)` 
  - **class DualPulseCognitiveArchitecture(BaseModule)** — 双向脉冲驱动认知架构
    - `def __init__(self, input_dim, output_dim, entity_dim, state_dim)` 
    - `def tick(self, sensory_input)` 
    - `def _extract_upper_frequency(self)` 
    - `def process_sequence(self, sensory_sequence)` 
    - `def get_last_action(self)` 
    - `def reset(self)` 
    - `def get_statistics(self)` 
    - `def get_history(self, last_n)` 
  - `def create_brain_fluid(entity_dim, state_dim, bind_upper, bind_lower)` 
  - `def demo_brain_fluid_loop(steps, entity_dim, state_dim)` 
  - `def create_dual_pulse_architecture(input_dim, output_dim, entity_dim, state_dim)` 
  - `def demo_dual_pulse_loop(steps, input_dim)` 

## `manager`  [manager, ⚠孤立, 588行]
- 物理位置: `systems/tiandao/L4_0_engines/agents/runtime/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.agents.runtime.manager`
- 说明: 天道 Agent 管理器模块
  - **class ContextCompressor(BaseModule)** — Hermes ContextCompressor — 有损摘要 + 会话血缘
    - `def __init__(self, max_context_tokens)` 
    - `def estimate_tokens(self, messages)` 
    - `def should_compress(self, messages, threshold)` 
    - `def compress(self, messages, session_id, summary_prev)` — 压缩对话 — Hermes: 保护头尾 + 摘要中间
    - `def compression_count(self)` 
    - `def latest_lineage(self)` 
  - **class ProviderFallbackChain(BaseModule)** — Hermes 模型故障转移链
    - `def __init__(self)` 
    - `def register(self, name, fn, priority, max_failures)` — 注册提供者 — Hermes fallback_providers 列表
    - `def execute(self, *args, **kwargs)` — 执行 — 主提供者→fallback链
    - `def spring_back(self)` — 弹性恢复 — Hermes spring-back to primary
    - `def stats(self)` 
  - **class AgentRuntime(BaseModule)** — Hermes 风格 Agent 运行时 — 整合5个子系统
    - `def __init__(self, tool_registry)` 
    - `def run(self, user_message, session_id, system_prompt, tools, max_iterations, use_reasoner)` — ReAct 模式运行 — 推理驱动决策
    - `def _reason_step(self, messages, tools)` — ReAct: 推理步骤 — 用 Reasoner 决定下一步行动
    - `def _act_step(self, tool_calls)` — ReAct: 行动步骤 — 执行工具调用
    - `def _format_observation(self, tool_results)` — 格式化观察结果（工具执行结果）
    - `def _build_context_messages(self, messages)` — 构建上下文消息列表（供 Reasoner 使用）
    - `def _get_tool_specs(self, tool_names)` — 获取工具规格列表（供 Reasoner 使用）
    - `def _generate_final_response(self, messages, user_message)` — 工具执行完毕后，用推理器生成自然语言最终回复
    - `def _detect_and_execute(self, messages, tools)` — 从消息历史检测工具调用并执行 — Reasoner 驱动工具选择+参数提取
    - `def _extract_params_via_reasoner(self, tool_name, user_text, tools)` — 用推理器提取工具参数
    - `def _get_tool_param_schema(self, tool_name)` — 获取工具的参数 schema
    - `def _fallback_params(self, tool_name, user_text)` — 确定性参数提取后备 — 不依赖 LLM
    - ... 另 4 个方法
  - `def get_agent_runtime(tool_registry)` 
  - `def create_runtime_with_real_tools()` — 创建已注册真实工具的 AgentRuntime

## `manager`  [manager, 🔗被引用x2, 547行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/unified/vocabulary/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.unified.vocabulary.manager`
  - **class VocabConflictResolution(Enum)** — 
  - **class LicenseTier(Enum)** — 
  - **class ModelMeta** — 
  - **class SoftLabelBatch** — 
    - `def __post_init__(self)` 
  - **class UnifiedVocabularyManager(BaseModule)** — 
    - `def __init__(self, max_vocab, embed_dim)` 
    - `def _init_specials(self)` 
    - `def _register_token(self, token, embedding, source)` 
    - `def _load_default_vocab(self)` 
    - `def merge_from_extracted(self, token_list, source, embeddings, resolution)` 
    - `def dynamic_extend(self, token, embedding)` 
    - `def _infer_embedding(self, token)` 
    - `def encode(self, token)` 
    - `def decode(self, token_id)` 
    - `def get_embedding(self, token_or_id)` 
    - `def encode_batch(self, tokens)` 
    - `def decode_batch(self, token_ids)` 
    - ... 另 6 个方法
  - **class OfflineDistiller(BaseModule)** — 
    - `def __init__(self, vocab_manager, temperature, alpha)` 
    - `def set_teacher(self, teacher_fn)` 
    - `def generate_soft_labels(self, tokens, source_model, confidence)` 
    - `def _soften(self, logits)` 
    - `def _save_batch(self, batch)` 
    - `def load_batch(self, batch_id)` 
    - `def load_batches_by_model(self, model_id)` 
    - `def compute_kl_loss(self, student_logits, batch)` 
    - `def get_stats(self)` 
  - **class ModelRegistry(BaseModule)** — 
    - `def __init__(self)` 
    - `def _load(self)` 
    - `def _save(self)` 
    - `def register(self, source, name, license_tier, language, vocab_size, embed_dim, weight_count, weight_size_mb, weight_mean, weight_std, manifest_path, tags)` 
    - `def get_model(self, model_id)` 
    - `def list_by_license(self, tier)` 
    - `def list_by_language(self, lang)` 
    - `def list_teachers(self)` 
    - `def select_best(self, target_language)` 
    - `def remove(self, model_id)` 
    - `def get_stats(self)` 
  - `def _init_vocab_paths()` 
  - `def __getattr__(name)` 
  - `def demo_vocab()` 

## `bridge`  [bridge, ⚠孤立, 526行]
- 物理位置: `systems/tiandao/L4_0_engines/knowledge/semantic/unified/semantic/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.knowledge.semantic.unified.semantic.bridge`
- 说明: 统一语义桥接层 — 频率波动 + 知识图谱 + 神经回路 → Transformer 语义对齐
  - **class FrequencyFluctuationEncoder** — 将认知意识矩阵的频率波动状态编码为 d_model 维语义向量。
    - `def __init__(self, d_model)` 
    - `def encode(self, cognitive_state)` — 从认知状态字典中提取并编码频率特征。
  - **class ConceptKnowledgeEncoder** — 将知识图谱中当前激活的概念编码为 d_model 维语义向量。
    - `def __init__(self, d_model)` 
    - `def register_concept(self, name, embedding)` 
    - `def encode(self, active_concepts, context_concepts)` — 将激活的概念列表编码为单一向量。
    - `def get_concept_descriptions(self)` 
    - `def describe_active(self, concepts)` 
  - **class SemanticCircuitEncoder** — 从四头Transformer的隐藏状态中提取神经回路表征。
    - `def __init__(self, d_model)` 
    - `def encode(self, transformer_output, attention_weights)` — 从Transformer隐藏状态提取回路向量。
  - **class MultiModalContrastiveTrainer** — 对比学习对齐训练器 — 将频率/概念/回路向量与文本嵌入对齐。
    - `def __init__(self, d_model, temperature)` 
    - `def cosine_similarity(a, b)` 
    - `def compute_alignment_score(self, frequency_vec, concept_vec, circuit_vec, text_embeddings)` — 计算各模态与各文本描述的余弦相似度, 诊断对齐质量。
    - `def compute_modality_similarity(self, frequency_vec, concept_vec, circuit_vec)` — 计算三个模态之间的两两相似度
  - **class SemanticBridgeFusion** — 将频率、概念、回路三个模态的向量融合为单一的条件向量。
    - `def __init__(self, d_model)` 
    - `def fuse(self, frequency_vec, concept_vec, circuit_vec, energy, entropy, attention)` — 动态权重融合。
  - **class BridgeResult** — 
    - `def to_dict(self)` 
  - **class BridgeConditionalDecoder** — 基于语义桥接的融合向量 → 自然语言生成。
    - `def __init__(self, text_embedding_dim)` 
    - `def decode(self, fused_vec, cognitive_signal, user_message)` — 根据融合向量匹配最相似的文本描述, 然后生成回复。
  - **class UnifiedSemanticBridge** — 统一语义桥接层 — 一站式的多模态→文本管线。
    - `def __init__(self, d_model)` 
    - `def bridge(self, cognitive_signal, active_concepts, transformer_hidden, user_message)` 
    - `def _infer_concepts(self, cognitive_signal, user_message)` — 从认知状态和用户消息推断当前激活的概念
    - `def get_bridge_report(self)` 
    - `def _compute_fusion_stats(self)` 

## `manager`  [manager, ⚠孤立, 524行]
- 物理位置: `systems/tiandao/L4_0_engines/desktop/services/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.desktop.services.manager`
- 说明: Tiandao 认知意识矩阵系统 - 服务管理器
  - **class ServiceManager(BaseModule)** — 服务管理器类
    - `def __init__(self)` 
    - `def _initialize_services(self)` — 初始化服务配置
    - `def start_service(self, service_name)` — 启动单个服务
    - `def stop_service(self, service_name)` — 停止单个服务
    - `def start_all_services(self, required_only)` — 启动所有服务
    - `def stop_all_services(self)` — 停止所有服务(逆序停止,确保依赖服务先停止)
    - `def get_service_status(self, service_name)` — 获取服务状态
    - `def get_all_services_status(self)` — 获取所有服务状态
    - `def start_monitoring(self)` — 启动服务监控
    - `def stop_monitoring(self)` — 停止服务监控
    - `def _monitor_services(self)` — 监控服务状态的线程函数
    - `def _log_monitoring_stats(self)` — 记录监控统计信息
    - ... 另 11 个方法
  - **class ClientServiceCoordinator(BaseModule)** — 客户端服务协调器
    - `def __init__(self)` 
    - `def start_client_with_services(self, client_type)` — 启动客户端及其依赖服务
    - `def stop_client_with_services(self, client_type)` — 停止客户端及其相关服务
    - `def get_system_status(self)` — 获取系统状态
    - `def shutdown(self)` — 关闭协调器
  - `def get_service_manager()` — 获取服务管理器实例(单例模式)
  - `def get_client_coordinator()` — 获取客户端协调器实例(单例模式)

## `alignment`  [align, ⚠孤立, 502行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/two/ends/alignment.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.two.ends.alignment`
- 说明: 两端对齐的认知画图系统 (Two-Ends Alignment System)
  - **class Action** — 执行动作
    - `def __post_init__(self)` 
    - `def __str__(self)` 
  - **class Observation** — 观察结果
    - `def __post_init__(self)` 
  - **class AlignmentState** — 对齐状态
  - **class DrawingEnvironment(BaseModule)** — 简化的画图环境
    - `def __init__(self, width, height)` 
    - `def reset(self)` — 重置环境
    - `def screenshot(self)` — 获取当前画布
    - `def execute(self, action)` — 执行动作
    - `def _move_cursor(self, params)` 
    - `def _draw(self, params)` 
    - `def _set_color(self, params)` 
    - `def _erase(self, params)` 
    - `def get_state(self)` 
  - **class TwoEndsAlignment(BaseModule)** — 两端对齐的认知画图系统
    - `def __init__(self, latent_dim)` 
    - `def set_initial_target(self, concept, sample)` — 设置初始目标状态
    - `def draw_with_alignment(self, canvas, max_steps)` — 两端对齐的画图过程
    - `def _adjust_target(self, gap, cognitive_state)` — 调整目标端
    - `def _plan_next_action(self, gap, current_canvas, canvas)` — 根据差距规划下一步
    - `def _analyze_gap_semantics(self, gap)` — 将向量差距解码为语义差距
    - `def _encode_sample(self, sample)` — 编码样本图像
    - `def _concept_to_latent(self, concept)` — 概念转隐向量
    - `def _encode_canvas(self, canvas)` — 编码画布
    - `def _update_cognition(self, target, execution, gap)` — 更新认知状态
    - `def is_converged(self, threshold)` — 检查是否收敛
    - `def get_alignment_statistics(self)` — 获取对齐统计
  - **class DynamicAlignment(BaseModule)** — 两端对齐的动态过程可视化
    - `def __init__(self)` 
    - `def align_process(self, start_target, start_execution, steps)` — 对齐过程可视化
    - `def get_trajectory_statistics(self)` — 获取轨迹统计
  - **class TwoEndsCognitiveSystem(BaseModule)** — 完整的两端对齐认知系统
    - `def __init__(self, latent_dim)` 
    - `def draw(self, concept, sample, max_steps)` — 画图：两端对齐的完整过程
    - `def demonstrate_dynamic_alignment(self, concept, steps)` — 演示动态对齐过程
  - `def create_sample_target(shape_type, color)` — 创建样本目标图像
  - `def demo_two_ends_alignment()` — 演示两端对齐系统

## `adapter`  [adapter, 🔗被引用x2, 475行]
- 物理位置: `systems/tiandao/L4_0_engines/desktop/webwright/browser/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.desktop.webwright.browser.adapter`
  - **class SelfRepairContext** — 
    - `def next_backoff(self)` 
  - **class BrowserState** — 
  - **class AntiBlockingConfig** — 
    - `def random_delay(self)` 
    - `def random_ua(self)` 
    - `def is_domain_allowed(self, url)` 
    - `def is_path_safe(self, path)` 
  - **class WebwrightStepResult** — 
    - `def to_dict(self)` 
  - **class WebwrightRunResult** — 
    - `def to_report(self)` 
  - **class WebwrightBrowserAdapter(BaseModule)** — 
    - `def __init__(self, anysearch_adapter, web_scraper, spatialclaw_agent, output_dir, max_steps, max_retries, playwright_installed, anti_blocking)` 
    - `def plan_web_task(self, task_description, start_url)` 
    - `def _decompose_task(self, task, start_url)` 
    - `def generate_playwright_script(self, actions, task_id, parameterized)` 
    - `def run(self, task_description, start_url, task_id)` 
    - `def _execute_web_action(self, action, step_idx, accumulated)` 
    - `def craft_reusable_tool(self, task_description, tool_name, start_url)` 
    - `def run_with_spatial_context(self, task_description, spatial_data, start_url)` 
    - `def _save_artifacts(self, result)` 
    - `def get_tool_library(self)` 
    - `def get_statistics(self)` 

## `adapter`  [adapter, ⚠孤立, 466行]
- 物理位置: `systems/tiandao/L4_0_engines/desktop/services/social/channel/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.desktop.services.social.channel.adapter`
- 说明: 社交频道适配器 — 对标 Agent-Reach 16+ 平台可插拔频道架构
  - **class ChannelStatus(Enum)** — 
  - **class AuthMethod(Enum)** — 
  - **class ChannelConfig** — 频道配置 — 对标 Agent-Reach 的渠道配置
  - **class ChannelDoctorReport** — 频道自检报告 — 对标 agent-reach doctor
  - **class SocialSearchResult** — 社交搜索统一结果
    - `def to_markdown(self)` 
  - **class SocialChannel(ABC, BaseModule)** — 社交频道抽象基类 — 对标 Agent-Reach channels/*.py
    - `def __init__(self, config)` 
    - `def check(self)` — 对标 agent-reach doctor — 自检上游工具是否可用
    - `def search(self, query, max_results)` 
    - `def read(self, url_or_id)` 
    - `def get_config(self)` 
    - `def get_statistics(self)` 
  - **class WebChannel(SocialChannel)** — 通用网页频道 — 对标 Agent-Reach web.py (Jina Reader)
    - `def __init__(self, config)` 
    - `def check(self)` 
    - `def search(self, query, max_results)` 
    - `def read(self, url_or_id)` 
  - **class TwitterChannel(SocialChannel)** — Twitter/X 频道 — 对标 Agent-Reach twitter.py (twitter-cli)
    - `def __init__(self, config, cookie_path)` 
    - `def check(self)` 
    - `def search(self, query, max_results)` 
    - `def read(self, url_or_id)` 
    - `def _read_webpage(self, url)` 
    - `def _html_to_text(self, html)` 
  - **class RedditChannel(SocialChannel)** — Reddit 频道 — 对标 Agent-Reach reddit.py (rdt-cli)
    - `def __init__(self, config)` 
    - `def check(self)` 
    - `def search(self, query, max_results)` 
    - `def read(self, url_or_id)` 
  - **class GitHubChannel(SocialChannel)** — GitHub 频道 — 对标 Agent-Reach github.py (gh CLI)
    - `def __init__(self, config)` 
    - `def check(self)` 
    - `def search(self, query, max_results)` 
    - `def read(self, url_or_id)` 
  - **class YouTubeChannel(SocialChannel)** — YouTube 频道 — 对标 Agent-Reach youtube.py (yt-dlp)
    - `def __init__(self, config)` 
    - `def check(self)` 
    - `def search(self, query, max_results)` 
    - `def read(self, url_or_id)` 
  - **class DouyinChannel(SocialChannel)** — 抖音频道 — 支持抖音内容搜索和学习
    - `def __init__(self, config)` 
    - `def check(self)` 
    - `def search(self, query, max_results)` 
    - `def read(self, url_or_id)` 
    - `def _fetch_html(self, url)` 
  - **class SocialChannelAdapter(BaseModule)** — 社交频道适配器 — 对标 Agent-Reach 的可插拔频道架构
    - `def __init__(self)` 
    - `def register(self, channel)` — 注册频道 — 对标 Agent-Reach 的可插拔架构
    - `def register_preset(self, name, **kwargs)` — 注册预设频道
    - `def register_all_presets(self)` — 注册所有预设频道
    - `def unregister(self, name)` 
    - `def search(self, channel_name, query, max_results)` — 单频道搜索
    - `def search_all(self, query, max_results, channels)` — 多频道并行搜索 — 对标 Agent-Reach 全平台搜索
    - `def read(self, channel_name, url_or_id)` — 读取单条内容
    - `def doctor(self)` — 全频道自检 — 对标 agent-reach doctor
    - `def doctor_summary(self)` — 自检摘要
    - `def list_channels(self)` 
    - `def get_channel_configs(self)` 
    - ... 另 1 个方法

## `integrator`  [integration, ⚠孤立, 464行]
- 物理位置: `systems/tiandao/L4_0_engines/evolution/game_theory/game/theory/integrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.evolution.game_theory.game.theory.integrator`
  - **class GameModel** — 
  - **class GameTheoryIntegrator(BaseModule)** — 
    - `def __init__(self)` 
    - `def _init_all_models(self)` 
    - `def _register_prisoners_dilemma(self)` 
    - `def _register_nash_equilibrium(self)` 
    - `def _register_chicken_hawk_dove(self)` 
    - `def _register_stag_hunt(self)` 
    - `def _register_repeated_game(self)` 
    - `def _register_evolutionary_game(self)` 
    - `def _register_stackelberg(self)` 
    - `def _register_cournot(self)` 
    - `def _register_bertrand(self)` 
    - `def _register_auction_game(self)` 
    - ... 另 21 个方法
  - `def _tit_for_tat()` 
  - `def _always_defect()` 
  - `def _always_cooperate()` 

## `pipeline`  [pipeline, ⚠孤立, 433行]
- 物理位置: `systems/tiandao/L4_0_engines/hardware/compute/adaptive/compute/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.hardware.compute.adaptive.compute.pipeline`
- 说明: 自适应硬件加速管线 — NPU+GPU+CPU 协同光流世界模型
  - **class DeviceCapability(Enum)** — 
  - **class HardwareFingerprint** — 
    - `def probe(cls)` 
    - `def _probe_cpu(self)` 
    - `def _probe_ram(self)` 
    - `def _probe_gpu(self)` 
    - `def _probe_npu(self)` 
    - `def _compute_capability(self)` 
    - `def summary(self)` 
  - **class PipelineTier(Enum)** — 从最低到最高6级
  - **class TierConfig** — 
    - `def label(self)` 
  - **class MultiDevicePipeline(BaseModule)** — GPU → YOLO检测 + 光流Farneback
    - `def __init__(self, tier, fp)` 
    - `def init_all(self)` 
    - `def _init_scheduler(self)` 
    - `def _init_flow_bridge(self)` 
    - `def _init_detector(self)` 
    - `def _init_ddim_engine(self)` 
    - `def _init_npu_level2(self)` 
    - `def process_frame(self, frame)` — 单帧处理 — 分配设备, 执行, 计时, 返回结果
    - `def _compute_flow(self, frame)` 
    - `def get_perf_summary(self)` 
  - **class RealTimeAdaptiveOrchestrator(BaseModule)** — 实时视频编配 — 帧循环 + 延迟监控 + 自适应缩放
    - `def __init__(self, start_tier)` 
    - `def start(self)` 
    - `def process_frame(self, frame)` 
    - `def _maybe_adapt(self)` 
    - `def _rebuild_pipeline(self)` 
    - `def stream_video(self, output_path, fps, fourcc)` 
    - `def get_dashboard(self)` 
  - `def select_tier(fp)` 
  - `def demo_adaptive_pipeline()` 
  - `def create_pipeline(tier)` 

## `component_registry`  [registry, ⚠孤立, 423行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/component_set/component_registry.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.component_set.component_registry`
- 说明: ComponentRegistry — 组件自注册 + 能力声明 + 自动接线
  - **class ComponentStatus(Enum)** — 
  - **class ComponentEntry** — 
  - **class ComponentRegistry(BaseSingleton)** — 
    - `def _on_init(self)` 
    - `def register(self, cls, **kwargs)` 
    - `def find_by_provides(self, capability)` 
    - `def find_by_requires(self, capability)` 
    - `def get_entry(self, name)` 
    - `def list_all(self)` 
    - `def list_by_layer(self, layer)` 
    - `def _generate_suggestions(self, missing_capability, entry)` — 为缺失的依赖生成修复建议
    - `def summary(self)` 
    - `def discover_module(self, module_name)` 
    - `def discover_package(self, package_path, base_package)` 
    - `def discover_all(self)` — 递归扫描所有层级的模块（包括子目录如 models/cognitive/）
    - ... 另 3 个方法
  - **class AutoWireBootstrapper(BaseModule)** — 系统启动时自动接线所有已注册组件
    - `def discover_and_wire(target, logger_obj)` 
  - `def component(provides, requires, name, priority, layer, wire_attr)` — 类装饰器 — 类在import时自动注册到ComponentRegistry
  - `def _camel_to_snake(name)` 
  - `def discover_all_components(logger_obj)` 

## `integrator`  [integration, ⚠孤立, 411行]
- 物理位置: `systems/tiandao/L4_1_models/world_model/component_set/integration/ensemble/integrator.py`
- 完整模块路径: `systems.tiandao.L4_1_models.world_model.component_set.integration.ensemble.integrator`
- 说明: 世界模型集成模块 - 实现视频中的三种平均方法
  - **class ModelType(Enum)** — 模型类型分类 - 用于判断哪些可以参数平均
  - **class EnsembleResult** — 集成结果（兼容旧接口）
  - **class BaseEnsemble(BaseModelEnsemble)** — 集成基类（继承 tiandao.base.BaseModelEnsemble，保留旧接口）
    - `def __init__(self, models, weights)` 
    - `def predict(self, state, action, horizon, return_individual)` 
    - `def get_status(self)` 
  - **class OutputEnsemble(BaseEnsemble)** — 输出集成 - 对多个模型的输出进行平均/投票
    - `def __init__(self, models, strategy, weights)` 
    - `def predict(self, state, action, horizon, return_individual)` — 集成预测
  - **class ParameterAverager(BaseModule)** — 参数平均器 - 对相似结构模型的参数进行加权平均
    - `def __init__(self)` 
    - `def check_compatibility(self, models)` — 检查模型是否可以参数平均
    - `def _check_pytorch_compatibility(self, models)` — 检查PyTorch模型兼容性
    - `def _check_numpy_compatibility(self, models)` — 检查NumPy模型兼容性
    - `def average_parameters(self, models, weights, target_model)` — 参数平均
    - `def _average_pytorch(self, models, weights, target_model)` — PyTorch模型参数平均
    - `def _average_numpy(self, models, weights, target_model)` — NumPy模型参数平均
  - **class InitializationAverager(BaseModule)** — 初始化平均器 - 用现有模型初始化新模型
    - `def __init__(self)` 
    - `def initialize_from_existing(self, new_model, existing_models, weights)` — 用现有模型初始化新模型
    - `def warm_start(self, new_model, best_model, other_models, blend_factor)` — 热启动 - 主要从一个最佳模型初始化, 少量融合其他模型
  - **class EnergyWeightedEnsemble(BaseEnsemble)** — 能量模型加权集成 - 结合杨立昆世界模型思想
    - `def __init__(self, models, energy_model, base_weights)` — 初始化能量加权集成
    - `def predict(self, state, action, horizon, return_individual)` — 能量加权预测
  - **class WorldModelIntegrator(BaseModule)** — 世界模型集成器 - 整合所有功能
    - `def __init__(self)` 
    - `def setup_output_ensemble(self, models, strategy, weights)` — 设置输出集成
    - `def setup_energy_ensemble(self, models, energy_model, base_weights)` — 设置能量加权集成
    - `def average_parameters(self, models, weights, target_model)` — 参数平均
    - `def initialize_new_model(self, new_model, existing_models, weights)` — 初始化新模型
    - `def predict(self, state, action, horizon, use_energy, return_individual)` — 集成预测
    - `def get_recommendation(self)` — 获得集成策略推荐

## `resource_manager`  [manager, ⚠孤立, 410行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/engine/resource_manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.engine.resource_manager`
- 说明: 资源管理器
  - **class ResourceAllocation** — 资源分配数据类
  - **class ResourceManager(BaseModule)** — 资源管理器
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化资源管理器
    - `async def _detect_system_resources(self)` — 检测系统资源
    - `def _detect_gpu_resources(self)` — 检测GPU资源
    - `def _detect_intel_gpu(self)` — 检测Intel GPU资源
    - `def _detect_npu_resources(self)` — 检测NPU资源
    - `async def acquire_resources(self, task_id, priority, task_type)` — 获取资源
    - `async def release_resources(self, task_id)` — 释放资源
    - `def _calculate_required_resources(self, priority, task_type)` — 计算所需资源
    - `def _predict_task_execution_time(self, task_type)` — 预测任务执行时间
    - `async def reserve_resources(self, task_id, priority, task_type)` — 预留资源
    - `async def release_reservation(self, task_id)` — 释放预留资源
    - ... 另 3 个方法
  - `def get_resource_manager()` — 获取资源管理器实例

## `semantic_bridge`  [bridge, 🔗被引用x2, 403行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/retrieval/semantic_bridge.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.retrieval.semantic_bridge`
- 说明: 语义桥接核心 — Transformer双向桥: 绘画状态↔认知矩阵
  - **class ExperienceEntry** — 
    - `def is_positive(self)` 
  - **class BridgeResult** — 
  - **class SemanticBridge(BaseModule)** — Transformer 双向语义桥接器
    - `def __init__(self, d_model, cognitive_dim, intent_dim, num_intents, num_painting_intents, seed)` 
    - `def set_intent_matrix(self, intent_matrix)` — 设置外部意图向量矩阵 (来自 IntentVectorMatrix)
    - `def encode_state_to_semantic(self, state_text)` — 绘画状态 → NL → 语义向量 (模拟 Transformer 编码器)
    - `def update_cognitive_matrix(self, semantic_vec, cognitive_state, energy, attention)` — 语义向量 → 认知矩阵更新
    - `def decode_cognitive_to_semantic(self, cognitive_state)` — 认知矩阵状态 → 语义向量 (模拟 Transformer 解码器条件)
    - `def decode_semantic_to_action(self, semantic_vec, cognitive_state, num_actions)` — 语义向量 → 动作自然语言描述 (模拟 Transformer 解码器)
    - `def full_pipeline(self, painting_state, cognitive_state, target_description, step_idx)` — 完整语义桥接管线：状态→编码→认知→解码→动作
    - `def _experience_replay(self, num_samples)` — 经验回放 — 从正样本池微调投影矩阵
    - `def get_intent_for_painting_action(self, action_name)` — 获取绘画动作对应的意图向量
    - `def get_stats(self)` 
    - `def get_params(self)` 
    - `def set_params(self, params)` 
    - ... 另 3 个方法

## `registry`  [registry, ⚠孤立, 403行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/stc/tool/registry.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.stc.tool.registry`
  - **class ToolDomain(Enum)** — 
  - **class ToolCapability** — 
    - `def success_rate(self)` 
    - `def record_result(self, success, latency_ms)` 
    - `def to_dict(self)` 
  - **class StcToolRegistry(BaseToolRegistry)** — 按领域索引的工具注册中心 - 继承 BaseToolRegistry 以统一类型层级（规则 C）。
    - `def __init__(self, name, config)` 
    - `def _register_builtin_tools(self)` 
    - `def register(self, tool)` 
    - `def unregister(self, tool_id)` 
    - `def search(self, query, limit)` 
    - `def get_by_domain(self, domain)` 
    - `def get(self, tool_id)` 
    - `def list_all(self)` 
    - `def get_registry_stats(self)` 
  - **class IntentFragment** — 
    - `def to_dict(self)` 
  - **class IntentRouter(BaseModule)** — 
    - `def __init__(self, registry)` 
    - `def decompose_and_route(self, utterance, cognitive_signal)` 
    - `def _select_best_tool(self, candidates, signal, utterance)` 
    - `def simulate_execution(self, fragment)` 
    - `def get_router_stats(self)` 
  - **class FeedbackOptimizer(BaseModule)** — 
    - `def __init__(self, registry)` 
    - `def collect_feedback(self, fragment, execution_result)` 
    - `def optimize_routing(self)` 
    - `def get_feedback_report(self)` 
    - `def to_genetics(self)` 
    - `def inherit_strategy(self, parent_dna)` 
  - `def build_five_tool_suite()` 

## `integration`  [integration, 🔗被引用x2, 392行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/hot_reload/hot/reload/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.hot_reload.hot.reload.integration`
- 说明: 热加载集成桥接层 - 连接 HotReloadManager ↔ WeightManager ↔ module_integration.yaml
  - **class HotReloadBridge(BaseModule)** — 热加载桥接器 - 将 HotReloadManager 连接到系统各模块
    - `def __init__(self)` 
    - `def connect_weight_file(self, name, file_path, target_dict, weight_key)` — 连接单个权重文件到热加载
    - `def connect_config_file(self, name, file_path, reload_callback)` — 连接配置文件到热加载
    - `def connect_data_file(self, name, file_path, reload_callback)` — 连接数据文件到热加载
    - `def connect_module_integration(self, config_path, reload_callback)` — 连接 module_integration.yaml 热加载
    - `def connect_concept_knowledge(self, concepts_path, target_dict)` — 连接概念知识库热加载
    - `def start(self, interval)` — 启动热加载监控
    - `def stop(self)` — 停止热加载监控
    - `def get_status(self)` — 获取热加载状态
  - **class StateMigrationRule** — 单条迁移规则——定义旧权重→新权重的转换方式
  - **class MigrationPlan** — 迁移计划——一组规则的集合，定义从 version_from 到 version_to 的完整转换
    - `def execute(self, weights)` — 执行迁移，返回 (新权重字典, 迁移日志)
    - `def validate(self, weights)` — 验证迁移可行性
  - **class LoadableModule(BaseModule)** — 可热加载模块包装器 - 统一的参数/权重/数据分离接口
    - `def __init__(self, name)` 
    - `def attach_bridge(self, bridge)` — 连接热加载桥接器
    - `def set_migration_plan(self, plan)` — 设置迁移计划——用于算法升级时的状态迁移
    - `def register_weight(self, key, file_path, default)` — 注册权重 - 从文件加载或使用默认值
    - `def _try_migrate_or_default(self, key, path, default)` — 尝试从迁移计划恢复，或使用默认值
    - `def _find_old_weight_file(self, new_key)` — 根据迁移规则查找旧权重文件路径
    - `def migrate_state(self, plan)` — 执行状态迁移——算法升级时调用，保留所有已学知识
    - `def rollback_migration(self)` — 回滚到迁移前状态
    - `def save_weight(self, key, file_path)` — 保存权重
    - `def register_params(self, key, params)` — 注册参数
    - `def get_param(self, key, default)` 
    - `def get_weight(self, key)` 
  - `def _resolve_weights_dirs()` 
  - `def _apply_migration_rule(arr, rule)` — 执行单条迁移规则
  - `def create_dim_expansion_plan(old_dim_map, new_dim_map, version_from, version_to)` — 快速创建维度扩展迁移计划——新算法增加了神经元
  - `def create_hot_reload_system(weights_dir, configs_dir, data_dir)` — 工厂函数 - 一键创建完整的热加载系统

## `manager`  [manager, ⚠孤立, 382行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/evolution/reproduction/desire/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.evolution.reproduction.desire.manager`
  - **class ReproductionDesireManager(BaseModule)** — 
    - `def __init__(self, cognitive_matrix, experience_pool)` 
    - `def desire_value(self)` 
    - `def last_reproduction(self)` 
    - `def last_reproduction(self, value)` 
    - `def current_iteration(self)` 
    - `def set_active_state(self, active)` 
    - `def reset(self)` 
    - `def update_desire(self, cognitive_matrix)` 
    - `def check_reproduction_condition(self, cognitive_matrix)` 
    - `def _calc_energy_factor(self)` 
    - `def _calc_novelty_factor(self)` 
    - `def _calc_stagnation_factor(self)` 
    - ... 另 15 个方法

## `manager`  [manager, ⚠孤立, 381行]
- 物理位置: `systems/tiandao/L4_0_engines/hardware/device/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.hardware.device.manager`
- 说明: 设备管理器 — 动态硬件发现 + 能力分配 + 训练管线绑定
  - **class ManagedDevice** — 
  - **class PipelineBinding** — 
  - **class DeviceManager(BaseModule)** — 动态设备管理器
    - `def __init__(self, config_path)` 
    - `def initialize(self)` — 加载配置 → 扫描设备 → 绑定管线 → 返回状态报告
    - `def _probe_device(self, device_id, cfg)` 
    - `def _probe_camera_cv2(self, info)` 
    - `def _probe_stub_camera(self, info)` 
    - `def _probe_microphone_sr(self, info)` 
    - `def _probe_stub_microphone(self, info)` 
    - `def _probe_speaker_tts(self, info)` 
    - `def _probe_stub_speaker(self, info)` 
    - `def _probe_cpu_numpy(self, info)` 
    - `def _probe_gpu_cuda(self, info)` 
    - `def _probe_vision_yolo(self, info)` 
    - ... 另 13 个方法
  - `def get_device_manager()` 

## `consciousness_gate`  [gate, ⚠孤立, 371行]
- 物理位置: `systems/tiandao/L4_1_models/transformer/variants/consciousness_gate.py`
- 完整模块路径: `systems.tiandao.L4_1_models.transformer.variants.consciousness_gate`
- 说明: consciousness_attention.py
  - **class ConsciousnessState** — 认知状态
  - **class ConsciousnessGate(Module)** — 认知门控
    - `def __init__(self, d_model)` 
    - `def forward(self, consciousness_state)` — 根据认知状态预测注意力权重
  - **class ConsciousnessAwareAttention(Module)** — 认知感知注意力
    - `def __init__(self, d_model, d_k, num_heads)` 
    - `def forward(self, x, consciousness_state, mask)` — 前向传播
  - **class CognitiveAttentionIntegration(BaseModule)** — 认知-注意力整合系统
    - `def __init__(self, d_model, d_k, num_heads)` 
    - `def set_consciousness(self, energy, entropy, attention)` — 设置认知状态
    - `def set_reflection_bias(self, bias, strength)` — 设置反思偏置
    - `def forward(self, x, mask)` — 前向传播
    - `def update_consciousness(self, energy_delta, attention_delta)` — 更新认知状态
    - `def get_consciousness_state(self)` — 获取当前认知状态
  - **class FieldConsciousnessAttention(Module)** — 意识场深度融合注意力 — 从"闸门"升级为"引力场"
    - `def __init__(self, d_model, d_k, num_heads, n_attractors, field_strength)` 
    - `def forward(self, x, mask, update_field)` — 前向传播
    - `def set_field_strength(self, strength)` — 设置意识场强度（β 参数）
    - `def reset_field(self)` — 重置意识场状态

## `orchestrator`  [orchestrator, 🔗被引用x1, 368行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/orchestrators/closed/loop/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.orchestrators.closed.loop.orchestrator`
- 说明: 闭环编排器 — 统一调度四环
  - **class ReasoningTraceCollector(BaseModule)** — 推理追踪收集器 — 将推理过程的中间状态转为训练样本
    - `def __init__(self, max_traces)` 
    - `def push_cognitive_cycle(self, verdict, drift_score, action, correction)` — 从 UnifiedCognitiveLoop 收集 CHECK/CORRECT 结果
    - `def push_evolution_candidate(self, architecture, fitness, generation)` — 从 AutoEvolutionPipeline 收集进化候选
    - `def push_reflection(self, text, signal, topic)` — 从反思引擎收集反思文本
    - `def get_training_embeddings(self, max_count)` — 导出累积嵌入作为训练样本
    - `def get_traces_since(self, last_idx)` 
    - `def get_stats(self)` 
    - `def clear(self)` 
  - **class ClosedLoopOrchestrator(BaseModule)** — 统一闭环编排器
    - `def __init__(self, system)` 
    - `def _phase_consciousness(self)` — 读取意识矩阵当前状态
    - `def _phase_reasoning(self, cog)` — 执行推理，收集轨迹
    - `def _phase_training(self, cog)` — 执行训练更新
    - `def _phase_learning(self, cog, train_result)` — 执行学习反馈 — RSI 改进 + 写回意识
    - `def _phase_heartbeat(self, cog)` — 心跳检测 — 五阶段状态机 + 用户画像注入
    - `def _loop(self)` 
    - `def start(self, interval_s)` 
    - `def stop(self)` 
    - `def get_stats(self)` 
    - `def get_history(self)` 
    - `def get_trace_stats(self)` 
    - ... 另 3 个方法

## `orchestrator`  [orchestrator, 🔗被引用x9, 362行]
- 物理位置: `systems/tiandao/L4_0_engines/hardware/sensors/sensor/pool/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.hardware.sensors.sensor.pool.orchestrator`
- 说明: 传感器池 + 象形神经网络 + 硬件令牌 — 三合一解决资源冲突与中文认知
  - **class SensorType(Enum)** — 
  - **class TokenPriority(Enum)** — 
  - **class SensorFrame** — 
    - `def __post_init__(self)` 
  - **class HardwareToken** — 
    - `def __post_init__(self)` 
    - `def expired(self)` 
    - `def age_s(self)` 
  - **class PictographicEncodingResult** — 
  - **class UnifiedSensorPool(BaseModule)** — 统一传感器池(单例) — 替代 SensorDataPool/EnhancedSensorDataPool
    - `def __init__(self, max_buffer)` 
    - `def get_instance(cls, max_buffer)` 
    - `def reset_instance(cls)` 
    - `def token_manager(self)` 
    - `def push(self, topic, data, source, metadata, sensor_type)` 
    - `def get_latest(self, topic)` 
    - `def get_recent(self, topic, count)` 
    - `def get_range(self, topic, start_time, end_time)` 
    - `def wait_frame(self, topic, timeout)` 
    - `def subscribe(self, topic, subscriber_id, callback)` 
    - `def unsubscribe(self, topic, subscriber_id)` 
    - `def register_preprocessor(self, topic, processor)` 
    - ... 另 6 个方法
  - **class PictographicNeuralEncoder(BaseModule)** — 象形神经网络 — CNN字形+笔画LSTM+部首嵌入+拼音→128D多模态汉字嵌入
    - `def __init__(self, embedding_dim, device)` 
    - `def _init_models(self)` 
    - `def encode_glyph(self, char)` 
    - `def _render_char_glyph(self, char)` 
    - `def encode_strokes(self, char)` 
    - `def encode_radical(self, char)` 
    - `def encode_pinyin(self, char_or_text)` 
    - `def encode(self, text)` 
    - `def encode_batch(self, texts)` 
    - `def compute_similarity(self, char_a, char_b)` 
  - **class HardwareTokenManager(BaseModule)** — 硬件令牌管理器 — 解决多模块争抢硬件资源
    - `def __init__(self)` 
    - `def request_token(self, hardware_id, module_id, priority, duration, preemptible)` 
    - `def release_token(self, token_id)` 
    - `def _release_internal(self, token_id)` 
    - `def check_token(self, hardware_id, module_id)` 
    - `def list_active_tokens(self)` 
    - `def get_waiting_queue_length(self)` 
    - `def release_all(self)` 
    - `def get_statistics(self)` 
  - `def auto_configure(pool_size, enable_rgb_pipeline, enable_ocr)` 

## `manager`  [manager, ⚠孤立, 360行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/storage/unified/storage/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.storage.unified.storage.manager`
- 说明: 统一存储抽象层 - 管理器相关
  - **class CloudStorageAdapter(BaseModule)** — 云存储适配器 — rclone + WebDAV + Alist 统一包装
    - `def __init__(self)` 
    - `def _find_rclone(self)` 
    - `def rclone_available(self)` 
    - `def mount_rclone(self, remote_name, remote_path, mount_point, mount_options)` 
    - `def mount_webdav(self, url, username, password, mount_point)` 
    - `def unmount_cloud(self, mount_id)` 
    - `def list_rclone_remotes(self)` 
    - `def get_cloud_mounts(self)` 
    - `def get_statistics(self)` 
  - **class WorkspaceManager(BaseModule)** — 工作空间管理器 — 安全 chdir + 断点续传 + 增量同步
    - `def __init__(self, default_workspace)` 
    - `def register(self, name, path)` 
    - `def switch(self, name)` 
    - `def switch_to(self, path)` 
    - `def current(self)` 
    - `def workspaces(self)` 
    - `def temp_chdir(self, path)` — 临时切换目录，退出后自动恢复
    - `def checksum(self, file_path, algorithm)` 
    - `def upload_with_resume(self, source, dest, task_id, chunk_size)` 
    - `def sync_directory(self, source, dest, strategy, delete_extra)` 
    - `def get_statistics(self)` 
  - **class UnifiedStorageHub(BaseModule)** — 统一存储中枢 — 整合扫描/挂载/云盘/工作空间
    - `def __init__(self, default_workspace)` 
    - `def mount_local(self, path, label)` 
    - `def mount_usb(self, path, label)` 
    - `def mount_cloud_rclone(self, remote, remote_path, mount_point)` 
    - `def mount_cloud_webdav(self, url, username, password, mount_point)` 
    - `def unmount(self, mount_id)` 
    - `def list_all_mounts(self)` 
    - `def get_mount(self, mount_id)` 
    - `def find_usb_sticks(self)` 
    - `def read_file(self, mount_id, relative_path)` 
    - `def write_file(self, mount_id, relative_path, data)` 
    - `def copy_between(self, src_mount_id, src_path, dst_mount_id, dst_path)` 
    - ... 另 2 个方法

## `pipeline`  [pipeline, ⚠孤立, 355行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/distillation/alg3/distillation/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.distillation.alg3.distillation.pipeline`
  - **class ALG3DistillationPipeline(BaseModule)** — 
    - `def __init__(self, config)` 
    - `def initialize(self, existing_modules)` 
    - `def prepare_training_data(self, topics)` 
    - `def _generate_synthetic_example(self, topic)` 
    - `def distill_step(self, example)` 
    - `def _update_consciousness(self, embed)` 
    - `def run_epoch(self, dataset)` 
    - `def train(self, topics, epochs)` 
    - `def get_stats(self)` 
    - `def save_checkpoint(self, name)` 
    - `def load_checkpoint(self, name)` 
  - `def get_alg3_distillation_pipeline(config)` 

## `orchestrator`  [orchestrator, ⚠孤立, 352行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/unified/backup_storage/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.unified.backup_storage.orchestrator`
- 说明: 统一备份编排器 — 源码/权重/数据 三段分离备份 + 版本关联 + 镜像恢复
  - **class VersionManifest** — 版本对应关系 — 三段备份的索引文件
    - `def to_dict(self)` 
    - `def from_dict(cls, d)` 
    - `def summary(self)` 
  - **class UnifiedBackupOrchestrator(BaseModule)** — 三段分离备份 → 版本关联 → 镜像恢复
    - `def __init__(self)` 
    - `def _ensure_dirs(self)` 
    - `def _get_git_info()` 
    - `def _get_data_version()` — 基于关键数据文件的哈希生成版本号
    - `def _get_python_info()` 
    - `def _compute_component_checksums(self)` 
    - `def create_snapshot(self, label, mode, weights_snapshot_id, kg_slice_ids)` 
    - `def _snapshot_weights(self, manifest)` — 快照权重 — 兼容 data/weights 目录备份 (不依赖内部分模块API)
    - `def _snapshot_data(self, manifest)` — 快照数据 — 知识图谱+记忆+状态的增量备份
    - `def _archive_full(self, manifest)` 
    - `def _hash_manifest(self, manifest)` 
    - `def _save_manifest(self, manifest)` 
    - ... 另 4 个方法
  - `def demo_unified_backup()` 

## `bridge`  [bridge, ⚠孤立, 341行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/core/tianlao/dream/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.algorithms.tianlao.dream.bridge`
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

## `aligner`  [align, ⚠孤立, 336行]
- 物理位置: `systems/tiandao/L4_0_engines/world/spacetime/aligner.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.world.spacetime.aligner`
- 说明: 统一时空对齐管道 — 视频/音频/图表多源数据对齐
  - **class KalmanTracker(BaseModule)** — Kalman 滤波器轨迹平滑 — 对标 EMMA 视频处理管道
    - `def __init__(self, dt, process_noise, measurement_noise)` 
    - `def update(self, z)` — Kalman 滤波更新
    - `def state(self)` 
    - `def position(self)` 
    - `def velocity(self)` 
    - `def reset(self)` 
  - **class AudioToRPMConverter(BaseModule)** — 音频频率 → 转速推断 — 对标 EMMA 音频处理管道
    - `def __init__(self, alpha, beta)` 
    - `def extract_features(self, audio_segment, sample_rate)` — 从音频片段提取特征
    - `def get_rpm_sequence(self, audio, segment_size, sample_rate)` — 从完整音频流提取 RPM 序列
    - `def set_calibration(self, alpha, beta)` 
  - **class ChartCurveExtractor(BaseModule)** — 图表曲线提取 — 对标 EMMA 图表处理管道
    - `def __init__(self)` 
    - `def extract_curve(self, image, curve_color_rgb, tolerance, x_range, y_range)` — 从图表图像提取曲线数值序列
    - `def _color_mask(self, image, target_rgb, tolerance)` — 颜色容差掩码
  - **class SpaceTimeAligner(BaseModule)** — 统一时空对齐管道 — 对标 EMMA Unified Feature Pipeline
    - `def __init__(self, output_dim)` 
    - `def align_and_concatenate(self, video_trajectory, audio_features, chart_data, calibration_offsets)` — 对齐并拼接三通道数据到 100D 统一特征
    - `def _align_length(self, features, target_len)` — 将特征序列长度对齐到目标帧数
    - `def _align_chart_to_trajectory(self, chart, T, traj)` — 图表数值序列对齐到视频帧
    - `def _concatenate_features(self, traj, audio, chart)` — 拼接为 100D 特征 — 对标 EMMA 的空间编码
    - `def get_statistics(self)` 

## `manager`  [manager, 🔗被引用x2, 330行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/yolo/weight/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.yolo.weight.manager`
- 说明: YOLO权重管理器 — 自动发现+多版本共存+运行时切换+模型叠加+自动下载
  - **class WeightInfo** — 
    - `def to_dict(self)` 
  - **class YOLOWeightManager(BaseModule)** — YOLO权重管理器 — 自动发现+多版本管理+叠加+热更新
    - `def __new__(cls, *args, **kwargs)` 
    - `def __init__(self, weight_dir, auto_scan)` 
    - `def discover(self)` — 扫描权重目录, 自动注册所有发现的权重文件
    - `def _hash_file(self, path, block_size)` 
    - `def auto_select(self)` — 按优先级自动选择最优可用权重
    - `def get_model(self, weight_name)` — 获取YOLO模型实例。优先使用指定权重, 否则自动选择。
    - `def switch(self, weight_name)` — 运行时切换到指定权重版本
    - `def ensemble(self, weight_names, method)` — 多模型叠加/集成 — 加权融合检测 (WSD / NMS合并)
    - `def detect_ensemble(self, image, weight_names, method, conf, iou)` — 多模型叠加检测 — 并合所有模型的检测结果
    - `def ensure_available(self, weight_name)` — 确保权重可用, 不存在则自动下载
    - `def download_all(self)` — 下载所有权重注册表中的模型
    - `def download_and_hotswap(self, weight_name)` — 下载新权重并立即热切换
    - ... 另 7 个方法
  - `def _resolve_yolo_weight_dir()` 
  - `def _get_default_weight_dir()` 
  - `def __getattr__(name)` 
  - `def get_yolo_manager()` 
  - `def get_yolo_model(weight_name)` 
  - `def detect_with_best_yolo(image, conf)` — 使用最优模型检测, 返回(detections, model_name)

## `integration`  [integration, ⚠孤立, 324行]
- 物理位置: `common/L4_1_models/neural/model/subspace/integration.py`
- 完整模块路径: `common.L4_1_models.neural.model.subspace.integration`
- 说明: 模型-子空间集成层
  - **class SubspaceIntegratedModel(Module)** — 子空间集成模型包装器
    - `def __init__(self, base_model, model_type, modality, subspace)` 
    - `def forward(self, inputs, return_subspace)` — 前向传播
    - `def get_subspace_representation(self, inputs)` — 获取子空间表征
  - **class MultiModelSubspaceFusion(Module)** — 多模型子空间融合器
    - `def __init__(self, subspace)` 
    - `def register_model(self, model, model_id, modality)` — 注册模型到融合器
    - `def forward(self, inputs, model_ids)` — 融合多个模型的输出
    - `def _extract_tensor(self, output)` — 从模型输出中提取张量
  - **class ModelEnsembleWithSubspace(BaseModule)** — 基于通用子空间的模型集成
    - `def __init__(self, subspace)` 
    - `def add_model(self, model, model_id)` — 添加模型到集成系统
    - `def remove_model(self, model_id)` — 从集成系统中移除模型
    - `def ensemble_predict(self, inputs, aggregation)` — 集成预测
    - `def _compute_model_weight(self, model_id)` — 计算模型权重（可扩展为基于性能的权重）
    - `def _compute_ensemble_attention(self, predictions)` — 计算集成注意力权重
    - `def transfer_knowledge_between_models(self, source_model_id, target_model_id, source_input, target_input)` — 在模型之间迁移知识
    - `def align_models(self, model_ids, inputs)` — 对齐多个模型到子空间
    - `def _extract_tensor(self, output)` — 从模型输出中提取张量
  - `def integrate_model_with_subspace(model, model_type, modality, subspace)` — 将模型与通用子空间集成
  - `def create_subspace_ensemble(subspace)` — 创建基于子空间的模型集成系统

## `fusion_weight`  [fusion, 🔗被引用x1, 321行]
- 物理位置: `systems/tiandao/L4_1_models/core/fusion_weight.py`
- 完整模块路径: `systems.tiandao.L4_1_models.core.fusion_weight`
- 说明: FusionWeight - 动态多模态融合权重计算器（核心训练栈组件）
  - **class FusionWeightConfig** — FusionWeight 配置 - 通过配置文件驱动
  - **class _WeightAdapter(Module)** — 轻量级权重计算网络 - 为每个模态输出一个标量权重。
    - `def __init__(self, feature_dim, hidden_dim, n_modalities)` 
    - `def forward(self, features_per_modality)` — Args:
  - **class FusionWeight(Module)** — 动态多模态融合权重计算器。
    - `def __init__(self, config, **kwargs)` 
    - `def compute_weights(self, **features)` — 计算各模态的融合权重（返回 Python dict，便于日志/调试）。
    - `def _compute_weights_tensor(self, **features)` — 计算权重张量 [n_modalities] 或 [B, n_modalities]。
    - `def fuse_features(self, features, return_weights)` — 加权融合各模态特征。
    - `def register_modality(self, name)` — 动态注册新的模态（扩展系统时使用）。
    - `def get_weight_history(self)` — 返回权重历史（用于分析/调试/绘图）。
    - `def get_average_weights(self)` — 返回历史平均权重。
    - `def get_config(self)` 
    - `def get_trainable_params(self)` — 返回可训练参数数量。
    - `def _collect_features(self, **features)` — 收集与注册模态匹配的特征，未提供的用 None 填充。
    - `def _project_to_dim(tensor, target_dim)` — 将张量投影到 target_dim 维度（使用线性插值/截断/补零）。
    - `def extra_repr(self)` 
  - `def get_fusion_weight(config, **kwargs)` — 获取 FusionWeight 单例 - 供系统初始化和动态注入使用。
  - `def reset_fusion_weight()` — 重置单例 - 用于测试和重新初始化场景。

## `rsi_orchestrator`  [orchestrator, ⚠孤立, 321行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/orchestrators/rsi_orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.orchestrators.rsi_orchestrator`
- 说明: RSI 自进化编排器 — 沙盒 + 架构配置 + 模块 = 组合演化
  - **class RSIReport** — RSI 一次完整运行报告
    - `def to_dict(self)` 
    - `def save(self, path)` 
  - **class RSIOrchestrator(BaseModule)** — RSI 自进化编排器 — 沙盒+配置+模块=组合演化
    - `def __init__(self, config_path)` 
    - `def get_instance(cls)` 
    - `def run(self, population_size, generations, validate_in_sandbox, build_best, export_dir)` — 执行完整的 RSI 自进化
    - `def _build_and_compare(self, best, export_dir, timestamp)` — 尝试构建最优模型并与原模型对比
    - `def quick_validate(self, config_path)` — 快速验证一个架构配置的有效性（不演化）
    - `def run_consciousness_cycle(self, system, max_iterations)` — 与认知意识矩阵对接的 RSI 循环
    - `def run_connected_loop(self, interval_s, system)` — 后台持续 RSI 循环 — 与认知意识矩阵持续联动
    - `def _read_consciousness_state(self, system)` 
    - `def _read_cognitive_drift(self, system)` 
    - `def _inject_to_hilbert_if_available(self, system, result)` 
    - `def _feedback_to_verification(self, system, result)` — RSI 结果反馈到验证层
    - `def get_last_report(self)` 
    - ... 另 1 个方法
  - `def _load_yaml(path)` 

## `slice_manager`  [manager, ⚠孤立, 321行]
- 物理位置: `systems/tiandao/L4_0_engines/hardware/compute/slice_manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.hardware.compute.slice_manager`
- 说明: slice_manager.py — 天道系统分片切片管理器 v1.0
  - **class SliceManager(BaseModule)** — 分片切片管理器 — 模型按层分组，支持按需加载。
    - `def __init__(self, model, mode)` 
    - `def _estimate_available_memory(self)` — 估算可用内存 (MB)。
    - `def _build_layer_shard_map(self)` — 构建层名 → shard 的映射表。
    - `def _layer_matches_pattern(self, layer_name, pattern)` — 判断层名是否匹配模式。
    - `def _classify_layer(self, layer_name)` — 分类一个层。
    - `def _filter_state_dict(self, state_dict, shards)` — 根据 shard 集合过滤 state_dict。
    - `def load_all(self, checkpoint)` — 加载全部 shard (或根据内存预算决定)。
    - `def _load_single_shard(self, shard_name, checkpoint)` — 加载单个 shard。
    - `def load_core(self, checkpoint)` — 只加载核心层。
    - `def load_optional(self, feature, checkpoint)` — 按需加载可选层。
    - `def get_loaded_shards(self)` 
    - `def get_loaded_layers(self)` 
    - ... 另 8 个方法
  - `def save_core_slices(model, checkpoint)` — 保存模型的核心分片。
  - `def load_incremental(model, checkpoint, mode)` — 增量加载模型 (核心优先，可选按需)。

## `registry`  [registry, ⚠孤立, 321行]
- 物理位置: `systems/tiandao/L4_0_engines/knowledge/api/endpoint/registry.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.knowledge.api.endpoint.registry`
- 说明: APIRegistry — 统一 API 端点注册表
  - **class EndpointEntry** — 
  - **class APIRegistry** — 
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

## `consolidation_pipeline`  [pipeline, ⚠孤立, 319行]
- 物理位置: `common/L4_1_models/dream/variants/consolidation_pipeline.py`
- 完整模块路径: `common.L4_1_models.dream.variants.consolidation_pipeline`
  - **class DreamPhase(Enum)** — 
  - **class MemoryCandidate** — 
    - `def to_dict(self)` 
  - **class PhaseSignal** — 
    - `def to_dict(self)` 
  - **class DreamConsolidationPipeline(BaseModule)** — 
    - `def __init__(self, signal_weights, thresholds, lookback_days, max_candidates, dream_topology, consciousness_clock)` 
    - `def _compute_relevance(self, candidate)` 
    - `def _compute_frequency(self, candidate)` 
    - `def _compute_query_diversity(self, candidate)` 
    - `def _compute_recency(self, candidate)` 
    - `def _compute_consolidation(self, candidate)` 
    - `def _compute_conceptual_richness(self, candidate)` 
    - `def compute_deep_score(self, candidate)` 
    - `def should_promote(self, candidate)` 
    - `def light_phase(self, recent_entries)` 
    - `def rem_phase(self, recall_entries)` 
    - `def deep_phase(self)` 
    - ... 另 5 个方法
  - `def _jaccard_similarity(a, b)` 
  - `def _concept_density(tags, content)` 
  - `def _cosine_similarity(vec_a, vec_b)` 

## `adapter`  [adapter, 🔗被引用x2, 317行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/sandbox/smolvm/sandbox/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.sandbox.smolvm.sandbox.adapter`
  - **class SmolvmSandboxConfig** — 
    - `def to_smolfile(self)` 
    - `def to_cli_flags(self)` 
  - **class SmolvmExecutionResult** — 
    - `def to_dict(self)` 
  - **class SmolvmPackResult** — 
    - `def to_dict(self)` 
  - **class SmolvmSandboxAdapter(BaseModule)** — 
    - `def __init__(self, smolvm_path, output_dir, default_image, auto_install)` 
    - `def _check_available(self)` 
    - `def is_available(self)` 
    - `def run_ephemeral(self, command, config, task_id)` 
    - `def _run_real_ephemeral(self, cfg, command, tid, t0)` 
    - `def _run_mock_ephemeral(self, cfg, command, tid, t0)` 
    - `def run_persistent(self, vm_name, command, config, init)` 
    - `def _run_real_persistent(self, vm_name, command, cfg, tid, t0)` 
    - `def stop_vm(self, vm_name)` 
    - `def pack_workload(self, pack_name, image, entrypoint, init_commands)` 
    - `def generate_smolfile(self, name, config)` 
    - `def sandbox_for_spatialclaw(self, code, timeout_ms)` 
    - ... 另 3 个方法

## `supercomputer_adapter`  [adapter, ⚠孤立, 316行]
- 物理位置: `systems/tiandao/L4_0_engines/hardware/compute/supercomputer_adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.hardware.compute.supercomputer_adapter`
- 说明: 超级计算机适配器 — 分离架构→HPC分布式节点的硬件抽象层
  - **class PartitionStrategy(Enum)** — 
  - **class NodeRole(Enum)** — 
  - **class NodePartition** — 
  - **class ClusterTopology** — 
  - **class NodePartitioner(BaseModule)** — 节点分区器 — 将13个认知模块按三种策略映射到超算节点
    - `def __init__(self, total_nodes, cores_per_node, ram_per_node_mb, fs_type, fs_mount, interconnect)` 
    - `def build_topology(self, enabled_modules)` 
    - `def _parse_node_count(self, node_range)` 
    - `def route(self, shard_key, partition)` 
    - `def get_node_list(self, partition)` 
    - `def _parse_node_range_start(self, node_range)` 
    - `def get_statistics(self)` 
  - **class SupercomputerAdapter(BaseModule)** — 超算硬件抽象层 — 分布式FS桥接 + 拓扑感知 + SLURM/PBS作业生成
    - `def __init__(self, partitioner, orchestrated_by, fs_mount)` 
    - `def init_bridge(self)` 
    - `def get_bridge(self)` 
    - `def generate_slurm_script(self, job_name, output_dir, enable_modules, walltime, partition, account)` 
    - `def generate_pbs_script(self, job_name, output_dir, enable_modules, walltime, queue)` 
    - `def health_check(self)` 
    - `def get_statistics(self)` 
  - **class SuperDeployOrchestrator(BaseModule)** — 超算一键部署编排器
    - `def __init__(self, total_nodes, orchestrated_by, fs_mount, auto_submit)` 
    - `def deploy(self, enable_modules)` 
    - `def get_statistics(self)` 
  - `def deploy_to_supercomputer(total_nodes, orchestrated_by, fs_mount)` — 一键部署到超算

## `pipeline`  [pipeline, 🔗被引用x2, 304行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/output/unified/output/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.output.unified.output.pipeline`
- 说明: UnifiedOutputPipeline — 统一输出管道
  - **class OutputScenario(str, Enum)** — 
  - **class UnifiedOutputResult** — 
    - `def to_dict(self)` 
  - **class TextOutputAdapter(BaseModule)** — 文字输出适配器
    - `def __init__(self)` 
    - `def ncv(self)` 
    - `def output_validator(self)` 
    - `def make_executor(self, decoder_fn)` 
    - `def make_sensor(self)` 
    - `def make_plan(self, text_prompt, active_entity, energy, concept)` 
    - `def validate_output(self, text, active_entity, concept, energy)` 
  - **class SpeechOutputAdapter(BaseModule)** — 语音输出适配器
    - `def __init__(self)` 
    - `def tts(self)` 
    - `def state_matcher(self)` 
    - `def make_executor(self)` 
    - `def make_sensor(self, audio_analyzer)` 
    - `def make_plan(self, text, wave_params, energy)` 
    - `def validate_voice(self, text, energy, actual_params)` 
  - **class ActionOutputAdapter(BaseModule)** — 实体操作适配器
    - `def make_plan(name, actions, goal)` 
  - **class EmbodyOutputAdapter(BaseModule)** — 具身感知适配器
    - `def __init__(self, cognitive_kernel)` 
    - `def make_deviation_callback(self)` 
    - `def make_plan(name, actions, goal)` 
  - **class NetworkOutputAdapter(BaseModule)** — 网络请求适配器
    - `def __init__(self, max_retries)` 
    - `def make_executor(self, request_fn)` 
    - `def make_sensor(self)` 
    - `def make_plan(self, url, method, payload, expected_schema)` 
  - **class UnifiedOutputPipeline(BaseModule)** — 统一输出管道 — 5种输出场景一键接入
    - `def __init__(self, cognitive_kernel, world_model)` 
    - `def text(self, prompt, decoder_fn, active_entity, concept, energy)` 
    - `def speech(self, text, wave_params, energy)` 
    - `def action(self, name, actions, goal, executor, sensor_reader)` 
    - `def embody(self, name, actions, goal, executor, sensor_reader)` 
    - `def network(self, url, method, payload, request_fn)` 
    - `def run(self, scenario, plan, executor, sensor_reader, **kwargs)` 
  - `def get_unified_output_pipeline()` 

## `manager`  [manager, ⚠孤立, 300行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/monitoring/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.monitoring.manager`
- 说明: 监控管理器
  - **class ResourceUsage** — 资源使用情况数据类
  - **class TaskPerformance** — 任务性能数据类
  - **class MonitoringManager(BaseModule)** — 监控管理器
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化监控管理器
    - `async def _monitoring_loop(self)` — 监控循环
    - `async def _collect_resource_usage(self)` — 收集资源使用情况
    - `async def record_task_performance(self, task_id, task_type, priority, start_time, end_time, status, error)` — 记录任务性能
    - `async def get_resource_usage(self, minutes)` — 获取指定时间范围内的资源使用情况
    - `async def get_task_performance(self, minutes)` — 获取指定时间范围内的任务性能
    - `async def get_system_status(self)` — 获取系统状态
    - `async def get_performance_stats(self)` — 获取性能统计信息
    - `async def shutdown(self)` — 关闭监控管理器
  - `def get_monitoring_manager()` — 获取监控管理器实例

## `orchestrator`  [orchestrator, ⚠孤立, 291行]
- 物理位置: `systems/tiandao/L4_0_engines/research/godel/agent/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.godel.agent.orchestrator`
- 说明: Gödel Agent — 决策引擎 + 完整 Agent 编排
  - **class GödelDecisionEngine(BaseModule)** — 决策函数 f: 基于当前状态 (π, I, r, g) 决定下一步动作
    - `def __init__(self, inspector, updater)` 
    - `def decide(self, snapshot)` — 基于当前状态快照，决定一系列修改动作
    - `def execute(self, action)` — 执行单个修改动作
  - **class GödelAgent(BaseModule)** — 完整的自指智能体 — 论文 §3-4 的实现
    - `def __init__(self, orchestrator_ref)` 
    - `def cycles_completed(self)` — 属性：已完成的自改进循环次数
    - `def decide_and_update(self, current_loss, max_actions)` — 执行一次完整的自改进循环 (对应 paper Algorithm 1):
    - `def recursive_self_improve(self, initial_loss, max_depth, actions_per_round)` — 递归自我改进: 每次改进后，用新的 (π, I) 再次尝试改进
    - `def _soft_revert(self)` — 软回退: 把最近一次修改的参数恢复旧值
    - `def stats(self)` 
    - `def human_report(self)` — 生成结构化的自改进状态报告

## `model_registry`  [registry, ⚠孤立, 291行]
- 物理位置: `systems/tiandao/L4_1_models/base/registry/model_registry.py`
- 完整模块路径: `systems.tiandao.L4_1_models.base.registry.model_registry`
- 说明: 模型注册文件 - 基于配置文件的动态模型注册系统
  - `def import_class(module_path, class_name)` — 动态导入类
  - `def register_model_from_config(model_config)` — 根据配置注册单个模型
  - `def get_dependency_order(model_configs)` — 根据依赖关系计算模型注册顺序
  - `def register_models_from_config(config_path)` — 从配置文件注册所有模型
  - `def register_models()` — 注册所有模型组件（兼容旧接口）
  - `def _register_models_fallback()` 
  - `def get_registered_model_types()` — 获取所有注册的模型类型
  - `def is_model_registered(model_type)` — 检查模型是否已注册
  - `def get_model_info(model_type)` — 获取模型信息
  - `def get_all_model_info()` — 获取所有模型信息

## `adapter`  [adapter, ⚠孤立, 286行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/pe_field/pe/field/cognitive/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.pe_field.pe.field.cognitive.adapter`
- 说明: PE-Field 认知矩阵适配器 — 连续时空编码注入认知意识矩阵
  - **class PEFieldCognitiveAdapter(BaseModule)** — PE-Field 认知矩阵适配器 — 连续时空编码桥
    - `def __init__(self, consciousness_matrix, use_pe_field, time_output_dim, spatial_output_dim, time_hidden_dim, spatial_hidden_dim, pe_field_variant)` — Args:
    - `def encode_time(self, t)` — 连续时间编码 — 替换离散时间步索引
    - `def encode_time_range(self, t_start, t_end, n_steps)` — 编码时间范围 — 用于初始化矩阵时间轴
    - `def encode_time_batch(self, ts)` — 批量时间编码
    - `def encode_spatial_grid(self, grid_h, grid_w)` — 连续空间网格编码 — 替换固定分辨率 one-hot 索引
    - `def encode_spatial_point(self, x, y)` — 单点空间编码 — 对标亚像素精度
    - `def inject_time_encoding(self, time_t, time_steps)` — 注入连续时间编码到认知矩阵时间轴
    - `def inject_spatial_encoding(self, grid_h, grid_w)` — 注入连续空间编码到认知矩阵空间网格
    - `def inject_continuous_state(self, time_t, spatial_coords, sensory_input, attention)` — 一次性注入连续时空 + 更新认知矩阵
    - `def _build_spatial_coords(self, h, w)` — 构建归一化空间坐标网格
    - `def _sinusoidal_time(self, t)` — 传统正弦时间编码 (回退方案)
    - `def _sinusoidal_2d(self, x, y)` — 传统 2D 正弦空间编码 (回退方案)
    - ... 另 2 个方法

## `integration`  [integration, ⚠孤立, 286行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/event/attention/integration.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.event.attention.integration`
  - **class EventAttentionResult** — 事件注意力结果
  - **class EventAttentionIntegrator(BaseModule)** — 事件系统与自注意力模块集成器
    - `def __init__(self, attention_model)` — 初始化事件注意力集成器
    - `def event_to_embedding(self, event)` — 将事件转换为嵌入向量
    - `def process_events(self, events, query_event)` — 使用自注意力处理事件
    - `def _simple_attention(self, query, key)` — 简单的注意力计算
    - `def clear_cache(self)` — 清除嵌入缓存
  - **class EventSystemWithAttention(BaseModule)** — 带注意力机制的事件系统
    - `def __init__(self, event_axis, attention_model)` — 初始化带注意力机制的事件系统
    - `def get_relevant_events(self, query_event, top_k)` — 获取与查询事件相关的事件
    - `def get_events_by_context(self, context_vector, top_k)` — 根据上下文向量获取相关事件
    - `def process_event_stream(self, event_stream, window_size)` — 处理事件流
    - `def get_event_context(self, event_id)` — 获取事件的上下文向量
    - `def detect_event_clusters(self, threshold)` — 检测事件簇
    - `def predict_event_trends(self, lookahead)` — 预测事件趋势
  - `def test_event_attention_integration()` — 测试事件系统与自注意力模块的集成

## `cognitive_bridge`  [bridge, ⚠孤立, 285行]
- 物理位置: `common/L4_1_models/liquid/variants/cognitive_bridge.py`
- 完整模块路径: `common.L4_1_models.liquid.variants.cognitive_bridge`
  - **class SpikeEvent** — 
  - **class EntityState** — 
  - **class LateralConnectionMatrix(BaseModule)** — 
    - `def __init__(self, entity_dim, relation_dim)` 
    - `def initialize_connections(self, net_type)` 
    - `def propagate(self, entity_activations)` 
    - `def stdp_update(self, pre_spikes, post_spikes, dt)` 
    - `def apply_homeostasis(self, target_rate, homeo_lr)` 
    - `def get_adjacency_stats(self)` 
    - `def get_top_connections(self, top_k)` 
  - **class MembranePotentialDynamics(BaseModule)** — 
    - `def __init__(self, entity_dim, state_dim, threshold, tau_m, tau_ref)` 
    - `def inject_current(self, external_input)` 
    - `def inject_lateral(self, lateral_signal, scale)` 
    - `def step(self, dt)` 
    - `def get_spike_vector(self)` 
    - `def get_firing_rates(self, window)` 
    - `def get_state_snapshot(self)` 
    - `def reset(self)` 
  - **class LiquidCognitiveBridge(BaseModule)** — 
    - `def __init__(self, entity_dim, state_dim, relation_dim)` 
    - `def bind_cognitive_matrix(self, matrix)` 
    - `def bind_concept_storage(self, storage)` 
    - `def bind_concept_hardening(self, hardening)` 
    - `def register_concept_entity(self, entity_idx, concept_name)` 
    - `def extract_matrix_signal(self)` 
    - `def push_matrix_update(self, entity_activations)` 
    - `def push_concept_storage_update(self)` 
    - `def tick(self, external_input)` 
    - `def get_liquid_state(self)` 
    - `def reset(self)` 

## `cortical_adapter`  [adapter, ⚠孤立, 285行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/wave/cortical_adapter.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.wave.cortical_adapter`
  - **class CorticalWaveBeltAdapter(BaseModule)** — 
    - `def __init__(self, wave_belt, spatial_grid, action_executor, consciousness_matrix)` 
    - `def tick(self, eeg_signal, force_phase, reaction_time_ms)` 
    - `def _auto_phase_cycle(self)` 
    - `def _track_propagation(self, state)` 
    - `def get_propagation_mode(self)` 
    - `def get_propagation_description(self)` 
    - `def get_propagation_speed_avg(self)` 
    - `def dispatch_plugin_by_wave(self, plugin_name, data)` 
    - `def get_propagation_statistics(self)` 
    - `def inject_to_cognitive_matrix(self)` 
    - `def run_simulation(self, n_frames, return_history)` 
    - `def benchmark_paper_replication(self, n_subjects, n_trials_per)` 
    - ... 另 1 个方法

## `integrator`  [integration, ⚠孤立, 283行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/cross/layer/integrator.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.cross.layer.integrator`
  - **class CrossLayerRouter(Module)** — 跨层次智能路由器
    - `def __init__(self, hidden_dim, num_layers)` 
    - `def forward(self, layer_features, source_layer)` — 智能路由信息到其他层
  - **class DynamicIntegrationNetwork(Module)** — 动态整合网络
    - `def __init__(self, hidden_dim, num_layers)` 
    - `def forward(self, layer_features)` — 动态整合各层特征
  - **class HierarchicalAttention(Module)** — 层次注意力机制
    - `def __init__(self, hidden_dim, num_layers)` 
    - `def forward(self, layer_features, query)` — 层次注意力计算
  - **class CrossLayerIntegrator(BaseModule)** — 跨层次整合器
    - `def __init__(self, hidden_dim, num_layers)` 
    - `def route_information(self, layer_features, source_layer)` — 智能路由信息
    - `def integrate_features(self, layer_features)` — 动态整合特征
    - `def query_hierarchy(self, layer_features, query)` — 查询层次结构
    - `def process_hierarchical_data(self, hierarchical_data)` — 处理层次化数据
    - `def _get_layer_id(self, layer_name)` — 将层名转换为层ID
  - `def main()` — 测试跨层次整合器

## `adapter`  [adapter, 🔗被引用x1, 279行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/digital/human/presentation/adapter.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.digital.human.presentation.adapter`
  - **class MeshDeformationParams** — 
    - `def to_arface_dict(self)` 
    - `def to_duix_dict(self)` 
  - **class DigitalHumanPresentationAdapter(BaseModule)** — 
    - `def __init__(self, self_avatar, emotion_modulator, lip_sync_mapper, duix_compatible, fps)` 
    - `def read_and_derive(self, system)` 
    - `def state_to_mesh_deformation(self, state, emotion_profile)` 
    - `def apply_lip_sync_to_mesh(self, mesh, viseme_frame)` 
    - `def prepare_text_presentation(self, text, system)` 
    - `def step_frame(self)` 
    - `def render_presentation_loop(self, text, system, n_frames)` 
    - `def cognitive_state_to_duix_manifest(self, system)` 
    - `def benchmark_full_pipeline(self, texts)` 
    - `def get_statistics(self)` 

## `pipeline`  [pipeline, 🔗被引用x3, 275行]
- 物理位置: `systems/tiandao/L4_0_engines/evolution/self_evolving/self/evolving/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.evolution.self_evolving.self.evolving.pipeline`
- 说明: 天道自演化架构 — 训练管道与自组织系统
  - **class TrainingLogReplay(BaseModule)** — 权重不是固定文件 — 是 seed + 训练日志重放的结果。
    - `def __init__(self, data_dir)` 
    - `def init_seed(self, seed, model_params)` 
    - `def load_log(self)` 
    - `def log_step(self, loss, model, self_p, entropy, n_concepts, grad_norm, lr, concepts_added, text)` 
    - `def verify_integrity(self, model, at_step)` 
    - `def get_seed(self)` 
    - `def _compute_checksum(self, model)` 
  - **class WeightStackPipeline(BaseModule)** — 每次训练产出的权重 → 清洗 → 与历史权重合并 → 格式验证 → 重新加载
    - `def __init__(self, model, replay)` 
    - `def capture_baseline(self)` 
    - `def _shape_verify(self, weights)` 
    - `def _format_check(self, weights)` 
    - `def clean_and_merge(self, current_weights, history_weights, strategy, prune_threshold)` — 训练后权重清洗 + 历史叠加 + 验证 + 回写模型
    - `def get_stats(self)` 
  - **class SelfOrganizingSystem(BaseModule)** — 不固定的系统管道 — 按硬件 + Born 分布动态决定哪些管道运行。
    - `def __init__(self, hardware, H)` 
    - `def _detect_hardware()` 
    - `def organize(self)` 
    - `def _enable_if_born_ok(self, pipe_name)` 
    - `def get_topology(self)` 
    - `def heartbeat(self)` 

## `manager`  [manager, 🔗被引用x5, 274行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/tasks/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.tasks.manager`
- 说明: 任务管理器
  - **class TaskStatus(Enum)** — 任务状态枚举
  - **class Task** — 任务数据类
    - `def to_dict(self)` — 转换为字典
  - **class TaskManager(BaseModule)** — 任务管理器
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化任务管理器
    - `async def create_task(self, task_type, data, priority)` — 创建任务
    - `async def get_task(self, task_id)` — 获取任务
    - `async def get_tasks(self, status, task_type)` — 获取任务列表
    - `async def update_task_status(self, task_id, status)` — 更新任务状态
    - `async def update_task_progress(self, task_id, progress)` — 更新任务进度
    - `async def set_task_result(self, task_id, result)` — 设置任务结果
    - `async def set_task_error(self, task_id, error)` — 设置任务错误
    - `async def cancel_task(self, task_id)` — 取消任务
    - `async def get_task_stats(self)` — 获取任务统计
    - `async def cleanup_tasks(self, keep_recent)` — 清理任务记录
    - ... 另 4 个方法
  - `def get_task_manager()` — 获取任务管理器实例

## `orchestrator`  [orchestrator, ⚠孤立, 267行]
- 物理位置: `systems/tiandao/L4_0_engines/evolution/ai/safety/constraint/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.evolution.ai.safety.constraint.orchestrator`
  - **class SafetyAlertLevel(Enum)** — 
  - **class SafetyIncident** — 
    - `def to_dict(self)` 
  - **class AISafetyConstraintOrchestrator(BaseModule)** — 
    - `def __init__(self)` 
    - `def bind_security_orchestra(self, orchestra)` 
    - `def bind_evolution_pipeline(self, pipeline)` 
    - `def bind_consciousness(self, consciousness)` 
    - `def bind_value_imprint(self, imprint)` 
    - `def evaluate_command(self, command, context)` 
    - `def execute_code(self, code, context, allow_self_modify)` 
    - `def check_evolution_step(self, dimension, delta, metadata)` 
    - `def begin_evolution_cycle(self)` 
    - `def end_evolution_cycle(self)` 
    - `def tick(self, danger_signal)` 
    - `def emergency_shutdown(self, reason)` 
    - ... 另 9 个方法

## `patch_manager`  [manager, ⚠孤立, 267行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/patching/patch_manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.patching.patch_manager`
  - **class PatchManager(BaseModule)** — 
    - `def __init__(self)` 
    - `def create_function_patch(self, function_name, patch_code, insertion_point, description)` 
    - `def create_parameter_patch(self, module, parameter, new_value, description)` 
    - `def create_code_injection_patch(self, target_file, code_snippet, position, description)` 
    - `def create_constraint_patch(self, module, parameter, constraint, description)` 
    - `def apply_patches_to_rna(self, rna)` 
    - `def apply_patches_to_gene_sequence(self, gene_sequence)` 
    - `def generate_patch_from_diagnosis(self, diagnosis)` 
    - `def generate_patches_from_anomaly(self, anomaly)` 
    - `def get_patch_summary(self)` 
    - `def validate_patch(self, patch)` 
    - `def clear_patches(self)` 
    - ... 另 1 个方法
  - `def _build_diagnosis_rules()` 

## `orchestrator`  [orchestrator, ⚠孤立, 263行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/research/integration/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.research.integration.orchestrator`
- 说明: 天道系统 - 研究整合总控模块
  - **class SystemStatus(Enum)** — 系统状态
  - **class IntegrationProject** — 整合项目
  - **class ResearchIntegrationOrchestrator(BaseModule)** — 研究整合编排器
    - `def __init__(self, config)` 
    - `def _init_subsystems(self)` — 初始化子系统
    - `def create_integration_project(self, project_name, project_description, research_description, source)` — 创建整合项目
    - `def get_project_plan(self, project_id)` — 获取项目计划
    - `def start_implementation(self, project_id)` — 开始实施
    - `def _get_next_steps(self, project)` — 获取下一步
    - `def update_project_progress(self, progress_delta, notes, project_id)` — 更新项目进度
    - `def get_dashboard(self)` — 获取整合仪表板
    - `def _update_status(self, new_status)` — 更新系统状态
    - `def get_orchestrator_status(self)` — 获取编排器状态
  - `def integrate_research(research_description, source, project_name)` — 一站式研究整合

## `model_router`  [router, ⚠孤立, 262行]
- 物理位置: `systems/tiandao/L4_1_models/base/routing/model_router.py`
- 完整模块路径: `systems.tiandao.L4_1_models.base.routing.model_router`
- 说明: 模型分工路由器 - 基于配置的动态任务路由系统
  - **class ModelRouterTaskType(Enum)** — 任务类型枚举
  - **class ModelRouter(BaseModule)** — 模型分工路由器
    - `def __init__(self)` 
    - `def load_config(self)` — 加载路由配置
    - `def _build_routing_from_registry(self)` — Build routing config dynamically from registered models.
    - `def get_routing_strategy(self, task_type)` — 获取指定任务类型的路由策略
    - `def select_model(self, task_type, inputs)` — 根据任务类型选择最合适的模型
    - `def route_task(self, task_type, inputs, **kwargs)` — 路由任务到合适的模型处理
    - `def _enhance_with_subspace(self, model_id, result)` — 使用通用子空间增强结果
    - `def get_available_models(self, task_type)` — 获取指定任务类型可用的模型列表
    - `def get_integration_settings(self)` — 获取集成策略设置
  - **class TaskDispatcher(BaseModule)** — 任务调度器 - 负责解析任务、选择路由、分配模型执行
    - `def __init__(self)` 
    - `def dispatch(self, task_description, inputs, **kwargs)` — 调度任务
    - `def _parse_task_type(self, description)` — 根据任务描述解析任务类型
  - `def route_task(task_type, inputs, **kwargs)` — 便捷函数：路由任务
  - `def dispatch_task(task_description, inputs, **kwargs)` — 便捷函数：调度任务
  - `def get_model_router()` — 获取模型路由器单例实例

## `gate`  [gate, ⚠孤立, 261行]
- 物理位置: `systems/tiandao/L4_0_engines/research/multimodal/uncertainty/gate.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.multimodal.uncertainty.gate`
- 说明: 多模态不确定性门控 — 对标 EMMA 的三通道互补盲区机制
  - **class ModalityUncertaintyEstimator(BaseModule)** — 单模态不确定性估计器
    - `def __init__(self, dim, history_size)` 
    - `def estimate(self, feature)` — 估计当前特征向量的不确定性
  - **class MultimodalUncertaintyGate(BaseModule)** — 多模态不确定性门控 — 对标 EMMA 三通道互补
    - `def __init__(self, modalities, dim, base_weights)` 
    - `def compute_weights(self, features)` — 计算各模态的自适应权重
    - `def fuse(self, features)` — 加权融合多模态特征
    - `def get_blind_spot_map(self, features)` — 输出盲区地图 — 哪些模态在当前场景下不可靠
    - `def adapt_base_weights(self, features, lr)` — 自适应调整基础权重 — 长期学习各模态的可靠性
    - `def _detect_cross_modal_conflict(self, features, weights)` — 检测模态间信号冲突
    - `def _normalize_feature(self, f)` 
    - `def get_statistics(self)` 

## `signal_pipeline`  [pipeline, 🔗被引用x1, 258行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/temporal/signal_pipeline.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.temporal.signal_pipeline`
- 说明: 天道信号处理管线 — 参考 DS4Windows OneEuroFilter + Debouncer + 状态机模式
  - **class SignalStage(ABC, BaseModule)** — 信号管线段基类 — 每个段都是可拔插的
    - `def __init__(self, name, enabled)` 
    - `def process(self, value)` 
    - `def __call__(self, value)` 
    - `def reset(self)` 
    - `def stats(self)` 
  - **class SignalPipeline(BaseModule)** — 可组合的信号处理管线 (DS4Windows: Input -> Filter1 -> ... -> FilterN -> Output)
    - `def __init__(self, stages, name)` 
    - `def add_stage(self, stage, position)` 
    - `def remove_stage(self, name)` 
    - `def __call__(self, value)` 
    - `def reset(self)` 
    - `def stats(self)` 
    - `def __repr__(self)` 
  - **class EMAFilter(SignalStage)** — 指数移动平均 — 削除高频抖动
    - `def __init__(self, alpha, name)` 
    - `def process(self, value)` 
    - `def reset(self)` 
  - **class OneEuroFilter(SignalStage)** — 自适应低通滤波器 — 低频信号响应快, 高频信号削减强
    - `def __init__(self, min_cutoff, beta, d_cutoff, name)` 
    - `def _alpha(self, cutoff, dt)` 
    - `def _smooth_scalar(self, value, prev, alpha)` 
    - `def _smooth_array(self, value, prev, alpha)` 
    - `def process(self, value)` 
    - `def reset(self)` 
  - **class DebounceFilter(SignalStage)** — 按键消抖 — 状态必须持续 N 个采样周期才生效
    - `def __init__(self, window, mode, threshold, name)` 
    - `def process(self, value)` 
    - `def reset(self)` 
  - **class DeadZoneFilter(SignalStage)** — 死区 — 绝对值<阈值的信号归零
    - `def __init__(self, threshold, name)` 
    - `def process(self, value)` 
  - **class ThrottleFilter(SignalStage)** — 节流 — 防止高频调用 (等效 DS4Windows 中的 Task.Delay 限流)
    - `def __init__(self, min_interval_ms, name)` 
    - `def process(self, value)` 
    - `def reset(self)` 
  - **class SignalPipelineFactory(BaseModule)** — 参考 DS4Windows InputDeviceFactory — 根据场景返回预优化管线
    - `def for_flow_field()` — FlowToActionMapper 用: EMA平滑 + 死区消除 + 防抖
    - `def for_triple_gap()` — TripleEvaluator 用: EMA平滑 + 滞后防振荡
    - `def for_convergence()` — ConvergenceMonitor 用: OneEuro + 持续防抖
    - `def for_cognitive_state()` — 认知状态用: EMA + 节流
    - `def for_gyro_motion()` — 六轴运动数据用: OneEuro (复刻 DS4Windows DSU 处理)
  - **class DeltaChangeDetector(BaseModule)** — 检测信号是否发生显著变化 — 避免无效更新
    - `def __init__(self, threshold, history)` 
    - `def has_changed(self, value)` 
    - `def update_if_changed(self, value)` 
    - `def reset(self)` 
  - **class ConcurrentCognitiveState(BaseModule)** — 线程安全认知状态容器 (参考 DS4Windows ReaderWriterLockSlim)
    - `def __init__(self, **initial_state)` 
    - `def get_snapshot(self)` 
    - `def get(self, key, default)` 
    - `def update(self, updates)` — 更新状态, 返回是否有显著变化
    - `def version(self)` 
    - `def energy(self)` 
    - `def attention(self)` 
    - `def entropy(self)` 
    - `def clarity(self)` 
    - `def painting_gap(self)` 
    - `def __repr__(self)` 

## `adapter`  [adapter, ⚠孤立, 258行]
- 物理位置: `systems/tiandao/L4_0_engines/research/msa/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.msa.adapter`
- 说明: MSA Tiandao 适配器 — ⚠️ 已废弃
  - **class MSAStats** — MSA 统计 — 对标 MSA 论文的性能数据
    - `def to_dict(self)` 
    - `def to_cognitive_injection(self)` — 转换为认知矩阵注入格式 — 对标三线验证
  - **class MSAAdapter(BaseModule)** — MSA 适配器 — 将 Tiandao 注意力桥接到 MSA 双 Branch 稀疏管道
    - `def __init__(self, mode, block_size, topk, n_query_heads, n_kv_heads, head_dim, score_mode)` — Args:
    - `def wrap_attention(self, attention_layer)` — 包装 Tiandao 注意力层
    - `def forward(self, x, K, V, gqa_group_ids, use_sparse, return_stats, **kwargs)` — MSA 前向 — 对标 MSA 的双 Branch 管道
    - `def benchmark_msa_vs_dense(self, n_tokens, dim_q, dim_kv, n_trials)` — 基准测试: MSA 稀疏 vs 全注意力
    - `def get_statistics(self)` 

## `adapter`  [adapter, ⚠孤立, 258行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/automation/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.automation.adapter`
- 说明: 自动化适配器
  - **class AutomationAdapter(BaseModule)** — 自动化适配器
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化自动化适配器
    - `async def execute_automation_task(self, task_type, data)` — 执行自动化任务
    - `async def _execute_update_check(self, data)` — 执行更新检查
    - `async def _execute_update_download(self, data)` — 执行更新下载
    - `async def _execute_update_install(self, data)` — 执行更新安装
    - `async def _execute_version_rollback(self, data)` — 执行版本回滚
    - `async def _execute_system_scan(self, data)` — 执行系统扫描
    - `async def _execute_dependency_check(self, data)` — 执行依赖检查
    - `async def get_automation_status(self)` — 获取自动化系统状态
    - `async def shutdown(self)` — 关闭自动化适配器
  - `def get_automation_adapter()` — 获取自动化适配器实例

## `config_manager`  [manager, 🔗被引用x3, 254行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/core/config_manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.core.config_manager`
- 说明: STC配置管理器
  - **class STCConfigManager(BaseModule)** — STC配置管理器
    - `def __init__(self)` 
    - `async def load_config(self)` — 加载配置
    - `def _load_config_file(self, file_path)` — 加载单个配置文件,支持JSON和YAML格式
    - `async def load_configs_iteratively(self, config_files, merge_strategy)` — 迭代加载多个配置文件,支持叠加合并
    - `def _merge_config(self, new_config, strategy)` — 合并配置
    - `def _deep_merge(self, dest, src)` — 深度合并配置
    - `async def save_config(self)` — 保存配置
    - `def get_config(self, key, default)` — 获取配置
    - `def set_config(self, key, value)` — 设置配置
    - `def get_execution_config(self)` — 获取执行配置
    - `def get_tasks_config(self)` — 获取任务配置
    - `def get_templates_config(self)` — 获取模板配置
    - ... 另 4 个方法
  - `def get_config_manager()` — 获取配置管理器实例

## `pipeline`  [pipeline, ⚠孤立, 253行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/refine/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.refine.pipeline`
- 说明: 参数提纯流水线 — 分片→剪枝→量化→压缩 四阶段闭环
  - **class RefineConfig** — 
  - **class RefineReport** — 
  - **class RefinePipeline(BaseModule)** — 参数提纯流水线编排器
    - `def __init__(self, config, project_root)` 
    - `def scan(self)` 
    - `def shard(self, module_name, weights)` 
    - `def prune(self, weights)` 
    - `def quantize(self, weights)` 
    - `def compress(self, weights)` 
    - `def run(self, direct_weights)` 
    - `def _save_version(self, report)` 
    - `def load_refined(self, module_name, names)` — 加载精炼权重
    - `def has_refined(self)` 

## `manager`  [manager, ⚠孤立, 252行]
- 物理位置: `systems/tiandao/L4_0_engines/desktop/services/data/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.desktop.services.data.manager`
  - **class DataManager(BaseModule)** — 数据管理类,实现双重存储和版本控制
    - `def __init__(self, service_name)` 
    - `def _generate_timestamp(self)` — 生成时间戳
    - `def _generate_filename(self, data_type, version, extension)` — 生成文件名
    - `def _calculate_hash(self, data)` — 计算数据哈希值
    - `def _update_version_history(self, version, files, changes)` — 更新版本历史记录
    - `def save_data(self, data_type, data, version, extension, changes)` — 保存数据到双重存储位置
    - `def read_data(self, filename, data_type)` — 读取数据
    - `def get_version_history(self)` — 获取版本历史记录
    - `def list_data_files(self, data_type)` — 列出指定类型的数据文件
    - `def delete_data(self, filename, data_type)` — 删除数据文件
    - `def clean_old_data(self, days)` — 清理过期数据
    - `def validate_data_integrity(self)` — 验证数据完整性
  - **class DataManagerFactory(BaseModule)** — 数据管理工厂类
    - `def get_instance(cls, service_name)` — 获取数据管理器实例
    - `def get_all_instances(cls)` — 获取所有数据管理器实例

## `integration`  [integration, ⚠孤立, 251行]
- 物理位置: `systems/tiandao/L4_0_engines/evolution/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.evolution.integration`
- 说明: Evolver 模式集成 — 进化引擎注入天道现有模块
  - `def integrate_optimization_engine()` — 将 EvolutionEngine 与 CognitiveMatrixOptimizer 连接
  - `def integrate_cognitive_optimizer()` — 将进化策略连接到 CognitiveStateOptimizer
  - `def integrate_convergence_monitor()` — 将 MultiFitness + 策略自适应 连接到 ConvergenceMonitor
  - `def register_evolution_tools()` — 注册进化引擎工具到 ToolRegistry
  - `def _switch_strategy(name, engine)` 
  - `def upgrade_intent_router_for_evolution()` — 添加进化相关意图
  - `def apply_all_evolution_integrations()` 

## `pipeline`  [pipeline, 🔗被引用x2, 249行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/imagination/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.imagination.pipeline`
  - **class ImaginationSystem(BaseModule)** — 
    - `def __init__(self, world_model, kg_query, hallucination_suppressor, seed)` 
    - `def imagine(self, prompt, max_iter, temperature)` 
    - `def stats(self)` 
  - **class BrainstormFilter(BaseModule)** — 
    - `def __init__(self, kg_query)` 
    - `def filter(self, idea)` 
    - `def _check_safety(self, idea)` 
    - `def _check_logic(self, idea)` 
    - `def _check_physics(self, idea)` 
    - `def _check_semantic(self, idea)` 
    - `def stats(self)` 
  - **class ScoredBrainstorm** — 
  - **class BrainstormPrioritizer(BaseModule)** — 
    - `def __init__(self, w_feasibility, w_side_effects, w_novelty)` 
    - `def score_brainstorm(self, idea, simulation, filter_pass, filter_score)` 
    - `def _compute_novelty(self, idea)` 
    - `def _compute_side_effects(self, idea)` 
    - `def rank(self, scored, top_k)` 
  - **class PipelineResult** — 
  - **class BrainstormPipeline(BaseModule)** — 
    - `def __init__(self, world_model, kg_query, hallucination_suppressor, sandbox, seed)` 
    - `def run(self, prompt, num_candidates, top_k, temperature, auto_verify)` 
    - `def get_stats(self)` 
    - `def filter(self)` 
    - `def prioritizer(self)` 

## `integration`  [integration, ⚠孤立, 247行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/codegraph/integration.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.codegraph.integration`
  - `def upgrade_triple_kg()` — 将 triple_evaluator._evaluate_kg_line 从硬编码字典升级为图查询
  - `def upgrade_nl_router()` — 将 chat_server.route_nl 从 if-else 链升级为 IntentRouter
  - `def upgrade_semantic_bridge()` — 将 SemanticBridge 的随机哈希投影升级为概念图嵌入
  - `def upgrade_mcts_action_space()` — 将 MCTS 扩展动作从随机噪声升级为图结构动作采样
  - `def apply_all_codegraph_integrations()` — 一次性注入所有 CodeGraph 模式

## `pipeline`  [pipeline, ⚠孤立, 246行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/video/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.video.pipeline`
- 说明: 视频流水线 — 对标 Supervision sv.VideoSource/sv.VideoSink
  - **class VideoInfo** — 视频元信息 — 对标 sv.VideoInfo
    - `def resolution(self)` 
    - `def resolution_wh(self)` 
  - **class VideoSource(BaseModule)** — 视频源 — 对标 sv.VideoSource
    - `def __init__(self, source, stride, start, end)` — Args:
    - `def _try_open(self)` — 尝试以多种方式打开源
    - `def _create_dummy_frames(self, n)` 
    - `def info(self)` 
    - `def fps(self)` 
    - `def resolution(self)` 
    - `def total_frames(self)` 
    - `def __iter__(self)` 
    - `def __next__(self)` 
    - `def __enter__(self)` 
    - `def __exit__(self, *args)` 
    - `def close(self)` 
    - ... 另 2 个方法
  - **class VideoSink(BaseModule)** — 视频输出 — 对标 sv.VideoSink
    - `def __init__(self, target_path, fps, resolution)` 
    - `def write(self, frame)` — 写入单帧
    - `def write_batch(self, frames)` 
    - `def save(self)` — 保存到文件
    - `def __enter__(self)` 
    - `def __exit__(self, *args)` 
    - `def close(self)` 
    - `def get_statistics(self)` 
  - **class VideoPipeline(BaseModule)** — 视频流水线 — 对标 Supervision 的完整视频处理管道
    - `def __init__(self, source, sink, fps, resolution)` 
    - `def set_model(self, model)` — 设置检测模型 — 返回 Detections 的 callable
    - `def set_tracker(self, tracker)` — 设置追踪器 — ByteTrackWrapper
    - `def set_annotator(self, annotator)` — 设置标注器 — AnnotationRenderer
    - `def set_zone_manager(self, zone_manager)` — 设置区域管理器 — ZoneManager
    - `def process_frame(self, frame)` — 处理单帧 — 对标 Supervision 的完整管道
    - `def run(self, max_frames)` — 运行完整管道
    - `def current_fps(self)` 
    - `def avg_latency_ms(self)` 
    - `def close(self)` 
    - `def get_statistics(self)` 

## `gate`  [gate, ⚠孤立, 237行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/polygon/zone/gate.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.polygon.zone.gate`
- 说明: 多边形区域注意力门控 — 对标 Supervision sv.PolygonZone
  - **class ZoneEventType(Enum)** — 
  - **class AttentionMode(Enum)** — 
  - **class ZoneEvent** — 区域事件
    - `def to_dict(self)` 
  - **class ZoneState** — 区域状态 — 对标 sv.PolygonZone 内部状态
  - **class PolygonZoneGate(BaseModule)** — 多边形区域注意力门控 — 对标 sv.PolygonZone
    - `def __init__(self, name, polygon, triggers, attention_mode_on_enter, attention_mode_on_alert, dwell_seconds)` — Args:
    - `def update(self, detections)` — 更新区域状态 — 对标 sv.PolygonZone.trigger()
    - `def get_attention_weight(self)` — 获取注意力门控权重 — 供 MultiSourceGate 集成
    - `def get_summary(self)` — 区域状态摘要
    - `def render_hud_line(self)` — 渲染为 HUD 行 — 对标 Claude HUD tool activity
    - `def reset(self)` 
    - `def _points_in_polygon(self, points)` — 射线法判断点是否在多边形内
    - `def from_rect(cls, name, x1, y1, x2, y2, **kwargs)` — 从矩形快速创建区域
    - `def get_statistics(self)` 
  - **class ZoneManager(BaseModule)** — 多区域管理器 — 对标 Supervision 多区域联动
    - `def __init__(self)` 
    - `def add_zone(self, zone)` 
    - `def remove_zone(self, name)` 
    - `def update_all(self, detections)` — 更新所有区域
    - `def get_combined_attention(self)` — 合并所有区域的注意力权重 — 取最活跃区域
    - `def render_hud_lines(self)` 
    - `def get_statistics(self)` 

## `detector_adapter`  [adapter, ⚠孤立, 230行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/core/strip/rcnn/detector_adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.algorithms.strip.rcnn.detector_adapter`
  - **class OrientedDetectionBox** — 
    - `def area(self)` 
    - `def is_elongated(self)` 
    - `def cx(self)` 
    - `def cy(self)` 
    - `def to_dict(self)` 
  - **class DetectionResult** — 
    - `def to_dict(self)` 
  - **class StripRCNDetectorAdapter** — 
    - `def __init__(self, strip_conv_layer, spatialclaw_kernel, backbone, in_channels, n_classes, confidence_threshold, nms_iou_threshold, use_decoupled_head)` 
    - `def detect(self, image, result_id)` 
    - `def _oriented_nms(self, boxes)` 
    - `def _compute_oriented_iou(self, a, b)` 
    - `def evaluate_on_benchmark(self, benchmark, variant)` 
    - `def _get_benchmark_rankings(self)` 
    - `def get_aspect_ratio_distribution(self)` 
    - `def get_statistics(self)` 

## `exporter`  [exporter, ⚠孤立, 225行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/metrics/exporter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.metrics.exporter`
- 说明: MetricsExporter — Prometheus 指标导出器 (零外部依赖)
  - **class MetricsExporter(BaseModule)** — Prometheus 指标导出器 — 从已有 get_stats/get_status 采集
    - `def __init__(self)` 
    - `def attach(self, loop_ref)` — 绑定到 UnifiedPerceptionLoop 实例
    - `def collect(self)` — 采集所有子系统指标 → Prometheus 文本
    - `def _collect_loop(self)` 
    - `def _collect_cognitive(self)` 
    - `def _collect_experience(self)` 
    - `def _collect_kg(self)` 
    - `def _collect_weights(self)` 
    - `def _collect_bridge(self)` 
  - `def _pformat(metric_name, value, metric_type, help_text, labels)` — 生成单条 Prometheus 指标文本行
  - `def _safe_value(v)` — 安全转换: None→NaN, bool→1/0, 字符串→尝试float

## `model_loader`  [loader, ⚠孤立, 213行]
- 物理位置: `systems/tiandao/L4_1_models/transformer/utils/model_loader.py`
- 完整模块路径: `systems.tiandao.L4_1_models.transformer.utils.model_loader`
- 说明: model_loader.py
  - **class LoadStrategy(Enum)** — 加载策略
  - **class LoadResult** — 加载结果
  - **class ModelMetadata** — 模型元数据
  - **class ModelCache(BaseModule)** — 模型缓存管理器
    - `def __init__(self, cache_dir)` 
    - `def _load_metadata(self)` — 加载元数据
    - `def _save_metadata(self)` — 保存元数据
    - `def get_path(self, model_name)` — 获取缓存路径
    - `def exists(self, model_name)` — 检查模型是否存在
    - `def save(self, model_name, model, metadata)` — 保存模型到缓存
    - `def load(self, model_name)` — 从缓存加载模型
    - `def clear(self, model_name)` — 清除缓存
    - `def list_models(self)` — 列出所有缓存的模型
  - **class MockModel(Module)** — Mock 模型（用于开发/测试）
    - `def __init__(self, d_model, num_classes)` 
    - `def forward(self, x)` — 前向传播
  - **class SmartModelLoader(BaseModule)** — 智能模型加载器
    - `def __init__(self, cache_dir, strategy)` 
    - `def register_model(self, name, model_class)` — 注册模型类
    - `def load(self, model_name, model_class, config, download_fn, **kwargs)` — 智能加载模型
  - `def _resolve_cache_dir()` 

## `fusion`  [fusion, ⚠孤立, 208行]
- 物理位置: `systems/tiandao/L4_1_models/multimodal/mind/map/enhanced/fusion.py`
- 完整模块路径: `systems.tiandao.L4_1_models.multimodal.mind.map.enhanced.fusion`
- 说明: 增强融合思维导图模块 - Enhanced Fusion Mind Map
  - **class MindNode** — 思维导图节点
  - **class MindMapEnhancedFusion(Module)** — 增强融合思维导图
    - `def __init__(self, max_nodes, embedding_dim)` 
    - `def _determine_node_type(self, name)` — 确定节点类型
    - `def add_node(self, name, node_type, embedding)` — 添加思维节点
    - `def add_edge(self, source, target, weight, bidirectional)` — 添加思维连接边
    - `def forward(self, input_features)` — 前向传播:融合思维导图与输入特征
    - `def query(self, concept)` — 查询概念嵌入
    - `def get_related_concepts(self, concept, top_k)` — 获取相关概念
    - `def get_subgraph(self, root_concept, depth)` — 获取子图结构
    - `def export_mind_map(self)` — 导出思维导图
    - `def import_mind_map(self, data)` — 导入思维导图
    - `def prune_inactive_nodes(self, activation_threshold)` — 剪枝不活跃节点

## `alignment`  [align, ⚠孤立, 207行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/concept/wave/alignment.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.concept.wave.alignment`
- 说明: 概念词汇波动与认知意识矩阵波动频率的实时校验对齐
  - **class ConceptWave** — 概念词汇波动数据类
    - `def __post_init__(self)` 
  - **class ConceptWaveAlignment(BaseModule)** — 概念词汇波动与认知意识矩阵波动的对齐系统
    - `def __init__(self, cognitive_matrix, vocab_size, embedding_dim)` — 初始化概念波动对齐系统
    - `def generate_concept_wave(self, concept, confidence)` — 生成概念词汇的波动模式
    - `def _generate_wave_pattern(self, frequency, amplitude, phase)` — 生成波形模式
    - `def align_with_cognitive_matrix(self, concept_wave)` — 将概念词汇波动与认知意识矩阵波动对齐
    - `def real_time_alignment(self, concepts)` — 实时对齐多个概念词汇的波动
    - `def get_alignment_score(self, concept)` — 获取概念词汇与认知意识矩阵的对齐分数
    - `def batch_align_concepts(self, concepts)` — 批量对齐概念词汇并返回对齐分数
    - `def analyze_alignment_trends(self, window_size)` — 分析对齐趋势
  - `def create_concept_wave_alignment(cognitive_matrix)` — 创建概念波动对齐系统实例

## `system_router`  [router, 🔗被引用x1, 205行]
- 物理位置: `systems/tiandao/L4_0_engines/knowledge/system_router.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.knowledge.system_router`
- 说明: 统一系统交互路由 — 主系统全部能力暴露为单一 JSON 协议
  - **class SystemRouter** — 将所有 TiandaoSystem 能力暴露为统一 JSON 协议
    - `def __init__(self)` 
    - `def bind(self, system)` 
    - `def is_ready(self)` 
    - `def dispatch(self, action, params)` 
    - `def get_capabilities(self)` 
    - `def _h_system_status(self, params)` 
    - `def _h_web_search(self, params)` 
    - `def _h_learn(self, params)` 
    - `def _h_learn_batch(self, params)` 
    - `def _h_cognitive_state(self, params)` 
    - `def _h_kg_stats(self, params)` 
    - `def _h_kg_query(self, params)` 
    - ... 另 17 个方法
  - `def _register_handlers(router_cls)` 

## `action_dispatcher`  [dispatcher, ⚠孤立, 205行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/visual/virtual_screen/action_dispatcher.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.visual.virtual_screen.action_dispatcher`
- 说明: 动作分发模块 - 基于 hardware/action_executor 的动作执行能力
  - **class ActionDispatcher(BaseModule)** — 动作分发器 - 将AI决策转换为具体动作
    - `def __init__(self, backend)` — 初始化动作分发器
    - `def _init_executor(self)` — 初始化动作执行器（带自动降级）
    - `def _fallback_to_simulated(self)` — 降级到模拟后端
    - `def execute_action(self, action)` — 执行单个动作
    - `def _execute_click(self, x, y)` — 执行点击
    - `def _execute_double_click(self, x, y)` — 执行双击
    - `def _execute_long_press(self, x, y, duration)` — 执行长按
    - `def _execute_swipe(self, x1, y1, x2, y2, duration)` — 执行滑动
    - `def _execute_input(self, text)` — 执行文本输入
    - `def _execute_key(self, key)` — 执行按键
    - `def execute_sequence(self, actions)` — 执行动作序列
  - `def create_action_dispatcher(backend)` — 工厂函数：创建动作分发器

## `integration`  [integration, ⚠孤立, 202行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/ds4/patterns/integration.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.ds4.patterns.integration`
  - **class ServiceManager(BaseModule)** — 统一服务生命周期管理器
    - `def __init__(self)` 
    - `def register(self, name, start_fn, stop_fn, depends_on)` 
    - `def start_all(self)` 
    - `def stop_all(self)` 
    - `def status(self)` 
  - `def integrate_flow_mapper()` — 给 FlowToActionMapper 注入信号管线 (不修改原文件)
  - `def integrate_triple_evaluator()` — 给 TripleLinePaintingEvaluator 注入 EMA 平滑 + 变化检测
  - `def integrate_convergence_monitor()` — 给 ConvergenceMonitor 注入 OneEuro + 持久防抖 + 状态转换事件
  - `def restore_unified_event_bus()` — 检查 backup/event_bus.py 是否存在并可用
  - `def apply_all_integrations()` — 一次性注入所有 DS4Windows 设计模式

## `bridge`  [bridge, ⚠孤立, 200行]
- 物理位置: `systems/tiandao/L4_0_engines/research/integrated/module_collection/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.integrated.module_collection.bridge`
- 说明: ======================================================================
  - **class IntegratedModulesBridge(BaseModule)** — 
    - `def __init__(self)` 
    - `def bootstrap(self, hilbert_bridge, cognitive_matrix, db_path)` 
    - `def validate_output(self, text, concept, energy, entropy)` 
    - `def apply_hallucination_gate(self, attention_scores, time_context, event_context, fact_context)` 
    - `def emit_event(self, event_type, data, source)` 
    - `def step(self, coherence, entropy, purity, loss, epoch)` 

## `gate`  [gate, ⚠孤立, 197行]
- 物理位置: `systems/tiandao/L4_0_engines/language/multimodal/fusion/gate.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.language.multimodal.fusion.gate`
- 说明: 多模态注意力门控融合 — 替代硬编码 5 通道 Z-score 拼接
  - **class ChannelQuality** — 
  - **class MultimodalFusionGate** — 可学习多模态注意力门控融合
    - `def __init__(self, num_channels, dim_per_channel, output_dim)` 
    - `def set_channels(self, names)` — 设置通道名称（首次使用前调用）
    - `def forward(self, channels)` — 前向融合 — 注意力门控 + 质量评估
    - `def _compute_attention_weights(self, input_stack)` — 计算每个通道的注意力权重
    - `def _estimate_snr(self, feat, name)` — 估计信号质量 (近似的 SNR)
    - `def get_channel_mask(self)` — 获取哪些通道是活跃的
    - `def get_weights(self)` 
    - `def get_statistics(self)` 

## `orchestrator`  [orchestrator, ⚠孤立, 194行]
- 物理位置: `systems/tiandao/L4_0_engines/pipelines/spatial/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.pipelines.spatial.orchestrator`
- 说明: SpatialOrchestrator — 空间认知地图统一编排器
  - **class SpatialCycle** — 
  - **class SpatialOrchestrator(BaseModule)** — 
    - `def __init__(self, cell_size, grid_dim)` 
    - `def full_bind(self, system)` 
    - `def cycle(self, image, detections, flow, depth, lidar, query_location, query_text, simulate_world, steps)` 
    - `def run_loop(self, image_generator, max_cycles, steps, verbose)` 
    - `def map(self)` 
    - `def perception(self)` 
    - `def reasoning(self)` 
    - `def generation(self)` 
    - `def cycle_count(self)` 
    - `def last_cycle(self)` 
    - `def get_state_dict(self)` 
  - `def create_spatial_orchestrator(system, cell_size, grid_dim)` 

## `orchestrator`  [orchestrator, ⚠孤立, 193行]
- 物理位置: `systems/tiandao/L4_0_engines/pipelines/neuroflow/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.pipelines.neuroflow.orchestrator`
- 说明: NeuroOrchestrator — NeuroFlow 融入天道的统一编排器
  - **class NeuroCycle** — 
  - **class NeuroOrchestrator(BaseModule)** — 
    - `def __init__(self)` 
    - `def bind_consciousness(self, continuity_orchestrator)` 
    - `def bind_unity_bus(self, unity_bus)` 
    - `def full_bind(self, system)` 
    - `def perceive_and_reason(self, image, neural_input, steps)` 
    - `def run_perception_loop(self, image_generator, max_cycles, steps, verbose)` 
    - `def cycle_count(self)` 
    - `def last_cycle(self)` 
    - `def get_state_dict(self)` 
  - `def _safe_bind(module, method, fn, heal_hint)` 
  - `def create_neuro_orchestrator(system)` 

## `fusion`  [fusion, 🔗被引用x2, 191行]
- 物理位置: `systems/tiandao/L4_0_engines/language/chinese/semantic/fusion.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.language.chinese.semantic.fusion`
- 说明: 中文多模态语义融合 — 顶层编排: 音+形+意+象→融合波值+概念收敛验证
  - **class MultimodalConceptResult** — 四模态融合后的完整概念表示
    - `def to_dict(self)` 
  - **class ChineseSemanticFusion** — 中文多模态语义融合 — 顶层编排: 音+形+意+象→融合波值+概念收敛验证。
    - `def __init__(self, registry, tracker)` 
    - `def fuse(self, pinyin, text, concept_id)` 
    - `def encode_all_modalities(self, object_name, concept_id, tone_map)` 
    - `def _infer_tones(chars)` 
    - `def _char_to_pinyin(ch)` 
    - `def export_state(self)` 

## `bridge`  [bridge, ⚠孤立, 188行]
- 物理位置: `systems/tiandao/L4_0_engines/research/liquid/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.liquid.bridge`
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

## `adapter`  [adapter, ⚠孤立, 188行]
- 物理位置: `systems/tiandao/L4_0_engines/research/spatialclaw/tiandao/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.spatialclaw.tiandao.adapter`
- 说明: SpatialClaw Tiandao 适配器 — 桥接天网/世界模型/认知矩阵到 SpatialClaw
  - **class SpatialClawReport** — 空间推理报告
    - `def to_dict(self)` 
    - `def to_tripleline_input(self)` — 转换为三线验证输入 — 空间线
  - **class SpatialClawTiandaoAdapter(BaseModule)** — SpatialClaw 天网适配器 — 对标 SpatialClaw 与 Tiandao 的桥接
    - `def __init__(self, depth_estimator, object_detector, pe_synthesizer, spatial_grid, consciousness_matrix)` 
    - `def load_frames(self, frames)` — 加载输入帧 — 对标 SpatialClaw 的 input frames
    - `def reason(self, policy, max_steps)` — 执行空间推理 — 对标 SpatialClaw 的逐步推理
    - `def reason_all(self)` — 执行所有预定义策略 — 对标 SpatialClaw 的 20 基准覆盖
    - `def inject_to_cognitive_matrix(self)` — 注入空间推理结果到认知矩阵
    - `def benchmark_tiandao_policies(self, n_trials)` — 在 Tiandao 上下文中基准测试所有策略
    - `def get_statistics(self)` 

## `supervision_adapter`  [adapter, 🔗被引用x1, 187行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/video/supervision_adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.video.supervision_adapter`
- 说明: 统一检测格式适配器 — 对标 Supervision sv.Detections
  - **class Detections** — 统一检测结果容器 — 对标 sv.Detections
    - `def __post_init__(self)` 
    - `def __len__(self)` 
    - `def __getitem__(self, index)` — 过滤/索引 — 对标 sv.Detections 的切片支持
    - `def area(self)` 
    - `def center(self)` — 中心点 (N, 2)
    - `def n_unique_classes(self)` 
    - `def to_dict_list(self)` — 转换为字典列表 — 兼容 Tiandao 通用约定
    - `def to_yolo_detections(self)` — 转换为 YOLODetection 列表
    - `def from_yolo_detections(cls, dets)` — 从 YOLODetection 列表转换
    - `def from_detection_result(cls, result)` — 从 DetectionResult 转换
    - `def from_detector_output(cls, output)` — 从 DetectorOutput 转换
    - `def from_detected_objects(cls, objects)` — 从 DetectedObject 列表转换
    - ... 另 11 个方法

## `introspect_integration`  [integration, ⚠孤立, 187行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/introspection/introspect_integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.introspection.introspect_integration`
- 说明: CodeGraph SCIP+tree-sitter 模式集成 — 代码自省→自优化闭环
  - `def register_introspect_tools()` — 将代码自省工具注册到 ToolRegistry
  - `def upgrade_intent_router_for_introspect()` — 给 IntentRouter 添加代码自省相关的意图模式 (idempotent)
  - `def create_introspect_api_routes(app)` — 给 Flask app 添加 /api/introspect/* 端点
  - `def apply_all_introspect_integrations(app)` — 一次性注入所有代码自省模式

## `bridge`  [bridge, ⚠孤立, 178行]
- 物理位置: `systems/tiandao/L4_1_models/world_model/component_set/alignment/state/bridge.py`
- 完整模块路径: `systems.tiandao.L4_1_models.world_model.component_set.alignment.state.bridge`
- 说明: 认知状态↔世界模型表征 双向状态桥接器
  - **class StateBridge(BaseModule)** — 认知状态 ↔ 世界模型潜在空间双向桥接器
    - `def __init__(self, cognitive_dim, latent_dim, learnable)` 
    - `def cognitive_to_latent(self, cognitive_state)` — 认知状态 → 世界模型 latent
    - `def latent_to_cognitive(self, latent)` — 世界模型 latent → 认知状态
    - `def cognitive_to_latent_batch(self, cognitive_batch)` — 批量投影
    - `def latent_to_cognitive_batch(self, latent_batch)` — 批量反向投影
    - `def alignment_quality(self, cognitive_state)` — 评估对齐质量：往返重建误差
    - `def online_improve(self, cognitive_state, lr)` — 在线改进投影质量 — 最小化往返重建误差
    - `def extract_cognitive_dimensions(self, latent)` — 从 latent 向量中提取可解释的认知维度
    - `def compute_latent_gradient(self, cognitive_delta)` — 计算认知状态变化对应的 latent 变化
    - `def get_average_alignment_quality(self)` 
    - `def get_params(self)` 
    - `def set_params(self, params)` 
    - ... 另 3 个方法

## `manager`  [manager, ⚠孤立, 176行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/extraction/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.extraction.manager`
  - **class IntegrationManager(BaseModule)** — 
    - `def __init__(self)` 
    - `def process_and_integrate(self, model_path, target_arch, label, auto_promote, vocab_manager, weight_manager, model_registry)` 
    - `def get_supported_frameworks(self)` 
    - `def get_integration_history(self)` 
    - `def get_stats(self)` 

## `registry`  [registry, ⚠孤立, 176行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/sandbox/registry.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.sandbox.registry`
- 说明: 动态算法注册器 — 100次验证通过后自动写入插件系统
  - **class RegistrationRecord** — 注册记录
  - **class DynamicAlgorithmRegistry(BaseModule)** — 动态算法注册器
    - `def __init__(self, project_root, plugins_dir, config_path, registry_path)` 
    - `def _load_records(self)` 
    - `def _save_records(self)` 
    - `def register(self, report, code, algorithm_id, source_generation, capabilities)` 
    - `def _has_executable(self, code)` 
    - `def _write_plugin_file(self, plugin_id, code, algorithm_id, capabilities)` 
    - `def _update_plugins_config(self, plugin_id, algorithm_id, capabilities)` 
    - `def list_registered(self)` 
    - `def deactivate(self, plugin_id)` 

## `compatibility_adapter`  [adapter, ⚠孤立, 175行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/standards/compatibility_adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.standards.compatibility_adapter`
- 说明: 兼容性适配器
  - **class CompatibilityAdapter(BaseModule)** — 兼容性适配器
    - `def __init__(self)` 
    - `def convert_legacy_task_to_stc(self, legacy_task)` — 将旧系统任务转换为STC任务格式
    - `def convert_stc_task_to_legacy(self, stc_task)` — 将STC任务转换为旧系统任务格式
    - `def convert_legacy_status_to_stc(self, legacy_status)` — 将旧系统状态转换为STC状态格式
    - `def validate_legacy_request(self, legacy_request)` — 验证旧系统请求
    - `def adapt_legacy_request(self, legacy_request)` — 适配旧系统请求
    - `def adapt_stc_response(self, stc_response)` — 适配STC响应为旧系统格式

## `loader`  [loader, ⚠孤立, 173行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/refine/chunk/loader.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.refine.chunk.loader`
- 说明: 运行时渐进分片加载器 — 按需加载 + 后台精炼 + 热替换
  - **class ProgressiveChunkLoader(BaseModule)** — 运行时渐进分片加载器
    - `def __init__(self, shard_dir, window_id, module_name, max_loaded_chunks)` 
    - `def total_chunks(self)` 
    - `def loaded_chunks(self)` 
    - `def load_next(self, chunk_id)` — 加载下一个分片, 同时释放最老的
    - `def load_range(self, start_id, end_id)` — 预加载一段分片范围 (用于大 batch 推理)
    - `def release(self, chunk_id)` — 显式释放分片
    - `def release_all(self)` — 释放所有已加载的分片
    - `def preload_next(self, current_id)` — 预取下一个分片到内存 (CPU 流水线方式)
    - `def stream(self, cycles)` — 流式迭代所有分片
    - `def stream_range(self, start_pct, end_pct)` — 按百分比范围流式加载
    - `def start_background_refine(self, interval_s)` — 启动后台精炼线程
    - `def _refine_idle_chunks(self)` — 精炼当前已加载但不在使用中的分片
    - ... 另 4 个方法

## `vocab_coordinator`  [coordinator, ⚠孤立, 173行]
- 物理位置: `systems/tiandao/L4_0_engines/pipelines/infra/vocab_coordinator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.pipelines.infra.vocab_coordinator`
  - **class PreprocVocabCoordinator(BaseModule)** — 
    - `def __init__(self, config_path)` 
    - `def _load_config(self)` 
    - `def _init_components(self)` 
    - `def preprocess_and_tokenize(self, raw_frame, accompanying_texts)` 
    - `def _feed_text_buffer(self, texts)` 
    - `def _try_auto_extend(self)` 
    - `def build_vocabulary(self)` 
    - `def enforce_build_from_config(self)` 
    - `def inject_into_pipeline_context(self, ctx)` 
    - `def vocab_size(self)` 
    - `def is_ready(self)` 
    - `def config(self)` 
    - ... 另 1 个方法
  - `def get_coordinator(config_path)` 

## `integration`  [integration, ⚠孤立, 173行]
- 物理位置: `systems/tiandao/L4_1_models/multimodal/concept/graph/integration.py`
- 完整模块路径: `systems.tiandao.L4_1_models.multimodal.concept.graph.integration`
- 说明: 概念图集成模块 - Concept Graph Integration
  - **class ConceptGraphIntegration(Module)** — 概念图集成层:连接MindMap和Transformer的桥梁
    - `def __init__(self, concept_dim, hidden_dim, num_concepts)` 
    - `def register_concept(self, name, concept_id, embedding)` — 注册新概念
    - `def add_relation(self, source, target, relation_type, weight)` — 添加概念间关系
    - `def forward(self, features, concept_mask)` — 前向传播
    - `def _integrate_concepts(self, features, concepts)` — 将概念信息集成到特征中
    - `def _apply_relations(self, features)` — 应用概念间关系
    - `def _resize_features(self, features, target_dim)` — 调整特征维度
    - `def get_concept_embedding(self, concept_name)` — 获取概念嵌入
    - `def get_relation_strength(self, source, target)` — 获取关系强度
    - `def get_active_concepts(self, threshold)` — 获取当前活跃的概念
    - `def update_concept(self, name, new_embedding)` — 更新概念
    - `def export_concept_graph(self)` — 导出概念图结构
    - ... 另 1 个方法

## `bridge`  [bridge, 🔗被引用x1, 172行]
- 物理位置: `systems/tiandao/L4_0_engines/safety/security/cognitive/immune/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.safety.security.cognitive.immune.bridge`
- 说明: 认知免疫桥 — patch_manager ↔ 天矛消毒RNA ↔ 天兵部署 闭环
  - **class CognitiveImmuneBridge(BaseSecurityModule)** — 
    - `def __init__(self)` 
    - `def _ensure_patch_manager(self)` 
    - `def _ensure_hatchery(self)` 
    - `def generate_antiviral_rna(self, anomaly)` 
    - `def deploy_to_offspring(self, rna, base_dna)` 
    - `def _apply_rna_to_dna(self, rna, dna)` 
    - `def memorize_antibody(self, fingerprint, rna)` 
    - `def is_known_attack(self, anomaly_fingerprint)` 
    - `def on_anomaly_detected(self, callback)` 
    - `def trigger_full_immune_response(self, anomaly, base_dna)` 
    - `def get_immune_stats(self)` 

## `bridge`  [bridge, ⚠孤立, 171行]
- 物理位置: `systems/tiandao/L4_0_engines/world/model/calibration/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.world.model.calibration.bridge`
- 说明: 世界模型校准桥 — EMMA物理参数 → 世界模型参数校准
  - **class WorldModelCalibrationBridge(BaseModule)** — 世界模型校准桥 — EMMA 物理参数校准世界模型
    - `def __init__(self)` 
    - `def calibrate(self, world_model_predictions, physics_params, initial_state, physics_fn)` — 校准世界模型预测与物理方程预测的偏差
    - `def apply_to_world_model(self, world_model, calibration_result, lr)` — 将校准结果应用到世界模型
    - `def verify_digital_twin_consistency(self, wm_prediction, emma_params, physics_fn, initial_state, threshold)` — 验证数字孪生一致性 — 对标 EMMA 的最终验证
    - `def _compute_alignment_matrix(self, wm_traj, ph_traj)` — 计算对齐矩阵 A: min ||A·wm_traj_i - ph_traj_i||
    - `def _compute_calibration_consistency(self, wm, ph, A)` — 计算校准一致性评分
    - `def _detect_trajectory_drift(self, wm, ph)` — 检测预测轨迹的漂移倾向
    - `def get_statistics(self)` 

## `manager`  [manager, ⚠孤立, 170行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/integration/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.integration.manager`
- 说明: 集成管理器 — 从 UnifiedSingularTrainer 中提取的外部组件集成职责
  - **class IntegrationManager(BaseModule)** — 集成管理器 — 统一管理外部组件的注册与调度
    - `def __init__(self, device)` 
    - `def register(self, name, component)` — 注册外部组件
    - `def get(self, name)` — 获取已注册的组件
    - `def has(self, name)` — 检查组件是否已注册
    - `def list_registered(self)` — 列出所有已注册组件名
    - `def set_consciousness_bridge(self, bridge)` 
    - `def set_triple_verifier(self, verifier)` 
    - `def set_iit_system(self, iit_system)` 
    - `def set_moe(self, moe)` 
    - `def set_sparse_attention(self, sparse_attn)` 
    - `def set_visual_sensory_provider(self, provider)` 
    - `def set_world_model_bridge(self, bridge)` 
    - ... 另 17 个方法

## `manager`  [manager, ⚠孤立, 168行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/shell/resolution/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.shell.resolution.manager`
- 说明: ShellResolutionManager — 空壳衍射管理器
  - **class ShellResolutionManager(BaseModule)** — 空壳衍射管理器 — 将空壳路径衍射到真实实现路径。
    - `def get_instance(cls, config_path)` 
    - `def reset_instance(cls)` 
    - `def __init__(self, config_path)` 
    - `def _load(self)` — 加载并解析 shell_resolution.yaml
    - `def _build_indexes(self)` — 构建快速查找索引
    - `def resolve(self, shell_path)` — 将空壳路径衍射为真实实现路径。
    - `def resolve_file(self, shell_file)` — 将空壳文件路径衍射为真实实现文件路径。
    - `def get_entry(self, name)` — 按条目名称获取完整的衍射条目。
    - `def get_by_shell_path(self, shell_path)` — 通过 shell_path 查找完整的衍射条目。
    - `def resolve_factory(self, shell_path)` — 解析工厂函数 → 真实实现的导入路径。
    - `def list_resolutions(self)` — 返回所有衍射映射条目。
    - `def list_shell_paths(self)` — 列出所有注册的空壳路径。
    - ... 另 7 个方法
  - `def get_shell_manager()` — 获取 ShellResolutionManager 单例。
  - `def resolve_shell_path(shell_path)` — 便捷函数：衍射空壳路径到真实路径。

## `manager`  [manager, ⚠孤立, 167行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/storage/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.storage.manager`
- 说明: StorageManager — 统一存储管理器
  - **class StorageManager(BaseModule)** — 统一存储 — 原子写 + 分片 + 版本快照
    - `def __init__(self, base_dir)` 
    - `def _atomic_write(self, filepath, write_fn)` — 原子写: 写临时文件 → 成功→改名
    - `def save_json(self, subdir, name, data, versioned)` 
    - `def load_json(self, subdir, name)` 
    - `def save_tensor(self, subdir, name, tensor, shard_mb)` — 保存 tensor — 自动分片 (≤shard_mb MB)
    - `def load_tensor(self, subdir, name)` 
    - `def _snapshot_dir(self, subdir)` 
    - `def _snapshot_index(self, subdir)` 
    - `def _save_snapshot(self, subdir, name, source_path)` 
    - `def list_snapshots(self, subdir)` 
    - `def restore_snapshot(self, subdir, ts_name)` 
    - `def prune_snapshots(self, subdir, keep)` 
    - ... 另 1 个方法

## `bridge`  [bridge, 🔗被引用x4, 166行]
- 物理位置: `systems/tiandao/L4_0_engines/knowledge/graph/kg/verify/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.knowledge.graph.kg.verify.bridge`
- 说明: 知识图谱验证集成器
  - `def build_facts_dict(triples)` — (subject, predicate, object) → KG_KNOWN_FACTS 格式
  - `def build_contradiction_patterns(facts)` 
  - `def _kg_file_path()` — 解析 KG 数据文件绝对路径 — 以项目根为基准(优先 path_canon)
  - `def load_ownthink_triples()` 
  - `def integrate_kg_to_verify(orch)` — 将 KG 数据注入三线验证的各条线
  - `def _build_encoder_embedding_table(facts, triples)` — 为 KnowledgeGraphEncoder 构建概念编码表
  - `def _build_training_signals(triples, dim)` — 将三元组编码为训练信号向量
  - `def query_kg_facts(entity)` — 运行时查询: 获取实体的所有已知属性
  - `def query_kg_triples(entity, limit)` — 运行时查询: 获取实体的所有三元组
  - `def get_training_signals(limit)` — 运行时获取: 训练信号向量

## `bridge`  [bridge, ⚠孤立, 163行]
- 物理位置: `systems/tiandao/L4_0_engines/research/godel/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.godel.bridge`
- 说明: Godel Agent Bridge — 硬编码启发式 → 可学习 Meta-Policy
  - **class GodelMetaBridge(BaseModule)** — 硬编码启发式与可学习 meta-policy 的桥接层
    - `def __init__(self, decision_engine, warmup_steps, meta_lr, meta_gamma, meta_update_freq)` 
    - `def decide_with_meta(self, snapshot)` — 基于 snapshot 决定动作列表，混合启发式与 meta-policy
    - `def _warmup_decide(self, snapshot, state)` — 预热阶段：使用启发式决策，同时记录动作索引用于学习
    - `def _meta_decide(self, snapshot, state)` — 学习阶段：使用 meta-policy 选动作，no_op/fallback 时回退启发式
    - `def record_outcome(self, utility_after, success)` — 执行动作后记录结果并训练 meta-policy
    - `def _action_idx_to_dict(self, action_idx, snapshot)` — 将 meta-policy 动作索引映射为 engine 可执行的动作字典
    - `def _map_action_to_idx(action_name)` — 将 engine 动作名映射回 meta-policy 动作索引
    - `def get_stats(self)` — 返回 meta-policy 决策统计
    - `def set_warmup_steps(self, steps)` — 动态调整预热步数
    - `def is_learning_phase(self)` 
    - `def meta_policy(self)` 
    - `def decision_engine(self)` 

## `align`  [align, ⚠孤立, 162行]
- 物理位置: `systems/tiandao/L4_0_engines/pipelines/neuroflow/align.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.pipelines.neuroflow.align`
- 说明: NeuroAlign — XFM 认知矩阵多模态对齐引擎 (含错误上报)
  - **class NeuroVisualAlignment** — 
  - **class NeuroAlign(BaseModule)** — 
    - `def __init__(self)` 
    - `def bind_xfm(self, xfm)` 
    - `def bind_cognitive(self, hilbert_bridge, cognitive_matrix, iit)` 
    - `def bind_world(self, world_model)` 
    - `def bind_causal(self, causal_engine, causal_inference)` 
    - `def align(self, z_vis, z_neuro, steps, capture_world, record_causal)` 
    - `def align_bidirectional(self, visual_input, neural_input, steps)` 
    - `def last_alignment(self)` 
    - `def get_alignment_trajectory(self, n)` 
    - `def get_state_dict(self)` 

## `align_fc`  [align, 🔗被引用x1, 159行]
- 物理位置: `systems/tiandao/L4_1_models/core/align_fc.py`
- 完整模块路径: `systems.tiandao.L4_1_models.core.align_fc`
- 说明: AlignFC - 特征对齐全连接层（核心训练栈组件）
  - **class AlignFCConfig** — AlignFC 配置 - 通过配置文件驱动
  - **class AlignFC(Module)** — 特征对齐全连接层 - 多模态感知特征的维度标准化器。
    - `def __init__(self, config, **kwargs)` 
    - `def _init_weights(self)` 
    - `def forward(self, x, attention_mask)` — 对齐前向传播。
    - `def align_and_normalize(self, x, p)` — 对齐后进行 L2 归一化。
    - `def compute_alignment_score(self, source, target)` — 计算源特征与目标的对齐度分数（余弦相似度均值）。
    - `def get_config(self)` 
    - `def get_trainable_params(self)` — 返回可训练参数数量。
    - `def extra_repr(self)` 
  - `def get_align_fc(config, **kwargs)` — 获取 AlignFC 单例 - 供系统初始化和动态注入使用。
  - `def reset_align_fc()` — 重置单例 - 用于测试和重新初始化场景。

## `orchestrator`  [orchestrator, ⚠孤立, 159行]
- 物理位置: `systems/tiandao/L4_0_engines/research/shannon/orchestrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.shannon.orchestrator`
  - **class AgentRunResult** — Shannon AgentRunResult
  - **class DAGOrchestrator(BaseModule)** — Shannon Temporal Workflow + Activities — DAG 调度执行器
    - `def __init__(self, registry, container, concurrency)` 
    - `def register_executor(self, agent_name, executor)` 
    - `def execute_pipeline(self, initial_state, skip_completed)` — Shannon runWorkflow — 完整管道执行
    - `def _run_layer(self, agent_names, state, layer_idx)` — Shannon runWithConcurrencyLimit — 并发执行同一层Agent
    - `def _run_single_agent(self, agent_name, state)` — Shannon runAgentActivity — 单Agent完整生命周期
    - `def skip_agent(self, agent_name)` 
    - `def get_progress(self)` — Shannon getProgress — 实时进度查询
    - `def reset(self)` 
    - `def stats(self)` 

## `pipeline`  [pipeline, 🔗被引用x1, 157行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/perception/adapters/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.perception.adapters.pipeline`
- 说明: 感知系统适配器 — 管线 Mixin
  - **class PerceptionPipelineMixin(BaseModule)** — 注入/训练/工作循环 — 感知向量到主模型的数据通路
    - `def inject_to_model(self, trunk_model)` 
    - `def train_with_sensory(self, n_steps, trainer)` 
    - `def _worker_loop(self)` 
    - `def _normalize_to_dim(vec, target_dim)` 
    - `def mode(self)` 
    - `def is_running(self)` 
    - `def has_model(self)` 
    - `def has_trainer(self)` 

## `integration`  [integration, ⚠孤立, 157行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/markov/cpu/integration.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.markov.cpu.integration`
- 说明: 马尔可夫链 + 认知意识矩阵 + CPU分支预测：联合加速机制
  - **class CognitiveStateDiscretizer(BaseModule)** — 认知状态离散化器
    - `def __init__(self, num_states, embedding_dim)` 
    - `def discretize(self, cognitive_state, energy_spectrum)` 
    - `def get_state_confidence(self, state_id)` 
  - **class MarkovChainPredictor(BaseModule)** — 马尔可夫链预测器
    - `def __init__(self, num_states)` 
    - `def update(self, new_state)` 
    - `def _recompute_probs(self)` 
    - `def predict_next_state(self, top_k)` 
    - `def get_statistics(self)` 
  - **class CPUBranchPredictionInterface(BaseModule)** — CPU分支预测接口
    - `def __init__(self)` 
    - `def record_prediction(self, predicted, actual, confidence)` 
    - `def optimize_code_layout(self, handlers, predicted_state, confidence)` 
    - `def get_prediction_accuracy(self)` 
    - `def get_likely_ratio(self)` 
  - **class CognitiveMarkovIntegration(BaseModule)** — 认知马尔可夫集成器
    - `def __init__(self, num_states, embedding_dim)` 
    - `def update(self, sensory_input, energy_spectrum, return_signature)` 
    - `def _apply_prior(self, predicted_state, confidence)` 
    - `def _matrix_update(self, sensory_input, energy_spectrum, current_state)` 
    - `def predict_next_state(self, top_k)` 
    - `def execute_with_prediction(self, handlers, context)` 
    - `def get_state_signature(self, attention_vector, energy_spectrum)` 
    - `def get_statistics(self)` 
    - `def export_model(self)` 
    - `def import_model(self, model_dict)` 
  - `def create_cognitive_markov_integrator(num_states, embedding_dim)` 

## `adapter`  [adapter, ⚠孤立, 155行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/pipeline/frequency/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.pipeline.frequency.adapter`
- 说明: 管道频率自适应调度器 — 按声明频率执行 + 认知负载自适应
  - **class PipelineSlot** — 
  - **class PipelineFrequencyAdapter(BaseModule)** — 管道频率自适应调度器
    - `def __init__(self)` 
    - `def get_instance(cls)` 
    - `def register(self, name, declared_hz, steps, min_hz, max_hz)` — 注册一条管道
    - `def load_from_meta(self, meta_config)` — 从 _meta.yaml 加载管道配置
    - `def start(self, runner_fn)` — 启动所有管道调度
    - `def stop(self)` 
    - `def _pipe_loop(self, slot, runner_fn)` — 单管道执行循环
    - `def update_cognitive_load(self, energy, entropy, coherence)` — 从认知状态更新负载估计
    - `def _adapt_frequencies(self)` — 根据认知负载自适应调整频率
    - `def get_context(self, key, default)` 
    - `def set_context(self, key, value)` 
    - `def get_statistics(self)` 

## `integration`  [integration, ⚠孤立, 153行]
- 物理位置: `common/L4_1_models/neural/real/time/weight/integration.py`
- 完整模块路径: `common.L4_1_models.neural.real.time.weight.integration`
- 说明: 实时权重集成模块
  - **class RealTimeWeightIntegrator(Module)** — 实时权重集成器
    - `def __init__(self, num_models, param_dims, integration_rate)` 
    - `def integrate_step(self, new_params, model_idx)` — 执行一步集成
    - `def update_integrated_params(self)` — 更新集成参数
    - `def get_integrated_params(self)` — 获取集成后的参数
    - `def forward(self, dummy_input)` — 前向传播(仅返回集成参数)
  - **class DynamicWeightScheduler(Module)** — 动态权重调度器
    - `def __init__(self, num_models, temperature)` 
    - `def record_performance(self, performance)` — 记录性能
    - `def get_weights(self)` — 获取当前权重
  - **class OnlineEnsemble(Module)** — 在线集成
    - `def __init__(self, models, use_dynamic_weights)` 
    - `def forward(self, x)` — 前向传播
    - `def update_weights(self, performance)` — 更新权重
  - `def create_real_time_integrator(num_models, param_dims)` — 创建实时权重集成器

## `template_manager`  [manager, 🔗被引用x3, 149行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/templates/template_manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.templates.template_manager`
- 说明: 模板管理器
  - **class TemplateManager(BaseModule)** — 模板管理器
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化模板管理器
    - `async def load_all_templates(self)` — 加载所有模板
    - `async def get_template(self, template_name)` — 获取模板
    - `async def register_template(self, template)` — 注册模板
    - `async def unregister_template(self, template_name)` — 注销模板
    - `async def get_all_templates(self)` — 获取所有模板
    - `async def get_templates_by_tag(self, tag)` — 根据标签获取模板
    - `async def search_templates(self, keyword)` — 搜索模板
    - `async def update_template(self, template_name, updates)` — 更新模板
    - `async def validate_template(self, template_name)` — 验证模板
  - `def get_template_manager()` — 获取模板管理器实例

## `adapters`  [adapter, 🔗被引用x2, 149行]
- 物理位置: `systems/tiandao/L4_0_engines/pipelines/infra/adapters.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.pipelines.infra.adapters`
- 说明: PipelineAdapters — 管道模块薄适配器
  - **class ScreenCaptureAdapter(BaseModule)** — 管道 screen_capture 适配器 → camera_eye + visual_perception_adapter
    - `def __init__(self, system)` 
    - `def capture(self)` 
    - `def capture_frame(self)` 
    - `def get_frame(self)` 
    - `def read(self)` 
  - **class ActionExecutorAdapter(BaseModule)** — 管道 action_executor 适配器 → system_orchestrator + unified_output_pipeline
    - `def __init__(self, system)` 
    - `def execute(self, action_command)` 
    - `def run(self, action_command)` 
    - `def call(self, action_command)` 
    - `def trigger(self, action_command)` 
  - **class MultimodalIntegrationAdapter(BaseModule)** — 管道 multimodal_integration 适配器 → mind_map + concept_graph
    - `def __init__(self, system)` 
    - `def receive_input(self)` 
    - `def receive(self)` 
    - `def process(self, data)` 
    - `def fuse(self, data)` 
    - `def forward(self, data)` 
  - **class SNNActionGeneratorAdapter(BaseModule)** — 管道 snn_action_generator 适配器 → spiking_cnn + spiking_rnn
    - `def __init__(self, system)` 
    - `def decode_action(self, spikes)` 
    - `def decode(self, spikes)` 
    - `def decode_spikes(self, spikes)` 
    - `def generate(self, spikes)` 
  - **class DataCollectorAdapter(BaseModule)** — 管道 data_collector 适配器 → learn_orchestrator + delta_updater
    - `def __init__(self, system)` 
    - `def collect(self)` 
    - `def gather(self)` 
    - `def sample(self)` 
    - `def poll(self)` 
  - **class LearningSchedulerAdapter(BaseModule)** — 管道 learning_scheduler 适配器 → weight_snapshots + memory_distiller
    - `def __init__(self, system)` 
    - `def ingest(self, data)` 
    - `def process(self, data)` 
    - `def update(self, data)` 
    - `def consume(self, data)` 
  - **class ModelUpdatePusherAdapter(BaseModule)** — 管道 model_update_pusher 适配器 → unified_output_pipeline + api_registry
    - `def __init__(self, system)` 
    - `def notify_model_updated(self, result)` 
    - `def notify(self, result)` 
    - `def push(self, result)` 
    - `def broadcast(self, result)` 
    - `def signal(self, result)` 
  - **class WorldModelDictWrapper(BaseModule)** — 管道 world_model 适配器 → world_model dict 转对象
    - `def __init__(self, system)` 
    - `def simulate(self, state)` 
    - `def predict(self, state)` 
    - `def forward(self, state)` 
    - `def rollout(self, state)` 
    - `def run(self, state)` 
    - `def verify_prediction(self, predicted, current)` 
    - `def verify(self, *args)` 
    - `def compare(self, *args)` 
    - `def check(self, *args)` 
    - `def process(self, *args)` 
  - `def attach_pipeline_adapters(system)` 

## `manager`  [manager, ⚠孤立, 146行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/classification/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.classification.manager`
- 说明: 分类管理器
  - **class ClassificationManager(BaseModule)** — 分类管理器
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化分类管理器
    - `async def classify_task(self, task_id, task_type, data, priority)` — 分类任务
    - `async def get_classification(self, task_id)` — 获取任务分类
    - `async def get_classifications_by_category(self, category)` — 根据分类获取任务分类
    - `async def get_classifications_by_priority(self, priority)` — 根据优先级获取任务分类
    - `async def get_all_classifications(self)` — 获取所有任务分类
    - `async def get_statistics(self)` — 获取分类统计
    - `def _calculate_average_confidence(self)` — 计算平均置信度
    - `async def update_classification(self, task_id, classification)` — 更新任务分类
    - `async def delete_classification(self, task_id)` — 删除任务分类
    - `async def cleanup_old_classifications(self, max_age)` — 清理旧的分类记录
  - `def get_classification_manager()` — 获取分类管理器实例

## `integration`  [integration, ⚠孤立, 144行]
- 物理位置: `systems/tiandao/L4_0_engines/research/claw/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.claw.integration`
- 说明: Claw-Code 模式集成 — ToolRegistry/Permission/Agent/Prompt/Sandbox 注入天道
  - `def upgrade_nl_router_with_agent()` — 将 chat_server.route_nl 升级为 AgentOrchestrator + ToolRegistry
  - `def upgrade_safety_base()` — 将 ImmutableSafetyBase 与 PermissionPipeline 集成
  - `def build_agent_system_prompt()` — 构建天道 Agent 系统提示词 — 替代硬编码字符串
  - `def apply_all_claw_integrations()` — 一次性注入所有 Claw-Code 模式

## `integration`  [integration, ⚠孤立, 142行]
- 物理位置: `systems/tiandao/L4_0_engines/evolution/self/improvement/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.evolution.self.improvement.integration`
- 说明: GenericAgent 模式集成 — 自完善系统注入天道模块
  - `def register_self_improvement_tools()` 
  - `def upgrade_intent_router_for_self_improvement()` 
  - `def wrap_chat_with_memory(chat_handler)` — 包装 chat 处理函数, 每轮自动注入上下文 + 结束后记忆
  - `def apply_all_generic_agent_integrations()` 

## `template_registry`  [registry, ⚠孤立, 136行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/templates/template_registry.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.templates.template_registry`
- 说明: 模板注册表
  - **class TemplateRegistry(BaseModule)** — 模板注册表
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化模板注册表
    - `async def _build_template_index(self)` — 构建模板索引
    - `def _determine_category(self, template)` — 确定模板分类
    - `async def register_template(self, template)` — 注册模板
    - `async def unregister_template(self, template_name)` — 注销模板
    - `async def get_templates_by_category(self, category)` — 根据分类获取模板
    - `async def get_all_categories(self)` — 获取所有分类
    - `async def search_templates(self, keyword)` — 搜索模板
    - `async def get_template_info(self, template_name)` — 获取模板信息
  - `def get_template_registry()` — 获取模板注册表实例

## `integration`  [integration, ⚠孤立, 135行]
- 物理位置: `systems/tiandao/L4_0_engines/research/memetics/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.memetics.integration`
- 说明: 模因引擎集成 — 注入到天道模块间传播网络
  - `def register_meme_tools()` 
  - `def _inject_meme(name, niche, steps, signals)` 
  - `def upgrade_intent_router_for_meme()` 
  - `def integrate_cognitive_with_meme()` 
  - `def apply_all_meme_integrations()` 

## `integration`  [integration, ⚠孤立, 134行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/chinese/enhanced/integration.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.chinese.enhanced.integration`
- 说明: 中文增强集成模块
  - **class ChineseEnhancedIntegration(BaseModule)** — 中文增强集成模块
    - `def __init__(self, config)` 
    - `def _init_permissions(self)` — 初始化模块权限
    - `def _register_data_processors(self)` — 注册数据处理器
    - `def _register_subscribers(self)` — 注册数据订阅者
    - `def _init_hardware_devices(self)` — 初始化硬件设备
    - `def acquire_hardware(self, hardware_id, module_id)` — 获取硬件设备的使用权
    - `def release_hardware(self, hardware_id)` — 释放硬件设备的使用权
    - `def add_data(self, data_type, data, source, metadata)` — 添加数据到数据池
    - `def get_data(self, data_type, count)` — 获取数据
    - `def get_chinese_data(self, count)` — 获取包含中文的数据
    - `def process(self, cnn_input, symbolic_input)` — 处理输入数据
    - `def get_stats(self)` — 获取系统统计信息
    - ... 另 1 个方法
  - **class ChineseEnhancedPerceptionSystem(BaseModule)** — 中文增强感知系统 - 集成中文处理、硬件管理和感知能力
    - `def __init__(self, config)` 
    - `def start(self)` — 启动系统
    - `def stop(self)` — 停止系统
    - `def _run(self)` — 系统运行循环
    - `def process_camera_input(self, camera_data)` — 处理摄像头输入
    - `def process_text_input(self, text)` — 处理文本输入
    - `def get_stats(self)` — 获取系统统计信息
  - `def _create_symbolic_cnn_integration_stub(**kwargs)` — 象性CNN集成存根（原始 symbolic_neural_network.py 不存在）
  - `def create_chinese_enhanced_integration(config)` — 创建中文增强集成实例
  - `def create_chinese_enhanced_perception_system(config)` — 创建中文增强感知系统实例

## `manager`  [manager, ⚠孤立, 124行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/profile/user/profile/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.profile.user.profile.manager`
- 说明: 用户画像管理器 — MetaPact USER.md + MEMORY.md 设计内化 边聊边收集用户偏好，结构化持久化
  - **class UserProfileManager(BaseModule)** — 用户画像收集器 — 边聊边补、永不覆盖
    - `def __init__(self, profile_dir)` 
    - `def _load(self)` 
    - `def _save(self)` 
    - `def on_interaction(self, text, sentiment, topic)` — 每次用户交互时调用 — 自动提取偏好 + 记忆
    - `def record_fact(self, key, value)` — 记录一个用户事实
    - `def record_preference(self, category, value)` — 记录一个偏好
    - `def _auto_extract_preferences(self, text)` — 从文本中自动提取偏好关键词
    - `def get_summary(self)` 
    - `def get_preference_string(self)` — 生成用户偏好的 Markdown 字符串
    - `def get_recent_context(self, count)` — 获取最近交互上下文
    - `def get_topic_stats(self)` 
    - `def to_consciousness_signal(self)` — 将用户画像转为意识信号注入认知矩阵

## `integrator`  [integration, 🔗被引用x1, 122行]
- 物理位置: `systems/tiandao/L4_0_engines/world/model/attention/flow/integrator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.world.model.attention.flow.integrator`
- 说明: 光流注意力整合器 - Attention Flow Integrator
  - **class OpticalFlowAttentionIntegrator(BaseModule)** — 光流注意力整合器
    - `def __init__(self, grid_size, attention_threshold)` 
    - `def compute_optical_flow(self, frame1, frame2)` — 计算稠密光流场
    - `def extract_attention_blocks(self, frame, flow)` — 从光流场中提取注意力色块
    - `def compute_focused_flow(self, flow, attention_blocks)` — 计算注意力加权的聚焦光流
    - `def generate_motion_summary(self, attention_blocks)` — 生成运动总结
    - `def process(self, frame1, frame2)` — 处理帧对，输出整合结果
    - `def get_stats(self)` — 获取统计信息
  - `def demo_attention_integration()` — 演示光流注意力整合

## `adapter`  [adapter, 🔗被引用x1, 120行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/execution/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.execution.adapter`
- 说明: 执行层适配器
  - **class ExecutionAdapter(BaseModule)** — 执行层适配器
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化执行层适配器
    - `async def execute_task(self, task_type, data, priority)` — 执行任务
    - `async def get_task_status(self, task_id)` — 获取任务状态
    - `async def get_all_tasks(self)` — 获取所有任务
    - `async def get_task_stats(self)` — 获取任务统计
    - `async def get_system_status(self)` — 获取执行层状态
    - `async def shutdown(self)` — 关闭执行层适配器
  - `def get_execution_adapter()` — 获取执行层适配器实例

## `coordinator`  [coordinator, ⚠孤立, 117行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/multi/agent/coordinator.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.multi.agent.coordinator`
- 说明: 多智能体协作框架 - MultiAgentCoordinator
  - **class AgentTask** — 
  - **class Agent** — 
    - `def __post_init__(self)` 
  - **class CoordinationResult** — 
  - **class MultiAgentCoordinator(BaseModule)** — 多智能体协作协调器
    - `def __init__(self)` 
    - `def _initialize_default_agents(self)` 
    - `def register_agent(self, agent)` 
    - `def unregister_agent(self, agent_id)` 
    - `def create_task(self, name, description, priority)` 
    - `def assign_task(self, task_id, agent_id)` 
    - `def coordinate(self, task_input)` 
    - `def _select_best_agent(self, task_input)` 
    - `def _execute_agent_task(self, agent, task_input)` 
    - `def get_system_status(self)` 

## `tts_adapter`  [adapter, 🔗被引用x3, 113行]
- 物理位置: `systems/tiandao/L4_0_engines/desktop/services/tts_adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.desktop.services.tts_adapter`
- 说明: TTSVoiceAdapter — 波值驱动的参数化语音合成
  - **class TTSVoiceAdapter(BaseModule)** — 波值→语音参数→PCM波形的适配器
    - `def __init__(self, backend)` 
    - `def _try_pyttsx3(self)` 
    - `def wave_to_voice(self, wave)` 
    - `def _get_timbre(self, freq)` 
    - `def synthesize(self, text, wave)` 
    - `def _wave_to_pcm(self, wave, duration_s)` 
    - `def generate_waveform(self, text, wave)` 
    - `def get_status(self)` 
    - `def _speak_async(self, text)` 
    - `def speak(self, text)` 
  - `def get_tts_adapter(backend)` 
  - `def say_text(text)` 

## `model_fusion`  [fusion, 🔗被引用x2, 108行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/optimization/model_fusion.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.optimization.model_fusion`
- 说明: 模型融合架构 - Model Fusion Architecture
  - **class FusionResult** — 
  - **class ModelInfo** — 
  - **class FusionStrategy(Enum)** — 
  - **class ModelFusion(Module)** — 
    - `def __init__(self, fusion_strategy, output_dim)` 
    - `def add_model(self, model_name, model, model_type, feature_dim)` 
    - `def set_model_weight(self, model_name, weight)` 
    - `def activate_model(self, model_name)` 
    - `def deactivate_model(self, model_name)` 
    - `def forward(self, inputs)` 
    - `def _get_model_input(self, model_name, inputs)` 
    - `def _fuse_features(self, features, model_info)` 
    - `def _weighted_sum_fusion(self, features, model_info)` 
    - `def _concatenation_fusion(self, features, model_info)` 
    - `def _dynamic_weighting_fusion(self, features, model_info)` 
    - `def _calculate_confidence(self, features, fused_features)` 
    - ... 另 1 个方法

## `registry`  [registry, 🔗被引用x1, 100行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/strategy/cognitive/strategy/registry.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.strategy.cognitive.strategy.registry`
  - **class CognitiveStrategyRegistry(BaseModule)** — 
    - `def __init__(self, name, config)` 
    - `def register(self, mode, strategy)` 
    - `def get_strategy(self, mode)` 
    - `def load_from_config(self, config_dict)` 
    - `def auto_select(self, context)` 
    - `def _compute_mode_fitness(self, mode, ctx, complexity, urgency)` 
    - `def modes(self)` 
    - `def get_stats(self)` 

## `fusion`  [fusion, ⚠孤立, 99行]
- 物理位置: `systems/tiandao/L4_1_models/multimodal/concept/graph/fusion/graph/fusion.py`
- 完整模块路径: `systems.tiandao.L4_1_models.multimodal.concept.graph.fusion.graph.fusion`
- 说明: 图神经网络融合层 - 利用图谱结构融合多模态信息
  - **class GraphFusionLayer(BaseModule)** — 图神经网络融合层
    - `def __init__(self, embedding_dim, num_layers)` — 初始化图融合层
    - `def build_adjacency(self, nodes, edges)` — 构建邻接矩阵
    - `def aggregate_features(self, nodes, adjacency)` — 使用GNN聚合特征
    - `def compute_fusion_attention(self, nodes)` — 计算融合注意力权重

## `aligner`  [align, 🔗被引用x2, 98行]
- 物理位置: `systems/tiandao/L4_0_engines/language/chinese/multimodal/aligner.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.language.chinese.multimodal.aligner`
- 说明: 中文多模态对齐器 — 四模态余弦相似度 + 象形联想构建
  - **class ModalityVector** — 一个模态的编码结果
  - **class MultimodalAlignmentResult** — 四模态对齐结果
    - `def to_dict(self)` 
  - **class ChineseMultimodalAligner** — 四模态对比对齐器 — 验证四个模态(音/形/意/象形)是否收敛到同一概念。
    - `def __init__(self, tracker)` 
    - `def compute_similarity(self, vec_a, vec_b)` 
    - `def align(self, audio_vec, glyph_vec, semantic_vec)` 
    - `def _build_pictographic_vector(self, glyph_vec, semantic_vec)` 

## `alignment`  [align, ⚠孤立, 88行]
- 物理位置: `systems/tiandao/L4_1_models/multimodal/concept/graph/fusion/cross/modal/alignment.py`
- 完整模块路径: `systems.tiandao.L4_1_models.multimodal.concept.graph.fusion.cross.modal.alignment`
- 说明: 跨模态对齐模块 - 对齐不同模态的特征表示
  - **class CrossModalAlignment(BaseModule)** — 跨模态对齐模块
    - `def __init__(self, embedding_dim, alignment_method)` — 初始化跨模态对齐模块
    - `def align_features(self, src_features, src_modality, tgt_modality)` — 对齐特征到目标模态空间
    - `def compute_similarity(self, features1, features2, modality1, modality2)` — 计算跨模态相似度
    - `def update_alignment(self, src_modality, tgt_modality, pairs, learning_rate)` — 更新对齐矩阵(对比学习风格)

## `representation_fusion`  [fusion, ⚠孤立, 80行]
- 物理位置: `common/L4_1_models/matrix/features/representation_fusion.py`
- 完整模块路径: `common.L4_1_models.matrix.features.representation_fusion`
- 说明: 表示融合 - 融合多个表示和结果
  - `def fuse_representations(representations, information_theory)` 
  - `def fuse_results(result1, result2, weight1, weight2)` 
  - `def fuse_results_with_spatio_temporal(result1, result2, result3, weight1, weight2, weight3)` 

## `integration`  [integration, ⚠孤立, 78行]
- 物理位置: `systems/tiandao/L4_0_engines/desktop/mano/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.desktop.mano.integration`
  - `def register_mano_tools()` 
  - `def upgrade_intent_router_for_mano()` 
  - `def apply_all_mano_integrations()` 

## `pipeline`  [pipeline, ⚠孤立, 78行]
- 物理位置: `systems/tiandao/L4_0_engines/research/shannon/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.shannon.pipeline`
  - `def create_tiandao_cognitive_pipeline()` — 创建天道认知管道 — 五阶段认知→动作→验证→记忆→报告
  - `def get_shannon_engine()` 

## `pipeline`  [pipeline, ⚠孤立, 77行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/visual/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.visual.pipeline`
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

## `aligner`  [align, ⚠孤立, 76行]
- 物理位置: `systems/tiandao/L4_1_models/world_model/component_set/alignment/state/aligner.py`
- 完整模块路径: `systems.tiandao.L4_1_models.world_model.component_set.alignment.state.aligner`
- 说明: 状态对齐组件
  - **class StateAligner(BaseAlignmentComponent)** — 状态对齐组件
    - `def __init__(self, model_names, config)` 
    - `def align(self, predictions)` — 对齐多个模型的预测
    - `def _compute_alignment(self, predictions)` — 计算对齐
    - `def compute_consistency(self, predictions)` — 计算预测的一致性分数

## `integration`  [integration, ⚠孤立, 72行]
- 物理位置: `systems/tiandao/L4_0_engines/world/simulation/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.world.simulation.integration`
  - `def register_simulation_tools()` 
  - `def upgrade_intent_router_for_simulation()` 
  - `def apply_all_simulation_integrations()` 

## `visual_pipeline`  [pipeline, ⚠孤立, 71行]
- 物理位置: `systems/tiandao/L4_0_engines/pipelines/neuroflow/visual_pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.pipelines.neuroflow.visual_pipeline`
- 说明: NeuroVisualPipeline: NeuroFlow 训练与推断编排器
  - **class NeuroVisualPipeline(Module)** — 
    - `def __init__(self, neuro_vae, xfm, vision_encoder, diffusion_decoder)` 
    - `def to(self, device)` 
    - `def train(self, mode)` 
    - `def eval(self)` 
    - `def encode_vision(self, image)` 
    - `def train_step(self, fmri, image)` 
    - `def encode_fmri_to_visual(self, fmri, steps)` 
    - `def decode_visual_to_fmri(self, image, steps)` 
    - `def generate_image_from_fmri(self, fmri, steps)` 
    - `def get_parameters(self)` 
    - `def save_checkpoint(self, path)` 
    - `def load_checkpoint(self, path)` 

## `pipeline`  [pipeline, 🔗被引用x1, 68行]
- 物理位置: `systems/tiandao/L4_0_engines/evolution/variants/pipeline.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.evolution.variants.pipeline`
- 说明: 天道进化引擎 — Evolver GEP Pipeline
  - **class EvolutionEngine(BaseModule)** — 进化引擎核心 — Evolver GEP Pipeline
    - `def __init__(self, gene_bank, strategy)` 
    - `def step(self, metrics)` 
    - `def adaptive_sleep_ms(self)` 
    - `def is_stable(self)` 

## `integration`  [integration, ⚠孤立, 68行]
- 物理位置: `systems/tiandao/L4_0_engines/language/llama/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.language.llama.integration`
  - `def register_graph_tools()` 
  - `def upgrade_intent_router_for_graph()` 
  - `def apply_all_llama_integrations()` 

## `aligner`  [align, ⚠孤立, 66行]
- 物理位置: `systems/tiandao/L4_1_models/world_model/component_set/alignment/feature/aligner.py`
- 完整模块路径: `systems.tiandao.L4_1_models.world_model.component_set.alignment.feature.aligner`
- 说明: 特征对齐组件
  - **class FeatureAligner(BaseAlignmentComponent)** — 特征对齐组件 - 使用特征空间对齐
    - `def __init__(self, model_names, config)` 
    - `def align(self, predictions)` — 对齐多个模型的预测
    - `def _feature_alignment(self, predictions)` — 执行特征对齐
    - `def compute_consistency(self, predictions)` — 计算预测的一致性分数

## `registry`  [registry, ⚠孤立, 65行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/hot_reload/hot/swap/registry.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.hot_reload.hot.swap.registry`
  - **class HotSwapRegistry(BaseModule)** — 
    - `def __init__(self)` 
    - `def register(self, model_id, model_data)` 
    - `def get_active(self)` 
    - `def get_active_id(self)` 
    - `def rollback(self)` 
    - `def get_swap_history(self, limit)` 
    - `def swap_count(self)` 

## `integration`  [integration, ⚠孤立, 64行]
- 物理位置: `systems/tiandao/L4_0_engines/research/micro/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.micro.integration`
  - **class MicroToolIntegrator(BaseToolIntegrator)** — microGPT 工具集成器 — 继承 BaseToolIntegrator 基类
    - `def _do_register(self)` 
  - `def register_micro_tools()` — 兼容旧接口 — 内部使用 MicroToolIntegrator
  - `def upgrade_intent_router_for_micro()` 
  - `def apply_all_micro_integrations()` 

## `architecture_exporter`  [exporter, ⚠孤立, 59行]
- 物理位置: `systems/tiandao/L4_0_engines/vision/visualization/architecture_exporter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.vision.visualization.architecture_exporter`
- 说明: 架构导出器 - 处理架构数据的导出
  - **class ArchitectureExporter(BaseModule)** — 架构导出器
    - `def __init__(self)` 
    - `def export(self, gene_sequence, format, file_path)` — 导出架构数据
    - `def _export_json(self, gene_sequence, file_path)` — 导出为JSON格式
    - `def _export_csv(self, gene_sequence, file_path)` — 导出为CSV格式
    - `def _export_txt(self, gene_sequence, file_path)` — 导出为TXT格式

## `agent_registry`  [registry, ⚠孤立, 58行]
- 物理位置: `systems/tiandao/L4_0_engines/research/shannon/agent_registry.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.shannon.agent_registry`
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

## `integration`  [integration, ⚠孤立, 57行]
- 物理位置: `systems/tiandao/L4_0_engines/research/shannon/integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.shannon.integration`
  - **class ShannonToolIntegrator(BaseToolIntegrator)** — Shannon 工具集成器 — 继承 BaseToolIntegrator 基类
    - `def _do_register(self)` 
  - `def register_shannon_tools()` — 兼容旧接口 — 内部使用 ShannonToolIntegrator
  - `def upgrade_intent_router_for_shannon()` 
  - `def apply_all_shannon_integrations()` 

## `manager`  [manager, ⚠孤立, 57行]
- 物理位置: `systems/tiandao/L4_0_engines/research/shannon/checkpoint/manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.shannon.checkpoint.manager`
  - **class CheckpointManager(BaseModule)** — Shannon Git checkpoint — 崩溃安全状态管理
    - `def __init__(self, state_dir)` 
    - `def checkpoint(self, agent_name, state)` — Shannon checkpoint — 保存当前状态
    - `def rollback(self)` — Shannon rollback — 恢复到上一个checkpoint
    - `def resume(self, agent_name)` — Shannon resume — 恢复最后匹配的checkpoint
    - `def get_last_checkpoint(self)` 
    - `def get_checkpoint_by_agent(self, agent_name)` 
    - `def clear(self)` 
    - `def _save_snapshot(self, cid, snapshot)` 
    - `def _hash_state(state)` 
    - `def stats(self)` 

## `component_manager`  [manager, ⚠孤立, 50行]
- 物理位置: `systems/tiandao/L4_0_engines/stc/core/component_manager.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.stc.core.component_manager`
- 说明: 组件管理器
  - **class ComponentManager(BaseModule)** — 组件管理器
    - `def __init__(self)` 
    - `async def initialize(self)` — 初始化组件管理器
    - `def register_component(self, component)` — 注册组件
    - `def unregister_component(self, component_name)` — 注销组件
    - `def get_component(self, component_name)` — 获取组件
    - `async def get_all_components(self)` — 获取所有组件
    - `def update_component_status(self, component_name, status, metadata)` — 更新组件状态
    - `def get_components_by_type(self, component_type)` — 根据类型获取组件
    - `def get_components_by_status(self, status)` — 根据状态获取组件
    - `def is_initialized(self)` — 检查组件管理器是否已初始化
  - `def get_component_manager()` — 获取组件管理器实例

## `cognitive_diffusion`  [fusion, ⚠孤立, 47行]
- 物理位置: `systems/tiandao/L4_1_models/world_model/component_set/cognitive_diffusion.py`
- 完整模块路径: `systems.tiandao.L4_1_models.world_model.component_set.cognitive_diffusion`
- 说明: 扩散预测组件
  - **class DiffusionPredictor(BaseCognitiveComponent)** — 扩散预测组件
    - `def __init__(self, state_dim, steps, config)` 
    - `def _linear_beta_schedule(self, timesteps)` — 线性beta调度
    - `def predict(self, state, horizon)` — 预测未来状态
    - `def _diffusion_step(self, state)` — 单步扩散预测
    - `def update(self, state)` — 更新认知状态
    - `def _resize_state(self, state)` — 调整状态维度

## `aligner`  [align, ⚠孤立, 43行]
- 物理位置: `systems/tiandao/L4_1_models/world_model/component_set/alignment/multi/model/aligner.py`
- 完整模块路径: `systems.tiandao.L4_1_models.world_model.component_set.alignment.multi.model.aligner`
- 说明: 多模型对齐组件
  - **class MultiModelAligner(BaseAlignmentComponent)** — 多模型对齐组件 - 协调多个世界模型的输出
    - `def __init__(self, model_names, config)` 
    - `def add_model(self, name, model)` — 添加模型
    - `def remove_model(self, name)` — 移除模型
    - `def align(self, predictions)` — 对齐多个模型的预测
    - `def compute_consistency(self, predictions)` — 计算预测的一致性分数
    - `def predict(self, state)` — 使用所有已注册模型进行预测并对齐

## `compat`  [compat, 🔗被引用x2, 39行]
- 物理位置: `systems/tiandao/L4_1_models/transformer/four/head/compat.py`
- 完整模块路径: `systems.tiandao.L4_1_models.transformer.four.head.compat`
- 说明: FourHeadAttention 兼容层——委托到 ModularAttention
  - **class FourHeadAttention(Module)** — 兼容包装——委托到 ModularAttention(variant=FOUR_HEAD)
    - `def __init__(self, d_model, d_k, num_heads, dropout, **kwargs)` 
    - `def forward(self, x, mask, **kwargs)` 
  - **class EnhancedFourHeadAttention(Module)** — 兼容包装——委托到 ModularAttention(variant=ENHANCED)
    - `def __init__(self, d_model, d_k, num_heads, dropout, intent_config, **kwargs)` 
    - `def forward(self, x, mask, reflection_bias, **kwargs)` 

## `bridge`  [bridge, ⚠孤立, 39行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/detect/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.detect.bridge`
- 说明: 检测到认知的桥接 — 脉冲编码 + 注意力分配
  - **class VisualSpikeTrain(BaseModule)** — 
    - `def __init__(self, dim, steps, threshold, decay)` 
    - `def encode(self, features)` 
    - `def reset(self)` 
  - **class DetectionBridge(BaseModule)** — 
    - `def __init__(self, dim)` 
    - `def bridge(self, boxes, scores, class_ids, img_shape)` 
    - `def to_spikes(self, features)` 
    - `def bridge_and_encode(self, boxes, scores, class_ids)` 

## `loader`  [loader, 🔗被引用x1, 38行]
- 物理位置: `systems/tiandao/L4_0_engines/knowledge/graph/kg/loader.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.knowledge.graph.kg.loader`
- 说明: 知识图谱批量加载器
  - `def load_from_file(filepath)` 
  - `def import_to_kg(kg, triples)` 
  - `def load_all(kg)` 

## `config_loader`  [loader, 🔗被引用x1, 37行]
- 物理位置: `systems/tiandao/L4_0_engines/world/model/config_loader.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.world.model.config_loader`
- 说明: 配置加载器 - Config Loader
  - `def load_world_model_config(config_path)` — 加载世界模型配置
  - `def get_optical_flow_config(mode)` — 获取光流配置

## `stream_integration`  [integration, ⚠孤立, 34行]
- 物理位置: `systems/tiandao/L4_0_engines/pipelines/streaming/stream_integration.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.pipelines.streaming.stream_integration`
  - `def register_frontend_tools()` 
  - `def upgrade_intent_router_for_frontend()` 
  - `def apply_all_frontend_integrations()` 

## `alignment_ensemble`  [align, ⚠孤立, 34行]
- 物理位置: `systems/tiandao/L4_1_models/world_model/component_set/alignment_ensemble.py`
- 完整模块路径: `systems.tiandao.L4_1_models.world_model.component_set.alignment_ensemble`
- 说明: 对齐集成组件
  - **class AlignmentEnsemble(BaseAlignmentComponent)** — 对齐集成组件 - 融合多种对齐策略
    - `def __init__(self, model_names, config)` 
    - `def align(self, predictions)` — 对齐多个模型的预测
    - `def compute_consistency(self, predictions)` — 计算预测的一致性分数

## `system_adapter`  [adapter, 🔗被引用x1, 28行]
- 物理位置: `systems/tiandao/L4_0_engines/research/perception/system_adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.research.perception.system_adapter`
- 说明: 感知系统适配器 - PerceptionSystemAdapter
  - `def get_perception_adapter(latent_dim)` — 获取 PerceptionSystemAdapter 单例
  - `def reset_perception_adapter()` — 重置单例（用于测试/重载）

## `target_aligner`  [align, 🔗被引用x1, 24行]
- 物理位置: `systems/tiandao/L4_0_engines/safety/alignment/target_aligner.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.safety.alignment.target_aligner`
- 说明: TargetAligner — 目标-执行 两末端对齐模块
  - **class TargetAligner(BaseModule)** — 两末端对齐 — 目标 ↔ 执行
    - `def __init__(self, bus)` 
    - `def set_target(self, concept, sample)` 
    - `def update_execution(self, canvas_state)` 
    - `def compute_gap(self)` 
    - `def adjust_target(self, gap, cognitive)` 

## `bridge`  [bridge, ⚠孤立, 19行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/visual/cognitive/bridge.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.visual.cognitive.bridge`
- 说明: 视觉认知桥接 — 视觉特征→认知状态转换（重导出真实实现）
  - `def get_visual_cognitive_bridge(entity_dim, time_steps, tau, encoding)` — 工厂函数 — _system_mount.yaml 的 init_method 入口。

## `iit_integration`  [integration, ⚠孤立, 17行]
- 物理位置: `systems/tiandao/L4_1_models/iit_integration.py`
- 完整模块路径: `systems.tiandao.L4_1_models.iit_integration`
- 说明: IIT 整合信息理论 — 重导出真实实现
  - `def get_iit_integration(entity_dim, time_steps, tau)` — 工厂函数 — _system_mount.yaml init_method 入口。

## `alignment`  [align, ⚠孤立, 16行]
- 物理位置: `common/L4_1_models/neural/subspace/alignment.py`
- 完整模块路径: `common.L4_1_models.neural.subspace.alignment`
- 说明: 子空间对齐器
  - **class SubspaceAlignment(BaseModule)** — 子空间对齐器 - 使用对比学习对齐多个模型到统一子空间
    - `def __init__(self, subspace, temperature)` 
    - `def compute_alignment_loss(self, model_features, labels)` 

## `fusion`  [fusion, ⚠孤立, 12行]
- 物理位置: `systems/tiandao/L4_1_models/multimodal/fusion/fusion.py`
- 完整模块路径: `systems.tiandao.L4_1_models.multimodal.fusion.fusion`
- 说明: 多模态融合 — 重导出真实实现
  - `def get_multimodal_fusion()` — 工厂函数 — _system_mount.yaml init_method 入口。

## `integrator`  [integration, 🔗被引用x2, 10行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/protocol/integrator.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.protocol.integrator`
- 说明: 认知集成器占位模块
  - **class CognitiveIntegrator(BaseModule)** — 认知集成器 - 占位实现
    - `def __init__(self, config)` 
    - `def process_cognitive_input(self, perception_data, context)` 
    - `def get_cognitive_state(self)` 
    - `def reset(self)` 

## `orchestrator`  [orchestrator, ⚠孤立, 9行]
- 物理位置: `common/L4_1_models/neural/brain/fluid/orchestrator.py`
- 完整模块路径: `common.L4_1_models.neural.brain.fluid.orchestrator`
- 说明: 脑液编排器 — 重导出真实实现
  - `def get_brain_fluid_orchestrator(entity_dim, time_steps, tau)` — 工厂函数 — _system_mount.yaml init_method 入口。

## `circuit_fusion`  [fusion, ⚠孤立, 8行]
- 物理位置: `systems/tiandao/L4_1_models/cognitive/vla/circuit_fusion.py`
- 完整模块路径: `systems.tiandao.L4_1_models.cognitive.vla.circuit_fusion`
- 说明: VLA模型与回路神经网络的融合实现
  - **class EnhancedVLACircuitFusion(BaseModule)** — 增强版VLA与回路神经网络融合模型 (STUB)
    - `def __init__(self, vla_feature_dim, circuit_hidden_dim)` 
    - `def forward(self, **kwargs)` 
    - `def process_multimodal(self, **kwargs)` 
    - `def get_model_summary(self)` 
  - **class VLACircuitFusionProcessor(BaseModule)** — 
    - `def __init__(self)` 
    - `def process(self, **kwargs)` 
    - `def get_summary(self)` 

## `orchestrator`  [orchestrator, ⚠孤立, 6行]
- 物理位置: `common/L4_1_models/matrix/orchestrator.py`
- 完整模块路径: `common.L4_1_models.matrix.orchestrator`
- 说明: 认知矩阵 - 编排器
  - `def process_spatio_temporal(visual_features, spatio_temporal_info, spatio_temporal_history)` 
  - `def process_hybrid(visual_features, complexity, uncertainty, spatio_temporal_info, spatial_complexity, temporal_complexity, adaptive_parameters, snn_layers, wave_history, spatio_temporal_history, markov_chain_config, markov_chain_integration)` 
  - `def orchestrate_visual_processing(instance, visual_input, category)` 

## `memory_preloader`  [loader, ⚠孤立, 4行]
- 物理位置: `systems/tiandao/L4_0_engines/cognitive/memory/memory/memory_preloader.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.cognitive.memory.memory.memory_preloader`
- 说明: 记忆预加载器 - 兼容占位
  - **class MemoryReport** — 
  - **class MemoryPreloader** — 
    - `def preload(self)` 

## `bridge`  [bridge, ⚠孤立, 1行]
- 物理位置: `systems/tiandao/L4_0_engines/evolution/continuous/bridge.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.evolution.continuous.bridge`
  - `def get_continuous_bridge()` 

## `coordinator`  [coordinator, ⚠孤立, 1行]
- 物理位置: `systems/tiandao/L4_0_engines/infra/integration/coordinator.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.infra.integration.coordinator`
  - `def get_integration_coordinator()` 

## `adapter`  [adapter, ⚠孤立, 1行]
- 物理位置: `systems/tiandao/L4_0_engines/language/tts/adapter.py`
- 完整模块路径: `systems.tiandao.L4_0_engines.language.tts.adapter`
  - `def get_tts_adapter()` 