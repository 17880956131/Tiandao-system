# -*- coding: utf-8 -*-
"""
Chat 服务内部辅助函数 — P168 代码长度治理提取

从 chat.py 提取：
  - _get_wb_executor / _get_internal_assembler / _try_internal_model
  - _teacher_correct / _route_log / _get_pet_distiller
  - _pet_record_dialogue / _derive_pet_expression / route_nl
"""
from __future__ import annotations

import concurrent.futures
import functools
import logging
import os
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger("ChatServer")


# [P168 修复] 内部全脑模型开关/超时：原定义在 chat.py 模块级，
# 拆分后 _try_internal_model 在 helpers 中使用，这里自给自足（配置驱动，与 chat.py 语义一致）。
# [P590 运行时成对抽象] 开关从"导入时常量"升级为"运行时可读函数"——
#   use_internal_model 与 adaptive_device.yaml cpu_ops 熔断可在服务运行时热切换
#   （5s TTL 缓存，避免每请求磁盘 I/O），无需重启服务。
_USE_INTERNAL_MODEL = False
_INTERNAL_MODEL_TIMEOUT_S = 120.0
_cfg_read_ts = 0.0  # [P590] 配置缓存时间戳


def _p604_should_circuit_break(op: str, cpu_ops, backend_exempt, current_backend) -> bool:
    """[P604 联动] 熔断决策：op ∈ cpu_ops 且 当前后端 ∉ backend_exempt.<op> → True(熔断)。
    backend_exempt 段缺失/空 → 行为完全不变（向后兼容）。与 training_engine._p604_exempt_force_cpu 同语义。"""
    if op not in (cpu_ops or []):
        return False
    exempt_list = (backend_exempt or {}).get(op, []) or []
    return current_backend not in exempt_list


def _p604_detect_backend() -> str:
    """[P604 联动] 探测当前推理计算后端（xpu/cuda/cpu），L8 失败兜底 cpu。"""
    try:
        from common.L3_0_base.hardware.capabilities import get_capability, scan_hardware
        _cap = get_capability() or scan_hardware()
        if _cap is not None:
            if getattr(_cap, "xpu_available", False):
                return "xpu"
            if getattr(_cap, "cuda_available", False):
                return "cuda"
        return "cpu"
    except Exception:  # noqa: BLE001 — L8
        return "cpu"


try:
    import os as _os
    import yaml as _yaml
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _ports_path = _get_cfg("server_ports", required=False)
    except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
        _ports_path = None
    if not _ports_path:
        try:
            from common.L5_0_core.path_canon import path_canon as _path_canon
            _ports_path = str(_path_canon.get_configs_dir("server_ports.yaml"))
        except Exception:  # noqa: BLE001
            _ports_path = None
    if _ports_path and _os.path.exists(_ports_path):
        with open(_ports_path, "r", encoding="utf-8") as _f:
            _ports_cfg = _yaml.safe_load(_f) or {}
        _chat_cfg = _ports_cfg.get("chat_server", {}) or {}
        _USE_INTERNAL_MODEL = bool(_chat_cfg.get("use_internal_model", False))
        _INTERNAL_MODEL_TIMEOUT_S = float(_chat_cfg.get("internal_model_timeout_s", 120))
except Exception:  # noqa: BLE001 — 任何配置读取失败 → 默认关闭内部模型（L8 零回归）
    _USE_INTERNAL_MODEL = False
    _INTERNAL_MODEL_TIMEOUT_S = 120.0


def _get_use_internal_model() -> bool:
    """[P590] 运行时读取内部模型开关（成对抽象熔断）。

    语义 = server_ports.yaml:chat_server.use_internal_model
           AND adaptive_device.yaml:adaptive_device.cpu_ops 不含 "inference"。

    两条熔断链：
      1. use_internal_model=false → 直接走外部端点（ollama/云端），不碰本地 torch
      2. cpu_ops 含 "inference" → 运行时强制 CPU 推理（XPU 驱动耦合熔断），
         即使 use_internal_model=true 也降级到外部端点

    TTL=5s：避免每请求磁盘 I/O，配置修改后 5s 内生效。
    L8：配置读取失败 → 保持上次值（零回归）。
    """
    global _USE_INTERNAL_MODEL, _cfg_read_ts
    import time as _time
    now = _time.time()
    if now - _cfg_read_ts < 5.0:
        return _USE_INTERNAL_MODEL
    _cfg_read_ts = now
    try:
        import os as _os2
        import yaml as _yaml2
        # 1. server_ports.yaml: use_internal_model
        try:
            from common.L3_0_base.config.config_router import get_config_path as _gcp
            pp = _gcp("server_ports", required=False)
        except Exception:
            pp = None
        if not pp:
            try:
                from common.L5_0_core.path_canon import path_canon as _pc
                pp = str(_pc.get_configs_dir("server_ports.yaml"))
            except Exception:
                pp = None
        enabled = _USE_INTERNAL_MODEL  # 默认保持上次值
        if pp and _os2.path.exists(pp):
            with open(pp, "r", encoding="utf-8") as _f:
                pc = _yaml2.safe_load(_f) or {}
            enabled = bool((pc.get("chat_server", {}) or {}).get(
                "use_internal_model", _USE_INTERNAL_MODEL))
        # 2. adaptive_device.yaml: cpu_ops 含 inference 且当前后端 ∉ backend_exempt.inference → 强制熔断
        try:
            from common.L3_0_base.config.config_router import load_yaml_config as _lyc
            ad_cfg = _lyc("adaptive_device", required=False) or {}
            ad = ad_cfg.get("adaptive_device", {}) or {}
            cpu_ops = ad.get("cpu_ops", []) or []
            if "inference" in cpu_ops:
                # [P604 联动] 后端豁免：当前后端 ∉ backend_exempt.inference 才熔断；
                #   backend_exempt 段缺失/空 → 行为完全不变（向后兼容）。
                if _p604_should_circuit_break("inference", cpu_ops,
                                              ad.get("backend_exempt", {}),
                                              _p604_detect_backend()):
                    enabled = False  # cpu_ops 熔断优先级最高
                # else: 当前后端在豁免列表 → 不熔断，保持 internal model 开启
        except Exception as e:
            logger.debug("_get_use_internal_model 操作失败: %s", e)  # adaptive_device 不可用 → 不熔断，保持 use_internal_model 值
        _USE_INTERNAL_MODEL = enabled
    except Exception as e:
        logger.debug("_get_use_internal_model 操作失败: %s", e)  # 读取失败保持上次值（L8 零回归）
    return _USE_INTERNAL_MODEL


def _get_internal_model_timeout() -> float:
    """[P590] 运行时读取内部模型超时（与开关同 TTL）。"""
    return _INTERNAL_MODEL_TIMEOUT_S


_WB_EXECUTOR = None

# [P168 修复] 内部全脑装配器单例：原定义在 chat.py 模块级，
# 拆分后 _get_internal_assembler 在 helpers 中使用，这里自给自足（避免 NameError）。
_internal_assembler = None

# [P168 修复] 超时异常别名 + 推理器：原定义在 chat.py 模块级，
# helpers 的 _teacher_correct / route_nl 使用，这里自给自足（避免 NameError）。
from concurrent.futures import TimeoutError as _FutTimeout  # noqa: E402

_reasoner = None
def _get_reasoner():
    """惰性获取推理器单例（与 chat.py 语义一致；失败 → None，调用方原逻辑兜底）。"""
    global _reasoner
    if _reasoner is None:
        try:
            from common.L4_0_engines.agents.reasoners.reasoner_factory import get_reasoner
            _reasoner = get_reasoner()
        except Exception:  # noqa: BLE001 — L8：推理器不可用 → None，原逻辑零回归
            _reasoner = None
    return _reasoner

_provider = None
def _get_provider():
    """[P1036] 惰性获取模型契约提供者单例（与 _get_reasoner 同构）。

    业务链路只依赖 ModelProvider 抽象，后端由 configs/model/model_providers.yaml
    的 active 字段决定（配置驱动，代码零硬编码）。
    L8：import/构造失败 → None，调用方回落 _get_reasoner()，原逻辑零回归。
    """
    global _provider
    if _provider is None:
        try:
            from common.L3_0_base.base.model_provider import get_provider
            _provider = get_provider()
        except Exception:  # noqa: BLE001 — L8：契约层不可用 → None，原逻辑零回归
            _provider = None
    return _provider


def _provider_complete(text: str, max_tokens: int) -> Optional[str]:
    """[P1036] 经模型契约层做一轮纯文本补全（provider 优先，reasoner 兜底）。

    返回非空文本 → 业务链路已真正解耦到 ModelProvider（_route_log 落铁证）；
    provider 为 None / 结果为空 / chat() 抛异常 → 返回 None，
    调用方回落原 _get_reasoner().reason_simple(...)（L8 零回归，向后兼容）。
    """
    p = _get_provider()
    if p is None:
        return None
    # 生产守卫：mock / mock_fallback 是契约层的确定性占位实现（仅用于零联网回环自检），
    # 不接管用户可见回复 —— 否则 active:mock 时闲聊气泡会退化成 "[mock] ..."。
    # 配置切到真实 provider（local_openai_compatible / third_party_template）即自动生效，
    # 解耦链路本身已接通，守卫只拦"占位实现冒充生产输出"。
    if str(getattr(p, "provider_id", "")) in ("mock", "mock_fallback"):
        _route_log("契约层命中占位 provider(mock)，不接管生产回复，降级 reasoner")
        return None
    try:
        from common.L3_0_base.base.model_provider import ChatMessage
        resp = p.chat([ChatMessage.user(text or "")], max_tokens=max_tokens)
        out = (getattr(resp, "content", "") or "").strip()
        if not out:
            return None  # complete() 语义：失败即空串 → 交由调用方兜底
        _route_log(f"契约层补全 provider_id={getattr(p, 'provider_id', '?')} "
                   f"model={getattr(resp, 'model', '')} ok={getattr(resp, 'ok', False)} "
                   f"len={len(out)}")
        return out
    except Exception as e:  # noqa: BLE001 — L8：chat() 可能抛 → 降级 reasoner
        _route_log(f"契约层补全异常(降级 reasoner): {e}")
        return None

def _get_wb_executor():
    global _WB_EXECUTOR
    if _WB_EXECUTOR is None:
        _WB_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="whole_brain_think")
    return _WB_EXECUTOR


def get_live_cognitive() -> dict:
    """[L2 具身感知反馈] 读全脑系统级认知状态（视觉→认知矩阵的 energy/attention/entropy）。

    全脑的感知输入在系统级（system_orchestrator 感知循环 → 视觉语义桥 → 认知矩阵），
    装配器 `_visual_cognitive_state` 是这条链路产出的实时认知状态；形象工程是它的反馈。
    依次尝试复用系统觉醒 BrainSoul 装配器 → 自建装配器；读不到 → 回退静态 cognitive（L8 零回归）。
    """
    try:
        asm = _get_internal_assembler()
        vs = getattr(asm, "_visual_cognitive_state", None)
        if isinstance(vs, dict):
            return {
                "energy": float(vs.get("energy", 0.5)),
                "attention": float(vs.get("attention", 0.5)),
                "entropy": float(vs.get("entropy", 0.5)),
            }
    except Exception as e:
        logger.debug("get_live_cognitive 操作失败: %s", e)
    return {
        "energy": float(cognitive.get("energy", 0.5)),
        "attention": float(cognitive.get("attention", 0.5)),
        "entropy": float(cognitive.get("entropy", 0.5)),
    }


_ASSEMBLY_TIMEOUT_S = 30.0  # 内部全脑装配超时（防 initialize() 卡死阻塞对话请求，P168 修复）
_assembly_in_progress = False  # 装配进行中互斥标记：装配中/已尝试失败 → 后续请求直接降级，不重复触发


def _get_internal_assembler():
    """延迟加载内部 DynamicBrainAssembler 单例

    [全脑接入系统 2026-08-19] 优先复用系统已觉醒 BrainSoul 共享实例：
    系统启动时（tiandao_system_init → SelfEvolvingOrchestrator.bootstrap）已装配
    全脑（BrainSoul.awaken，22 脑区/129 组件，生产权重加载）。对话路径直接复用该
    单例装配器，避免重复装配（重复装配会重开摄像头/麦克风、重复加载权重、耗时高）。
    L8：BrainSoul 未觉醒（独立跑 chat 进程等）→ 回退自建 DynamicBrainAssembler 单例。
    [P168 修复·P432] 独立 chat 进程下禁止自建装配：实测 DynamicBrainAssembler().initialize()
    在无系统上下文（无 BrainSoul）时 CPU 失控（2026-08-10 教训复现：CPU 空转 ~84% + 线程爆炸，
    5050 服务假死、ping 都不响应；本轮再实测复现）。自建装配线程一旦启动无法终止，会持续
    饿死请求处理。故独立进程 → 直接 None（对话走 reasoner/Agent 快路径，L8 零回归）；
    仅系统级环境（BrainSoul 觉醒，复用路径快）才启用全脑。用户可改 server_ports.yaml
    use_internal_model=false 显式关闭（当前 true 在独立进程下等效熔断）。
    """
    global _internal_assembler, _assembly_in_progress
    if _internal_assembler is not None:
        return _internal_assembler
    if _assembly_in_progress:
        return None
    _assembly_in_progress = True
    try:
        from whole_brain.interfaces.brain_soul import BrainSoul
        _soul = BrainSoul()
        _asm = getattr(_soul, "assembler", None)
        if _asm is not None:
            _internal_assembler = _asm
            print("[天道后端]   内部全脑模型 ✓ (复用系统觉醒 BrainSoul 共享装配)")
            return _internal_assembler
    except Exception as e:
        print(f"[天道后端]   复用系统 BrainSoul 失败(独立进程，跳过自建装配): {e}")
    # [P432] 独立进程无 BrainSoul → 不自建装配（防 CPU 失控拖垮服务）。
    _internal_assembler = None
    print("[天道后端]   内部全脑模型不可用（独立进程无 BrainSoul，对话走 reasoner/Agent）")
    return _internal_assembler

# 认知状态 (全局共享)
cognitive = {
    "energy": 0.65, "attention": 0.55, "entropy": 0.25,
    "intent": "", "intent_confidence": 0.5,
    "painting_gap": 0.7, "painting_progress": 0.0,
    # [L2 具身感知] 全脑当前"感受到什么"：桌宠感官(触觉/听觉/视觉)渗透进全脑后，这里记录语义摘要
    "perception": {"vision": "", "audio": "", "touch": "", "summary": ""},
    # [P460 阶段三·联动演绎] 最近一次系统任务结果：{kind, summary, ok} → SSE 推 task_result → 前端形象表达
    "task": None,
}

# Scene 声明式协议：surface 事件 rev（单调递增，前端据 base 检测丢补丁）
_scene_rev = [0]

# [修复] 导入 CHAT_PORT（从 chat.py 获取，避免未定义错误）
try:
    from common.L5_2_services.api.servers.chat import CHAT_PORT
except ImportError:
    CHAT_PORT = 5050  # 默认端口

print("[天道后端] 全部模块就绪 ✓")
print(f"[天道后端] 访问: http://localhost:{CHAT_PORT}\n")

# ═══════════════════════════════════════════
# 统一路由引擎 — 所有请求走 AgentRuntime (ReAct 模式)
# ═══════════════════════════════════════════

# 闲聊关键词 — 不需要工具，直接用推理器回复
_CHAT_KEYWORDS = (
    "你好", "hello", "hi", "嗨", "在吗", "谢谢", "thanks",
    "再见", "bye", "好的", "ok",
)

# Agent 任务并发控制：Ollama 单实例串行推理，用全局锁串行化 Agent 任务，
# 避免多个 Agent 并发排队互相拖慢；锁等待超时后降级 reason_simple 直接回复，
# 保证用户永远能收到回复（不无限卡死）。
_AGENT_TIMEOUT_S = 60
_agent_lock = threading.Lock()


def _try_internal_model(text: str) -> Optional[str]:
    """P30-3: 优先调用内部全脑模型，返回 text_output。

    [全脑接入系统 2026-08-19] 超时保护：run_information_flow 放入独立线程池，
    result(timeout) 超时即 L8 降级（返回 None → route_nl 走 reasoner/Agent 兜底），
    防单次全脑推理无限阻塞 5050 服务响应（2026-08-10 失控教训，维度错误已根治）。

    Returns:
        内部模型生成的中文文本；若不可用返回 None。
    """
    if not _get_use_internal_model():  # [P590] 运行时读取（非导入时常量）
        return None
    assembler = _get_internal_assembler()
    if assembler is None:
        return None

    def _run() -> Optional[str]:
        import numpy as np
        # 构造输入：仅文本模态（编码为 768 维向量）
        from common.L5_2_services.language.tokenizer import TiandaoTokenizer
        tok = TiandaoTokenizer()
        ids = tok.encode(text, max_len=64)
        # 用 tokenizer ids 转为 768 维向量（重复填充）
        vec = np.zeros(768, dtype=np.float32)
        for i, tid in enumerate(ids[:64]):
            vec[i * 12 % 768] = (tid % 1000) / 1000.0
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm

        inputs = {
            "text": vec.reshape(1, -1),
            "_scene_meta": {
                "scene": "用户对话",
                "text": text,
                "vision_prompt": "",
                "audio_prompt": "",
                "touch_prompt": "",
                "color": "",
                "concepts": [text[:8]],
            },
        }
        result = assembler.run_information_flow(inputs)
        if isinstance(result, dict):
            return result.get("text_output") or None
        return None

    try:
        _ex = _get_wb_executor()
        _fut = _ex.submit(_run)
        try:
            return _fut.result(timeout=_INTERNAL_MODEL_TIMEOUT_S)
        except concurrent.futures.TimeoutError:
            print(f"[路由] 内部全脑模型超时(>{_INTERNAL_MODEL_TIMEOUT_S:.0f}s)，L8 降级")
            # 后台线程继续跑完（run_information_flow 正常时限内自行结束），
            # 调用方立即降级，服务响应不被阻塞。不可 cancel（任务已开始执行）。
            return None
    except Exception as e:
        print(f"[路由] 内部模型调用失败: {e}")
    return None


def _teacher_correct(internal_text: str, user_text: str) -> Optional[str]:
    """P30-3: 教师模型（Ollama）校正内部模型输出

    策略：
      - 若内部输出为空或过短（<5字符），让 teacher 直接回复
      - 否则让 teacher 对内部输出做简短润色（max_tokens=120）
      - teacher 不可用时返回 internal_text 原文
    """
    if not internal_text or len(internal_text) < 5:
        try:
            return (_get_reasoner().reason_simple(user_text, max_tokens=200)
                    if _get_reasoner() else internal_text) or internal_text
        except Exception:
            return internal_text
    try:
        prompt = f"用户问：{user_text}\n系统意识输出：\n{internal_text}\n请用一句话简短总结系统的意识状态："
        corrected = (_get_reasoner().reason_simple(prompt, max_tokens=120)
                     if _get_reasoner() else None)
        if corrected and len(corrected) > 5:
            return f"{internal_text}\n\n〔教师校正〕{corrected}"
    except Exception as e:
        logger.debug("_teacher_correct 操作失败: %s", e)
    return internal_text


def _route_log(msg: str) -> None:
    """路由调试日志：追加写文件（stdout 在 waitress 下捕获不可靠）。"""
    try:
        import os as _os
        import time as _time
        from common.L5_0_core.path_canon import PROJECT_ROOT as _PR
        _logp = _os.path.join(str(_PR), "tmp", "chat_route.log")
        with open(_logp, "a", encoding="utf-8") as _f:
            _f.write(f"[{_time.strftime('%H:%M:%S')}] {msg}\n")
    except Exception as e:
        logger.debug("_route_log 操作失败: %s", e)


# ═══════════════════════════════════════════
# 桌宠隔线蒸馏接线（P2 · 2026-08-25）
#   外部 teacher 模型(云端/第三方) → 桌宠(交互采集) → 本地 student 模型训练。
#   本段提供：单例辅助 + 对话回流沉淀 + 采集/教师/状态端点。
#   硬约束：L8（任一依赖不可用 → 静默降级，原行为零回归）。
# ═══════════════════════════════════════════
def _get_pet_distiller():
    """桌宠隔线蒸馏单例（L8：禁用/异常 → None，调用方原行为零回归）。"""
    try:
        from common.L4_0_engines.cognitive.pet_distiller import PetDistiller
        d = PetDistiller.get_instance()
        return d if (d is not None and d.ok) else None
    except Exception as e:  # noqa: BLE001 — L8
        print(f"[蒸馏] 桌宠蒸馏未激活（降级原行为）: {e}")
        return None


def _pet_record_dialogue(user_text: str, reply_text: str) -> None:
    """把本轮对话写入桌宠蒸馏沉淀池（interaction 样本；L8 失败静默）。"""
    d = _get_pet_distiller()
    if d is None:
        return
    try:
        d.record_rollout(user_text or "", reply_text or "", kind="interaction")
    except Exception as e:  # noqa: BLE001 — L8
        print(f"[蒸馏] 对话沉淀失败（静默）: {e}")


def _derive_pet_expression(reply_text: str, cs: Optional[dict]) -> Optional[dict]:
    """把回复语义 + 认知状态推导为前端可渲染的 {mood, pose, intensity}。

    供流式生成器下发 emotion/motion SSE 事件；异常返回 None（调用方跳过，零回归）。
    """
    try:
        from common.L4_0_engines.cognitive.pet_expression import (
            derive_expression, derive_muscle_activations)
        cs = cs or {}
        expr = derive_expression(
            reply_text or "",
            emotion=cs.get("emotion"),
            valence=cs.get("valence"),
            arousal=cs.get("arousal"),
            energy=cs.get("energy"),
        )
        # [P460 肌肉群] 附带连续肌肉激活向量（驱动 VRM blendshape 面部移动）
        expr["muscles"] = derive_muscle_activations(
            reply_text or "",
            emotion=cs.get("emotion"),
            valence=cs.get("valence"),
            arousal=cs.get("arousal"),
            energy=cs.get("energy"),
        )
        return expr
    except Exception as e:  # noqa: BLE001 — L8
        print(f"[表情] 桌宠表达推导失败（跳过，零回归）: {e}")
        return None


def route_nl(text: str) -> dict:
    """统一路由：内部模型优先 → teacher 校正 → Agent 兜底

    P30-3 改造：
      1. 优先调用 DynamicBrainAssembler.run_information_flow 获取 text_output
      2. teacher（Ollama）对内部输出做简短校正/润色
      3. 任务型请求仍走 AgentRuntime（ReAct 模式）
      4. 兜底：teacher 直接回复
    """
    result = {
        "type": "general",
        "text": "",
        "cognitive": dict(cognitive),
        "intent": {},
        "instruction": None,
    }

    import time as _time
    _t0 = _time.time()
    _route_log(f"route_nl 进入 text={text[:40]!r}")

    # ── P30-3: 优先调用内部全脑模型 ──
    internal_text = _try_internal_model(text)
    if internal_text:
        # teacher 校正（可选）
        final_text = _teacher_correct(internal_text, text)
        result["type"] = "internal_model"
        result["text"] = final_text
        result["internal_text"] = internal_text  # 保留原始内部输出
        return result

    # ── P1 统一接入层：注册表默认端点为外部端点时，全脑静默则走统一调用 ──
    # 默认 default=whole_brain（internal）→ _model_registry.chat 返回 None → 原逻辑零回归。
    # 仅当配置改默认端点为 external（如 local_qwen/deepseek）时，这里作为统一入口生效。
    try:
        from common.L4_0_engines.cognitive.model_access import ModelEndpointRegistry
        _ep_name = ModelEndpointRegistry.get_instance().get_default_name()
        _ep = ModelEndpointRegistry.get_instance().resolve_endpoint(_ep_name) if _ep_name else None
        if _ep and _ep.get("type") == "openai_compatible":
            _route_log(f"统一接入层：默认端点 {_ep_name}（外部），走 openai_compatible 调用")
            ext_text = ModelEndpointRegistry.get_instance().chat(
                _ep_name, text)
            if ext_text:
                result["type"] = "endpoint"
                result["text"] = ext_text
                result["endpoint"] = _ep_name
                _route_log(f"route_nl 返回 type={result['type']} endpoint={_ep_name} "
                           f"elapsed={round(_time.time()-_t0,1)}s")
                return result
    except Exception as _e:  # noqa: BLE001 — L8 注册表异常不阻断原逻辑
        print(f"[路由] 统一接入层调用失败(降级原逻辑): {_e}")

    # ── 纯闲聊：契约层优先（P1036 解耦）→ 推理器兜底 ──
    t_lower = (text or "").lower().strip()
    if t_lower in _CHAT_KEYWORDS or len(t_lower) < 4:
        resp = _provider_complete(text, max_tokens=80)
        if not resp:
            resp = (_get_reasoner().reason_simple(text, max_tokens=80)
                    if _get_reasoner() else "你好呀~")
        result["type"] = "general"
        result["text"] = resp
        return result

    # ── 任务型：走 AgentRuntime (ReAct 模式)，全局锁串行化 + 锁等待超时降级 ──
    try:
        from common.L4_0_engines.agents.integration import run_agent_task
        _route_log("任务型：等待 Agent 锁")
        _locked = _agent_lock.acquire(timeout=_AGENT_TIMEOUT_S)
        if not _locked:
            _route_log(f"Agent 锁等待超时({_AGENT_TIMEOUT_S}s)，降级")
            raise _FutTimeout("agent lock timeout")
        try:
            _route_log("任务型：执行 run_agent_task")
            r = run_agent_task(text, max_iterations=3, use_reasoner=True)
        finally:
            _agent_lock.release()
        _route_log(f"任务型：Agent 已返回 elapsed={round(_time.time()-_t0,1)}s")
        if r.get("ok"):
            inner = r.get("result", {})
            if isinstance(inner, dict):
                result["type"] = "agent"
                result["text"] = str(inner.get("final_answer", ""))[:1000]
                result["agent"] = {
                    "iterations": inner.get("iterations"),
                    "tool_calls": inner.get("tool_calls"),
                    "session_id": inner.get("session_id"),
                    "budget": inner.get("budget"),
                }
                return result
    except _FutTimeout:
        _route_log(f"Agent 超时({_AGENT_TIMEOUT_S}s)，降级直接回复")
    except Exception as e:
        print(f"[路由] Agent 执行失败: {e}")

    # ── 兜底：契约层优先（P1036 解耦）→ 推理器直接回复 ──
    resp = _provider_complete(text, max_tokens=120)
    if not resp:
        resp = (_get_reasoner().reason_simple(text, max_tokens=120)
                if _get_reasoner() else "系统正在处理中，请稍后再试。")
    result["type"] = "general"
    result["text"] = resp or "系统正在处理中，请稍后再试。"
    _route_log(f"route_nl 返回 type={result['type']} elapsed={round(_time.time()-_t0,1)}s")
    return result


# ═══════════════════════════════════════════
# 用户认证模块


# ── Flask app url_map 快照 + 进程内命中计数（上线闸门对账证据，L8 防御）─────────

def wire_gate_url_map_evidence(app: Any, app_label: str) -> Optional[Dict[str, int]]:
    """启动期接线：装进程内命中计数器 → 落启动快照（空计数）→ 注册退出刷新。

    配置入口: ``gate.backend.runtime_evidence``：
      - ``url_map_snapshot`` 主壳快照路径；``app_snapshots`` 按 label 匹配独立 app 条目；
      - ``traffic.refresh_on_exit`` 进程正常退出时用累积计数再 dump 一次。

    语义边界：计数仅反映**本进程观测生命周期内**的请求，不是全局/跨实例结论；
    强杀/断电不跑 atexit，退出证据丢失，由审计侧证据缺失守卫兜底，不误判 CRITICAL。

    L8 防御：任一步失败降级，不阻断服务；连接器保持纯净，配置读取在本 L5 调用侧。
    返回计数器引用（拿不到为 None，调用方回退 hits=None）。
    """
    try:
        import atexit
        from common.L3_0_base.config.config_router import load_yaml_config
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        from common.L2_0_tools.connectors.url_map_snapshot import (
            install_request_hit_counter, dump_app_url_map, build_observed_hits)

        raw = load_yaml_config("launch_gate", required=False) or {}
        gate = raw.get("gate", raw) if isinstance(raw, dict) else {}
        rt = ((gate.get("backend") or {}).get("runtime_evidence") or {})
        if not rt.get("enabled", True):
            return None

        snap_rel = ""
        for entry in rt.get("app_snapshots") or []:
            if isinstance(entry, dict) and str(entry.get("label") or "") == str(app_label):
                snap_rel = str(entry.get("snapshot") or "")
                break
        if not snap_rel:
            snap_rel = str(rt.get("url_map_snapshot") or "")
        if not snap_rel:
            return None
        snap_path = (snap_rel if os.path.isabs(snap_rel)
                     else os.path.join(str(PROJECT_ROOT), snap_rel))

        counter = install_request_hit_counter(app)
        # 启动期计数器为空 {}：空 dict 仍是 dict，未出现端点按缺键处理，不会造假零流量
        dump_app_url_map(app, snap_path, hits=counter, app_label=str(app_label))

        traffic = rt.get("traffic") or {}
        if traffic.get("refresh_on_exit", True) and counter is not None:
            def _flush_on_exit() -> None:
                try:
                    dump_app_url_map(app, snap_path,
                                     hits=build_observed_hits(app, counter),
                                     app_label=str(app_label))
                except Exception as exc:  # noqa: BLE001 — 退出刷新失败不阻断退出
                    logger.debug("[url_map 快照] 退出刷新跳过(L8, label=%s): %s",
                                 app_label, exc)
            atexit.register(_flush_on_exit)
        return counter
    except Exception as exc:  # noqa: BLE001 — L8: 接线失败绝不阻断服务
        logger.debug("[url_map 快照] 接线跳过(L8 不阻断服务, label=%s): %s",
                     app_label, exc)
        return None
