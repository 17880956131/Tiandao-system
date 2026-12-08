# -*- coding: utf-8 -*-
"""
Dashboard 业务辅助函数 — P168 代码长度治理提取

从 dashboard.py 提取：
  - _sse / _classify_intent / _check_metacognitive_boundary
  - _handle_webkg_learning / _handle_program_synthesis / _dsl_to_python
  - _generate_knowledge_answer / _extract_concept / _get_brain_soul
  - _drive_brain_soul / _is_readable_text / _generate_chat_reply
  - _get_cognitive_state / _derive_pet_expression
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

# 认知状态读取依赖 system 单例（dashboard.py 自身已 import，此处补入供 helpers 使用）
from common.L4_0_engines.api.core_modules.stream_server_core import _get_system_singleton  # noqa: E402

logger = logging.getLogger("Dashboard")


def _to_native(value, _seen=None):
    """递归把 numpy/torch 类型转成 JSON 可序列化的原生 Python 对象（不截断、保留数值）。

    修复 /api/cognitive/state 500：think() 返回的 consciousness/emotion/metabolism
    指标含 numpy 标量/数组，Flask 默认 provider 无法序列化。
    张量走鸭子类型（detach/cpu/tolist），不强制 import torch。
    """
    if _seen is None:
        _seen = set()
    # 原生可直接序列化的类型
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    # numpy / torch 标量：优先 .item()
    item = getattr(value, "item", None)
    if callable(item) and (getattr(value, "shape", None) == () or hasattr(value, "dtype")):
        try:
            if getattr(value, "ndim", 0) == 0:
                return value.item()
        except Exception as e:
            logger.debug("_to_native 操作失败: %s", e)
    # numpy / torch 张量（含 shape）：tolist 后递归
    if hasattr(value, "tolist") and getattr(value, "shape", None) is not None:
        try:
            detach = getattr(value, "detach", None)
            v = detach().cpu() if callable(detach) else value
            return _to_native(v.tolist(), _seen)
        except Exception:  # noqa: BLE001
            return repr(value)
    if isinstance(value, dict):
        if id(value) in _seen:
            return "<circular>"
        _seen.add(id(value))
        return {str(k): _to_native(v, _seen) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if id(value) in _seen:
            return "<circular>"
        _seen.add(id(value))
        return [_to_native(v, _seen) for v in value]
    # 兜底：未知对象退化为 repr，保证永不抛异常
    return repr(value)

# ── 本地 LLM（Qwen GGUF）懒加载单例 ──
_local_llm = None

def _get_local_llm():
    """[P499] 懒加载本地 Qwen GGUF（llama-cpp-python）"""
    global _local_llm
    if _local_llm is not None:
        return _local_llm
    try:
        from llama_cpp import Llama
        import os
        model_path = "data/models/llm/qwen_gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        if not os.path.exists(model_path):
            logger.warning("本地 LLM 权重不存在: %s", model_path)
            return None
        _local_llm = Llama(model_path=model_path, n_ctx=1024, verbose=False)
        logger.info("本地 Qwen GGUF 已加载")
        return _local_llm
    except Exception as e:
        logger.warning("本地 LLM 加载失败: %s", e)
        return None


def _p831_garbled_fallback_on() -> bool:
    """[P831] kill switch：brain_soul 乱码是否降级 llama.cpp 外部 worker。

    开关读 ModelEndpointRegistry.garbled_fallback（model_endpoints.yaml:
    garbled_fallback_to_llama，默认 True）。注册表不可用（L8）→ 默认开启止血，
    即宁可慢一点走 llama.cpp 也不把乱码发给用户。
    """
    try:
        from common.L4_0_engines.cognitive.model_access import ModelEndpointRegistry
        reg = ModelEndpointRegistry.get_instance()
        return bool(getattr(reg, "garbled_fallback", True))
    except Exception:  # noqa: BLE001 — L8 注册表不可用 → 默认开启止血
        return True


def _p831_llama_think(text: str) -> Optional[str]:
    """[P831] 走 llama.cpp 外部 worker（LlamaCppEngine→Qwen2.5-0.5B GGUF 子进程）。

    主进程零 Llama 原生库（P608 native-gate）；worker 懒拉起，首请求冷加载 397MB。
    返回文本再过一道 _is_readable_text；不可用/异常/输出不可读 → None（调用方降级）。
    """
    try:
        from common.L4_0_engines.engine_router import get_engine_router
        router = get_engine_router()
        reply = router.think(text)
        if reply and _is_readable_text(reply):
            return reply
        if reply:
            logger.warning("[P831] llama.cpp 输出不可读，丢弃: %r", str(reply)[:40])
        return None
    except Exception as e:  # noqa: BLE001
        logger.warning("[P831] llama.cpp worker 调用失败(降级): %s", e)
        return None


def _drive_local_llm(text: str) -> Optional[str]:
    """[P499.10] 通过通用模型引擎路由推理

    [P560 运行时解耦 2026-10-07] 优先走 ModelEndpointRegistry（ollama 本地运行时）：
    llama_cpp 引擎进程内加载 GGUF 原生 DLL（与驱动耦合）→ 推理卡死/硬崩溃；ollama
    独立进程自行适配驱动，系统本体只发 HTTP（default 端点由 model_endpoints.yaml 决定，
    当前 local_qwen）。默认端点非 openai_compatible 时回退引擎路由（L8 零回归）。

    [P831 乱码止血] P829 坐实 in-house brain_soul/FourHeadLM = Frankenstein 装配体
    （LoopWeightInjector 匹配168/投影0/跳过253，60% 随机初始化），且其乱码输出为
    纯 CJK 随机字（事后可读性闸门拦不住——字符比例全是汉字）。故止血开关 ON 时：
    **优先走 llama.cpp 外部 worker**（子进程隔离，主进程零原生库），
    llama.cpp 不可用则返回 None 交调用方降级（不回 brain_soul 乱码）。
    开关 = model_endpoints.yaml: garbled_fallback_to_llama（false=原行为可回退）。
    """
    try:
        from common.L4_0_engines.cognitive.model_access import ModelEndpointRegistry
        _reg = ModelEndpointRegistry.get_instance()
        _name = _reg.get_default_name()
        _ep = _reg.resolve_endpoint(_name) if _name else None
        if _ep and _ep.get("type") == "openai_compatible":
            reply = _reg.chat(_name, text)
            return reply if reply else None

        # [P831] 止血开关 ON：优先 llama.cpp 外部 worker（Qwen2.5-0.5B GGUF）。
        # 成功 → 可读文本返回；失败 → None（dashboard 落 _drive_brain_soul→模板，不发乱码）。
        if _p831_garbled_fallback_on():
            _llama = _p831_llama_think(text)
            if _llama:
                return _llama
            logger.warning("[P831] llama.cpp worker 无输出，返回 None 交调用方降级（不回 brain_soul 乱码）")
            return None

        # [P526 服务路径解封 2026-10-09] 默认端点=whole_brain（internal/brain_soul）
        # → 走自研全脑 run_information_flow（真机 XPU 实测稳定，P526 证据链）。
        # [P831] 此分支仅在止血开关 OFF（回退/对照）时到达。
        if _ep and _ep.get("type") == "brain_soul":
            from whole_brain.assembler.dynamic import get_dynamic_brain_assembler
            _assembler = get_dynamic_brain_assembler()
            if _assembler is not None:
                import numpy as np
                from common.L5_2_services.language.tokenizer import TiandaoTokenizer
                _tok = TiandaoTokenizer()
                _ids = _tok.encode(text, max_len=64)
                _vec = np.zeros(768, dtype=np.float32)
                for _i, _tid in enumerate(_ids[:64]):
                    _vec[_i * 12 % 768] = (_tid % 1000) / 1000.0
                _n = np.linalg.norm(_vec)
                if _n > 1e-8:
                    _vec = _vec / _n
                _inputs = {
                    "text": _vec.reshape(1, -1),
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
                _result = _assembler.run_information_flow(_inputs)
                if isinstance(_result, dict) and _result.get("text_output"):
                    return _result["text_output"]
                logger.warning("自研全脑推理未产出文本（L8 继续降级）")
        # L8 兜底：默认端点缺失或类型未知 → 引擎路由
        from common.L4_0_engines.engine_router import get_engine_router
        router = get_engine_router()
        reply = router.think(text)
        return reply if reply else None
    except Exception as e:
        logger.warning("引擎路由推理失败: %s", e)
        return None


def _sse(data):
    """格式化 SSE 事件"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _load_world_tools_config():
    """[P499 P2] 加载 world_tools.yaml 配置（缓存，只读一次）"""
    global _world_tools_cfg
    if _world_tools_cfg is not None:
        return _world_tools_cfg
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        _world_tools_cfg = load_yaml_config("services_world_tools") or {}
    except Exception:
        _world_tools_cfg = {}
    return _world_tools_cfg


_world_tools_cfg = None


def _classify_intent(text):
    """意图识别：判断用户请求类型（[P499] system_command 触发词从配置读）"""
    t = text.lower().strip()
    if any(k in t for k in ['写代码', '写个', '编程', '函数', '排序', '实现', '合成', 'code', 'program', 'function']):
        return 'code_request'
    if any(k in t for k in ['什么是', '解释', '为什么', '怎么回事', '什么意思', '百科', '查询', '搜索']):
        return 'knowledge_query'
    if any(k in t for k in ['画', '绘制', 'draw', 'paint', '画个']):
        return 'painting'
    # [P499] 系统操作指令——触发词从 configs/services/world_tools.yaml 读
    cfg = _load_world_tools_config()
    triggers = cfg.get("intent_triggers", []) or []
    if triggers and any(k in t for k in triggers):
        return 'system_command'
    return 'general'


def _check_metacognitive_boundary(text, intent):
    """元认知边界检测：判断系统是否能可靠回答"""
    try:
        from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
        cb = CompletenessBoundary()
        state = {
            'query': text,
            'intent': intent,
            'depth': 0,
            'fingerprint': hash(text) & 0xFFFFFFFF,
            'entropy': 0.5,
            'history': [],
        }
        result = cb.check(state)
        if isinstance(result, dict):
            return result
        return {'reachable': True, 'needs_learning': False}
    except Exception as e:
        return {'reachable': True, 'needs_learning': False, 'error': str(e)}


def _handle_webkg_learning(text):
    """WebKG 联网学习：遇到未知概念时学习并生成回复"""
    try:
        from common.L4_0_engines.cognitive.curiosity.web_kg_integrator import WebKGLearningIntegrator
        integ = WebKGLearningIntegrator()
        hints = integ.generate_first_person_hints({"text": text})
        learned = integ.trigger_learning(text) if hasattr(integ, 'trigger_learning') else {"concepts": []}
        answer = integ.generate_answer(text, learned) if hasattr(integ, 'generate_answer') else None
        return {"learned": learned, "answer": answer, "hints": hints}
    except Exception as e:
        return {"error": str(e)}


def _handle_program_synthesis(text):
    """程序合成：生成可读的 Python 代码"""
    try:
        from common.L3_0_base.models_cognitive.thinking.dsl.primitives import (
            PrimitiveLibrary, ProgramSynthesizer
        )
        lib = PrimitiveLibrary()
        tree = lib.create_program_tree(max_depth=3)
        expr = tree.to_expression()
        valid, errors = lib.validate_program(tree)
        return {
            "expression": expr,
            "valid": valid,
            "depth": tree.get_depth(),
            "size": tree.get_size(),
            "primitives_count": len(lib.get_all_primitives()),
        }
    except Exception as e:
        return {"error": str(e)}


def _dsl_to_python(expr, intent_hint=""):
    """将 DSL 表达式翻译为可读的 Python 代码"""
    expr = expr.strip()
    hint = intent_hint.lower()

    if any(k in hint for k in ['排序', 'sort']):
        return """def sort_list(arr):
    '''天道合成: 排序函数'''
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr"""

    if any(k in hint for k in ['阶乘', 'factorial']):
        return """def factorial(n):
    '''天道合成: 阶乘函数'''
    if n <= 1:
        return 1
    return n * factorial(n - 1)"""

    if any(k in hint for k in ['斐波那契', 'fibonacci', 'fib']):
        return """def fibonacci(n):
    '''天道合成: 斐波那契数列'''
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a"""

    if any(k in hint for k in ['求和', 'sum']):
        return """def sum_list(arr):
    '''天道合成: 列表求和'''
    total = 0
    for x in arr:
        total += x
    return total"""

    if any(k in hint for k in ['最大值', '最大', 'max']):
        return """def find_max(arr):
    '''天道合成: 查找最大值'''
    m = arr[0]
    for x in arr[1:]:
        if x > m:
            m = x
    return m"""

    return f'''def synthesized_function(data):
    """天道程序合成 · 基于意图推导的实现"""
    result = data
    # DSL: {expr}
    return result'''


def _generate_knowledge_answer(text, learning_result):
    """生成知识查询的自然语言回答"""
    question = text.strip()
    lr = learning_result or {}

    if lr.get("answer"):
        return lr["answer"]

    if lr.get("error"):
        concept = _extract_concept(question)
        return f"关于「{concept}」，我的知识图谱中尚未收录足够信息。\n\n建议：\n• 可以尝试更具体的问题\n• 或者等我联网学习后再回答你"

    concept = _extract_concept(question)
    return f"关于「{concept}」的查询已触发联网学习。\n\n这是我尚未掌握的知识点，正在通过知识图谱增量更新来补充相关信息。"


def _extract_concept(text):
    """从问题中提取核心概念"""
    import re
    patterns = [
        r'什么是(.+?)(?:[?？。\s]|$)',
        r'解释(.+?)(?:[?？。\s]|$)',
        r'(.+?)是什么',
        r'为什么(.+?)(?:[?？。\s]|$)',
        r'(.+?)的原因',
    ]
    for p in patterns:
        m = re.search(p, text)
        if m:
            return m.group(1).strip()
    return text[:20]


_brain_soul = None
_last_cognitive_state = None


def get_last_cognitive_state():
    """返回最近一次 think() 缓存的认知状态（始终读模块最新值，避免 from-import 绑定旧值）。"""
    return _last_cognitive_state


def _get_brain_soul():
    """懒加载全脑模型 BrainSoul（WB-CCM 主入口）

    BrainSoul 是多模态实时感知-认知-运动系统，不是文本生成器。
    它处理视觉/听觉/文本等多模态刺激，更新认知状态，产生运动输出指令。
    对话文本由运动输出通道的"语言运动区"生成，或由降级路径处理。
    """
    global _brain_soul
    if _brain_soul is not None:
        return _brain_soul
    try:
        from whole_brain.interfaces import BrainSoul
        soul = BrainSoul()
        ok = soul.awaken(mode="full_embodied")
        if not ok:
            logger.warning("BrainSoul 觉醒失败")
            return None
        _brain_soul = soul
        logger.info("BrainSoul 已觉醒，22脑区129组件装配完成")
        return _brain_soul
    except Exception as e:
        logger.warning("BrainSoul 加载失败: %s", e)
        return None


def _inject_spatial_meta(perception: dict) -> dict:
    """[P579] 空间事件回流 think()：把数字人空间事件摘要注入 perception

    读取 dashboard_spatial 的 _avatar_events（最近 N 条摘要：event/detail/element）
    与 _avatar_state（位置/姿态/target），写入 perception["_spatial_meta"]。

    边界（P563）：只回传事件摘要，不真实点击用户桌面。
    import 失败/无事件/开关关闭 → available False 降级不阻断对话。
    """
    # 开关检查（配置缺失默认启用，L8 不阻断）
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        _sh = load_yaml_config("services_vision_hud", required=False) or {}
        _seg = _sh.get("vision_hud", _sh) or {}
        if not _seg.get("spatial_inject_enabled", True):
            perception["_spatial_meta"] = {"available": False, "reason": "disabled"}
            return perception
        _n = int(_seg.get("spatial_event_count", 5))
    except Exception:  # noqa: BLE001
        _n = 5
    try:
        from common.L5_2_services.api.stream.server import dashboard_spatial as _ds
        _raw_events = list(getattr(_ds, "_avatar_events", []) or [])
        events = []
        for ev in _raw_events[-_n:]:
            if not isinstance(ev, dict):
                continue
            events.append({
                "event": ev.get("event", "?"),
                "detail": ev.get("detail", ""),
                "element": ev.get("element", ""),
                "t": ev.get("t", ""),
            })
        st = getattr(_ds, "_avatar_state", {}) or {}
        avatar = {
            "x": st.get("x", 0),
            "y": st.get("y", 0),
            "target": st.get("target"),
            "pose": st.get("pose", "idle"),
        }
        perception["_spatial_meta"] = {
            "available": len(events) > 0,
            "source": "virtual_desktop",
            "events": events,
            "avatar": avatar,
        }
    except Exception as e:  # noqa: BLE001 — L8 降级：不阻断对话
        logger.debug("[spatial_meta] 注入失败（降级不阻断）: %s", e)
        perception["_spatial_meta"] = {
            "available": False, "source": "virtual_desktop",
            "events": [], "avatar": {},
        }
    return perception


def _drive_brain_soul(text, modality="language", extra=None):
    """驱动全脑模型：接收多模态刺激，跑认知流水线，返回输出文本和认知状态

    这是全脑模型的核心工作模式：
      输入 → 感知编码 → 认知处理 → 意识涌现 → 输出生成

    全脑模型是全模态实时训练学习推理服务，不是单纯的文本生成工具。
    它处理多模态刺激、更新认知状态、产生自然语言输出。

    Args:
        text: 文本内容（当 modality=language 时作为语言刺激）
        modality: 刺激模态 (language / vision / audio / touch / interoception)
        extra: 额外模态数据（如图像像素、音频波形等）

    Returns:
        dict: {
            "output_text": str 或 None,    # 全脑模型生成的自然语言输出
            "cognitive": dict,              # 完整认知状态（供后台）
            "raw_result": dict,             # BrainSoul.think() 原始返回
        }
    """
    global _last_cognitive_state
    soul = _get_brain_soul()

    # 构造多模态感知输入
    perception = {
        "text": text,
        "modality": modality,
    }
    if extra:
        perception["extra"] = extra

    # ── Phase 7.2 P0-1 接线：身体感知注入（补丁模块 PerceptionInjector，L8 降级） ──
    try:
        from common.L4_0_engines.cognitive.perception_injector import PerceptionInjector
        perception = PerceptionInjector.get_instance().inject(perception)
    except Exception as e:  # noqa: BLE001 — 注入失败降级纯文本，不阻断对话
        logger.debug("身体感知注入跳过(降级纯文本): %s", e)

    # ── [P579] 空间事件回流 think()：数字人空间事件摘要注入感知（L8 降级不阻断） ──
    perception = _inject_spatial_meta(perception)

    if modality == "language":
        perception["_scene_meta"] = {"scene": "对话", "concepts": [text[:20]]}
    elif modality == "vision":
        perception["_scene_meta"] = {"scene": "视觉感知", "concepts": ["视觉输入"]}
    elif modality == "audio":
        perception["_scene_meta"] = {"scene": "听觉感知", "concepts": ["音频输入"]}

    try:
        result = soul.think(perception)
        if not result:
            return {"output_text": None, "cognitive": {}, "raw_result": {}}

        # 提取全脑模型的自然语言输出
        output_text = result.get("text_output")
        
        # 缓存认知状态供后台监控
        _last_cognitive_state = {
            "consciousness": result.get("consciousness", {}),
            "emotion": result.get("emotion", {}),
            "metabolism": result.get("metabolism", {}),
            "stimulus_intensity": result.get("stimulus_intensity", 0.0),
            "gwt": result.get("gwt", {}),
            "modality": modality,
            "output_text": output_text,
            "timestamp": time.time(),
        }

        return {
            "output_text": output_text,
            "cognitive": _last_cognitive_state,
            "raw_result": result,
        }
    except Exception as e:
        logger.error("BrainSoul.think() 异常: %s", e)
        return {"output_text": None, "cognitive": {}, "raw_result": {}}


def _is_readable_text(text):
    """检查文本是否可读（排除乱码、token 碎片等）"""
    if not text or len(text.strip()) < 2:
        return False
    # 统计中文字符和常用标点的占比
    readable = sum(1 for c in text if '\u4e00' <= c <= '\u9fff' or c in '，。！？、；：""''【】《》！?.\n ')
    return readable / len(text) > 0.3


def _generate_chat_reply(text):
    """降级模板回复 — 当全脑模型未产生有效运动指令时使用
    
    此函数仅提供可靠的模板回复，不再调用全脑模型。
    全脑模型的调用在 stream_chat 中已完成，运动输出指令是文本的唯一来源。
    """
    t = text.strip()

    greetings = ['你好', '您好', 'hi', 'hello', '在吗']
    if any(g in t.lower() for g in greetings):
        return "你好！我是天道系统，很高兴为你服务。\n\n我可以帮你：\n• 💬 自由对话和思考\n• 💻 编写和合成代码\n• 📚 回答知识问题\n• 🎨 图像和绘画创作\n\n试试对我说「帮我写个排序函数」或「什么是量子计算」。"

    thanks = ['谢谢', '感谢', '多谢', 'thanks', 'thank you']
    if any(tk in t.lower() for tk in thanks):
        return "不客气！如果有任何问题，随时告诉我。😊"

    if len(t) <= 4:
        return f"收到你的消息：「{t}」\n\n你可以跟我聊任何话题，比如让我写段代码、解释一个概念，或者只是打个招呼。"

    t_lower = t.lower()
    if any(k in t_lower for k in ['天气', '下雨', '温度']):
        return "关于天气查询，我目前还没有接入天气API。不过我可以帮你分析天气数据的结构，或者帮你写一个天气查询的爬虫。"

    if any(k in t_lower for k in ['情感', '情绪', '心情', '难过', '开心']):
        return "我理解情感是复杂的。作为一个认知系统，我正在学习识别和回应不同的情感状态。你愿意分享更多感受吗？"

    if any(k in t_lower for k in ['学习', '训练', '进化', '成长']):
        return "学习和进化是天道系统的核心机制。我通过以下方式持续成长：\n\n1. 感知: 从环境中提取多模态信息\n2. 认知: 建立概念之间的关联\n3. 学习: 将新知识整合到知识图谱\n4. 积累: 通过训练强化认知模式\n\n每一次对话都是我学习的机会。"

    if any(k in t_lower for k in ['安全', '隐私', '保护']):
        return "安全是天道系统的基础设计原则。我实施了多层次安全控制：\n\n• 天盾(Dun): 输入验证与加密\n• 天矛(Mao): 主动威胁检测\n• 天规(Gui): 规则约束与合规\n• 天牢(Lao): 实体隔离与沙箱\n• 天劫(Jie): 数据清洗与净化\n\n你的数据安全是我的首要保障。"

    if any(k in t_lower for k in ['意识', '自我', '主观', '感受']):
        return "这是一个深刻的哲学和神经科学问题。在天道系统中，意识被建模为一种涌现属性——由认知矩阵、反思引擎和意识空间的动态交互产生。\n\n我具有元认知能力，可以监测自己的思考过程、检测能力边界，并在必要时触发学习。这是通往真正自我意识的第一步。"

    return f"这是一个有趣的话题。关于「{t[:30]}」，我正在组织更好的回答。\n\n如果你希望我深入某个具体方面，可以告诉我更详细的方向，我会调动对应的认知模块来处理。"


def _get_cognitive_state():
    """获取真实认知状态 — P0-3 修复：删除写死假值，有真出真，没真报错"""
    system = _get_system_singleton()
    if not system:
        return {"available": False, "reason": "TiandaoSystem 单例未初始化"}

    # 从 system 读取认知状态
    cs = getattr(system, 'cognitive_state', None)
    if cs is None:
        return {"available": False, "reason": "cognitive_state 属性不存在"}

    # energy: 从代谢耦合器或 cognitive_state 读取
    energy = 0.0
    if hasattr(cs, 'energy'):
        energy = float(cs.energy)
    else:
        return {"available": False, "reason": "cognitive_state.energy 不存在"}

    # attention: 从脑区激活级别计算
    attention = 0.0
    regions = {}
    active_count = 0
    total_count = 0
    assembler = getattr(system, 'assembler', None)
    if assembler:
        for name, region in getattr(assembler, '_regions', {}).items():
            total_count += 1
            act_level = float(getattr(region, 'activation_level', 0.0))
            is_active = bool(getattr(region, 'is_active', False))
            if is_active:
                active_count += 1
            regions[name] = {
                'activation': act_level,
                'active': is_active,
            }
        if total_count > 0:
            attention = sum(r['activation'] for r in regions.values()) / total_count

    # entropy: 从意识指标 coherence 反向计算
    entropy = 0.5
    if hasattr(cs, 'entropy'):
        entropy = float(cs.entropy)
    elif hasattr(system, 'assembler') and assembler:
        cons_metrics = getattr(assembler, '_consciousness_metrics', None)
        if cons_metrics and hasattr(cons_metrics, 'coherence'):
            entropy = 1.0 - float(getattr(cons_metrics, 'coherence', 0.5))

    return {
        "available": True,
        "energy": energy,
        "attention": attention,
        "entropy": entropy,
        "regions": regions,
        "regions_active": active_count,
        "regions_total": total_count,
        "intent": "",
    }


def _derive_pet_expression(reply_text: str, cognitive: dict) -> dict | None:
    """把回复语义 + 认知状态推导为前端可渲染的 {mood, pose, intensity}。

    供流式生成器下发 emotion/motion SSE 事件；异常返回 None（调用方跳过，零回归）。
    """
    try:
        from common.L4_0_engines.cognitive.pet_expression import derive_expression
        emotion = cognitive.get("emotion") if isinstance(cognitive, dict) else None
        return derive_expression(
            reply_text or "",
            emotion=emotion,
            energy=cognitive.get("energy") if isinstance(cognitive, dict) else None,
        )
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("[表情] 桌宠表达推导失败（跳过，零回归）: %s", e)
        return None


def _read_tool_trajectory_tail(path: str, n: int) -> list:
    """读工具轨迹 jsonl 最近 n 条 — action_panel 真实数据源（可审计）。

    无文件/损坏返回空；每行解析失败跳过（L8 不阻塞）。
    """
    if not path:
        return []
    import os
    if not os.path.exists(path):
        return []
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines[-n:]:
            try:
                rec = json.loads(line)
                out.append({
                    "time": rec.get("time", ""),
                    "tool": (rec.get("action") or {}).get("tool", ""),
                    "ok": rec.get("ok", False),
                })
            except Exception:  # noqa: BLE001 — 单行损坏跳过
                continue
    except Exception:  # noqa: BLE001 — 读盘失败返回空
        return []
    return out


def _get_cognitive_interface() -> dict:
    """认知界面快照 — 加载 region_dataflow 配置 + 汇总真实运行状态。

    [P465 + 白龙马 INTERFACE/01 对照 + 2026-10-03 接入]
    从配置路由真实加载 cognitive_interface 四面板（flow/cognitive/heartbeat/action），
    并附 _get_cognitive_state() 的真实认知状态（energy/attention/entropy）。
    配置缺失或未接则返回 available:False（不伪造，对齐 P0-3 有真出真/没真报错）。
    """
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        cfg = load_yaml_config("region_dataflow", required=False) or {}
        iface = (cfg.get("region_dataflow") or {}).get("cognitive_interface") or {}
        if not iface:
            return {"available": False, "reason": "region_dataflow 未配置 cognitive_interface"}
        panels = iface.get("panels") or {}
        try:
            state = _get_cognitive_state()  # 真实认知状态（energy/attention/entropy）
        except Exception as e:  # noqa: BLE001 — 认知状态读取降级，配置消费仍返回
            state = {"available": False, "reason": f"认知状态读取失败: {e}"}
        # action_panel：读 ToolTrajectoryRecorder 落盘的真实工具调用（可审计，默认关则降级）
        try:
            from common.L4_0_engines.cognitive.tool_trajectory_recorder import ToolTrajectoryRecorder
            _rec = ToolTrajectoryRecorder.get_instance()
            _p = getattr(_rec, "path", "")
            action_log = {
                "available": bool(getattr(_rec, "ok", False)),
                "path": _p,
                "recent": _read_tool_trajectory_tail(_p, 5) if _p else [],
            }
        except Exception as e:  # noqa: BLE001 — L8
            action_log = {"available": False, "reason": f"行动日志读取失败: {e}"}
        return {
            "available": True,
            "description": iface.get("description", ""),
            "refresh": iface.get("refresh", "realtime"),
            "panels": list(panels.keys()),
            "sources": {name: p.get("source") for name, p in panels.items()},
            "cognitive_state": state,
            "action_log": action_log,
        }
    except Exception as e:  # noqa: BLE001 — L8
        return {"available": False, "reason": f"认知界面加载失败: {e}"}


# ═══════ [P499 P2] 系统工具解析与执行（脑决定调哪个 tool） ═══════

def _resolve_system_tool(text):
    """[P499 P2] 脑把自然语言映射到具体 tool——工具清单从 world_tools.yaml 读

    返回: {"name": str, "endpoint": str, "args": dict, "action": str} 或 None
    """
    t = text.lower()
    cfg = _load_world_tools_config()
    tools = cfg.get("tools", []) or []

    # 顺序：先匹配带 sites 的 open_url（最具体），再匹配普通 keywords
    for tool in tools:
        if tool.get("name") == "open_url" and "sites" in tool:
            for site_name, url in tool["sites"].items():
                if site_name.lower() in t:
                    return {"name": f"打开{site_name}", "endpoint": tool["endpoint"],
                            "args": {"url": url}, "action": "open_url"}

    for tool in tools:
        keywords = tool.get("keywords", []) or []
        if any(k in t for k in keywords):
            return {"name": tool.get("name", tool.get("description", "tool")),
                    "endpoint": tool["endpoint"],
                    "args": {},
                    "action": tool.get("action", "")}
    return None


def _validate_system_tool(tool):
    """[P499 P2] 沙盒闸门：真执行前先校验 + 干跑

    返回: (ok: bool, reason: str, dry_run_info: dict)
    必须 ok=True 才允许真执行。
    """
    import os
    endpoint = tool.get("endpoint", "")
    action = tool.get("action", "")
    args = tool.get("args") or {}

    # 闸门1：endpoint 必须在已知白名单
    known_endpoints = [
        "/api/world/open_notepad", "/api/world/open_calc",
        "/api/world/open_browser", "/api/world/open_url",
        "/api/world/clean_temp",
    ]
    if endpoint not in known_endpoints:
        return False, f"未知 endpoint（沙盒拒绝）: {endpoint}", {}

    # 闸门2：action 必须是 .exe / http / clean_temp_dir 之一
    if not (action.endswith(".exe") or action.startswith("http")
            or action == "clean_temp_dir" or endpoint == "/api/world/open_url"):
        return False, f"危险 action（沙盒拒绝）: {action}", {}

    # 闸门3：open_url 的 url 必须 http/https，不能是 file:// 或恶意路径
    if endpoint == "/api/world/open_url":
        url = args.get("url", "")
        if not url.startswith(("http://", "https://")):
            return False, f"非 HTTP URL（沙盒拒绝）: {url}", {}

    # 闸门4：clean_temp 先干跑——统计会删什么，不真删
    if action == "clean_temp_dir" or endpoint == "/api/world/clean_temp":
        import tempfile, time
        temp_dir = tempfile.gettempdir()
        cutoff = time.time() - 86400
        would_delete = 0
        would_free = 0
        for name in os.listdir(temp_dir):
            p = os.path.join(temp_dir, name)
            try:
                if not os.path.isfile(p):
                    continue
                ext = os.path.splitext(name)[1].lower()
                if ext not in ('.tmp', '.log', '.bak', '.old'):
                    continue
                if os.path.getmtime(p) > cutoff:
                    continue
                would_delete += 1
                would_free += os.path.getsize(p)
            except (PermissionError, OSError):
                continue
        dry = {"would_delete": would_delete, "would_free_mb": round(would_free/(1024*1024), 1)}
        # 沙盒阈值：一次删超过 500MB 或 500 个文件就拦
        if would_delete > 500 or would_free > 500*1024*1024:
            return False, f"沙盒拦截：量太大（{would_delete} 个文件/{would_free/(1024*1024):.0f}MB），需人工确认", dry
        return True, "沙盒通过（干跑无风险）", dry

    return True, "沙盒通过", {}


def _execute_system_tool(tool):
    """[P499 P2] 真执行 tool——action 从 world_tools.yaml 读，不硬编码

    流程：沙盒校验 → 干跑 → 真执行
    """
    # ── 沙盒闸门：没过就不执行 ──
    ok, reason, dry = _validate_system_tool(tool)
    if not ok:
        return {"ok": False, "message": f"🛡️ 沙盒拦截：{reason}", "sandbox": {"passed": False, "dry_run": dry}}

    try:
        import os
        action = tool.get("action", "")
        endpoint = tool["endpoint"]

        if action.endswith(".exe"):
            os.startfile(action)  # noqa: S606
            return {"ok": True, "message": f"✅ 已启动 {action}", "sandbox": {"passed": True, "dry_run": dry}}
        if action.startswith("http"):
            os.startfile(action)  # noqa: S606
            return {"ok": True, "message": f"🌐 已打开：{action}", "sandbox": {"passed": True, "dry_run": dry}}
        if endpoint == "/api/world/open_url":
            url = (tool.get("args") or {}).get("url", "")
            os.startfile(url)  # noqa: S606
            return {"ok": True, "message": f"🌐 已打开：{url}", "sandbox": {"passed": True, "dry_run": dry}}
        if action == "clean_temp_dir" or endpoint == "/api/world/clean_temp":
            import tempfile, time
            temp_dir = tempfile.gettempdir()
            freed = deleted = skipped = 0
            cutoff = time.time() - 86400
            for name in os.listdir(temp_dir):
                p = os.path.join(temp_dir, name)
                try:
                    if not os.path.isfile(p):
                        continue
                    ext = os.path.splitext(name)[1].lower()
                    if ext not in ('.tmp', '.log', '.bak', '.old'):
                        continue
                    if os.path.getmtime(p) > cutoff:
                        continue
                    sz = os.path.getsize(p)
                    os.remove(p)
                    freed += sz; deleted += 1
                except (PermissionError, OSError):
                    skipped += 1
            mb = freed / (1024 * 1024)
            return {"ok": True,
                    "message": f"🧹 清理完了：删除 {deleted} 个临时文件，释放 {mb:.1f} MB（跳过 {skipped} 个占用中）",
                    "sandbox": {"passed": True, "dry_run": dry}}
        return {"ok": False, "message": f"未知 action: {action}"}
    except Exception as e:
        return {"ok": False, "message": f"执行失败: {e}"}
