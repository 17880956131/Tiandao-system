# -*- coding: utf-8 -*-
from __future__ import annotations
r"""stream_server_handlers — NLG推理、虚拟屏、认知辅助、模型推理函数

从 stream_server.py 拆分（源 3053 行 → 本文件 ~500 行）
"""
import os
import time
import io
import base64
import json
import threading
import logging
import numpy as np
import urllib.request as _ur
import re

from common.L4_0_engines.cognitive.streaming.stream.server.core import (
    _server_logger, STATE, _get_system_singleton, _get_orchestrator,
    _get_language_encoder, _get_intent_parser, sse, _chunk_text,
    _start_time,
)
_logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════
# 虚拟屏 + 认知闭环 懒加载 & 画布工具
# ═══════════════════════════════════════════════════════
def _ensure_virtual_screen():
    if STATE["virtual_screen"] is None:
        try:
            # [P557 认知闭环装配修复] 原 import 目标 L4_1_models...closed.loop
            # 不存在 VirtualScreen/UnifiedCognitiveLoop → ImportError → 恒走降级分支，
            # STATE["cognitive_loop"] 永不设置 → loop_ready 恒 False。
            # 真实可实例化类：L5_0_core 的 UnifiedCognitiveLoopCognitiveL5（含
            # CognitiveLoopBackend 真实后端 + VirtualScreen）；类型定义在 loop/types。
            from common.L5_0_core.cognitive.loop.processor import (
                UnifiedCognitiveLoopCognitiveL5 as UnifiedCognitiveLoop,
            )
            from common.L4_0_engines.cognitive.loop.types import VirtualScreen
            STATE["cognitive_loop"] = UnifiedCognitiveLoop()
            STATE["virtual_screen"] = STATE["cognitive_loop"].screen
        except ImportError as e:
            _logger.debug("_ensure_virtual_screen 执行失败: %s", e)
            from types import SimpleNamespace
            STATE["virtual_screen"] = SimpleNamespace()
            STATE["virtual_screen"].WIDTH = 1024
            STATE["virtual_screen"].HEIGHT = 1024
            STATE["virtual_screen"].snapshot = lambda: np.zeros(
                (1024, 1024, 3), dtype=np.uint8
            )
            STATE["virtual_screen"]._canvas_summary = lambda: {"fill_ratio": 0}


def _canvas_to_base64_png(canvas: np.ndarray, scale: int = 1) -> str:
    try:
        from PIL import Image
        h, w = canvas.shape[:2]
        if scale != 1:
            canvas = canvas[::scale, ::scale]
        img = Image.fromarray(canvas.astype(np.uint8))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode()
    except ImportError as e:
        _logger.debug("_canvas_to_base64_png 执行失败: %s", e)
        return ""


def _push_screen_update(prediction_canvas=None, verdict=None):
    vs = STATE["virtual_screen"]
    if vs is None:
        return
    actual = vs.snapshot()
    actual_b64 = _canvas_to_base64_png(actual, scale=2)
    pred_b64 = _canvas_to_base64_png(prediction_canvas, scale=2) if prediction_canvas is not None else ""

    msg = json.dumps({
        "type": "screen",
        "actual_base64": actual_b64,
        "prediction_base64": pred_b64,
        "verdict": {"level": verdict.level.value, "recommended": verdict.recommended_action,
                     "drift": verdict.drift_score, "reason": verdict.reason}
            if verdict else None,
        "canvas_stats": vs._canvas_summary() if hasattr(vs, '_canvas_summary') else {},
    })

    with STATE["screen_lock"]:
        for ws in STATE["screen_subscribers"][:]:
            try:
                ws.send(msg)
            except Exception as e:
                _server_logger.debug("[screen-sub] %s", e)
                STATE["screen_subscribers"].remove(ws)


# ═══════════════════════════════════════════════════════
# 认知闭环执行 + NLG 回复生成
# ═══════════════════════════════════════════════════════
def _execute_cognitive_and_get_canvas(user_text, nlg_response, intent, instruction):
    try:
        _ensure_virtual_screen()
        vs = STATE.get("virtual_screen")
        loop = STATE.get("cognitive_loop")
        if not vs or not loop:
            return ""
        action = _parse_command_to_action(user_text)
        result = loop.execute_cycle(action, goal=user_text[:80])
        canvas = vs.snapshot()
        if canvas is None or canvas.size == 0:
            return ""
        try:
            from PIL import Image
            h, w = canvas.shape[:2]
            small = canvas[::max(1, h // 512), ::max(1, w // 512), :][:512, :512, :]
            img = Image.fromarray(small.astype('uint8'))
            buf = io.BytesIO()
            img.save(buf, format='PNG')
            b64 = base64.b64encode(buf.getvalue()).decode()
            _server_logger.debug("[screen] cognitive canvas rendered: %d bytes", len(b64))
            _feed_cognitive_result_to_learning(result, vs)
            return b64
        except ImportError as e:
            _logger.debug("_execute_cognitive_and_get_canvas 执行失败: %s", e)
    except Exception as e:
        _server_logger.debug("[screen] cognitive execute failed: %s", e)
    return ""


def _generate_nlg_response(text, intent, sentiment, confidence, model_info, instruction):
    sent = '积极' if sentiment > 0.3 else '消极' if sentiment < -0.3 else '中性'

    context_info = []
    if model_info:
        if model_info.get('class') is not None:
            src = model_info.get('source', '')
            label = '主干推理' if src == 'trunk_model' else '向量模拟'
            context_info.append(f"模型判断:{label}")
            context_info.append(f"一致性:{model_info['class']}")
        if model_info.get('logit') is not None:
            context_info.append(f"logit:{model_info['logit']:.3f}")

    trunk_response = _call_trunk_model_response(text, intent, model_info)
    if not trunk_response:
        return _generate_template_response(text, intent, sent, model_info)

    correction = _call_teacher_correction(text, trunk_response, intent, context_info)

    if correction and correction.get('improved'):
        improved_text = correction.get('corrected', trunk_response)
        _server_logger.debug("[nlg] 教师纠正: %.30s → %.30s",
                           trunk_response[:30], improved_text[:30])
        return ('<div style="display:flex;align-items:center;gap:6px;margin-bottom:6px">'
                '<span style="background:#22c55e;color:#fff;font-size:9px;padding:1px 6px;border-radius:3px">主模型+教师纠正</span>'
                '<span style="font-size:10px;color:var(--muted)">TiandaoCore</span></div>'
                + improved_text)
    else:
        return ('<div style="display:flex;align-items:center;gap:6px;margin-bottom:6px">'
                '<span style="background:#3b82f6;color:#fff;font-size:9px;padding:1px 6px;border-radius:3px">主模型</span>'
                '<span style="font-size:10px;color:var(--muted)">TiandaoCore</span></div>'
                + trunk_response)


def _call_trunk_model_response(text, intent, model_info):
    try:
        system = _get_system_singleton()
        if not system:
            return None

        generator = getattr(system, 'text_generator', None)
        if generator and hasattr(generator, 'generate'):
            try:
                response = generator.generate(text, intent=intent)
                if response and len(response) > 5:
                    _server_logger.debug("[nlg] text_generator 生成回复成功")
                    return response
            except Exception as e:
                _server_logger.debug("[nlg] text_generator 失败: %s", str(e)[:60])

        pipe = getattr(system, 'trunk_pipeline', None)
        if pipe and hasattr(pipe, 'generate_response'):
            try:
                response = pipe.generate_response(text)
                if response and len(response) > 5:
                    _server_logger.debug("[nlg] trunk_pipeline 生成回复成功")
                    return response
            except Exception as e:
                _server_logger.debug("[nlg] trunk_pipeline 失败: %s", str(e)[:60])

        trunk = None
        for attr in ('inference_engine', '_trunk'):
            trunk = getattr(system, attr, None)
            if trunk is not None:
                break
        if trunk is None:
            orch = _get_orchestrator()
            if orch:
                pipe = getattr(orch, 'trunk', None)
                trunk = getattr(pipe, '_trunk', None) if pipe else None

        if trunk is not None:
            try:
                import torch
                with torch.no_grad():
                    feat_vec = _text_to_semantic_vector(text, 256)
                    tensor = torch.tensor(feat_vec, dtype=torch.float32).unsqueeze(0)
                    if hasattr(trunk, 'encode_sensory'):
                        latent = trunk.encode_sensory(tensor)
                    elif hasattr(trunk, 'sensory_encoder'):
                        latent = trunk.sensory_encoder(tensor)
                    elif hasattr(trunk, 'forward'):
                        latent = trunk.forward(tensor)
                    else:
                        latent = trunk(tensor)

                    if isinstance(latent, torch.Tensor):
                        arr = latent.detach().cpu().numpy().flatten()
                        response = _latent_to_response(arr, text, intent)
                        if response and len(response) > 5:
                            _server_logger.debug("[nlg] trunk 直接生成回复成功")
                            return response
            except Exception as e:
                _server_logger.debug("[nlg] trunk 生成失败: %s", str(e)[:80])
    except Exception as e:
        _server_logger.debug("[nlg] 获取主模型失败: %s", str(e)[:80])
    return None


def _text_to_semantic_vector(text: str, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for i, ch in enumerate(text[:min(len(text), dim)]):
        vec[i] = (ord(ch) % 256) / 256.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def _latent_to_response(latent_arr, original_text: str, intent: str) -> str:
    mean_val = float(np.mean(latent_arr))
    intent_responses = {
        'greeting': ['你好！有什么可以帮你的？', '欢迎！今天想聊些什么？', '你好，很高兴见到你。'],
        'question': ['这是个有趣的问题，让我想想...', '关于这个，我有一些想法...', '让我来分析一下这个问题。'],
        'query': ['我正在分析你的需求...', '正在检索相关信息...', '根据我的分析...'],
        'statement': ['我理解你的意思了。', '收到，记录下来。', '好的，我记住了。'],
        'command': ['指令已接收，正在执行...', '好的，马上处理。', '开始执行命令...'],
    }
    responses = intent_responses.get(intent, [
        '我理解你的输入了。', '正在处理中...', '收到你的消息。'
    ])
    idx = int(abs(mean_val * 100)) % len(responses)
    return responses[idx]


def _call_teacher_correction(user_input: str, student_response: str,
                              intent: str, context_info: list) -> dict:
    try:
        context_str = ", ".join(context_info) if context_info else ""
        system_prompt = (
            "你是天道系统的教师模型，负责评估和纠正学生模型（主模型）的回复。\n"
            "你的任务是：\n"
            "1. 评估学生回复是否正确、流畅、合理\n"
            "2. 如果需要改进，提供纠正后的版本\n"
            "3. 保持回复简洁（不超过150字）\n\n"
            f"学生回复: {student_response}\n"
            f"原始问题: {user_input}\n"
            "请用JSON格式回复：\n"
            '{"correct": true/false, "corrected": "改进后的回复（如果不改进则为空）", "reason": "简要原因"}'
        )

        req_data = json.dumps({
            "model": "granite4.1:8b",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"评估并纠正这个回复：{student_response}"},
            ],
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 256},
        }).encode()

        req = _ur.Request("http://127.0.0.1:11434/api/chat", data=req_data,
                         headers={"Content-Type": "application/json"})

        with _ur.urlopen(req, timeout=15) as resp:
            resp_data = json.loads(resp.read().decode())
            feedback = resp_data.get("message", {}).get("content", "").strip()

            if feedback:
                _server_logger.debug("[nlg] 教师评估: %s", feedback[:100])
                try:
                    json_match = re.search(r'\{[^}]+\}', feedback)
                    if json_match:
                        eval_data = json.loads(json_match.group())
                        return {
                            'improved': eval_data.get('correct', True) == False and bool(eval_data.get('corrected')),
                            'corrected': eval_data.get('corrected', ''),
                            'feedback': eval_data.get('reason', ''),
                            'raw': feedback
                        }
                except (json.JSONDecodeError, ValueError, KeyError) as e:
                    _logger.warning("_call_teacher_correction 执行失败: %s", e)
                if '改进' in feedback or '纠正' in feedback or '应该是' in feedback:
                    return {'improved': True, 'corrected': feedback, 'feedback': '教师建议改进', 'raw': feedback}
                return {'improved': False, 'corrected': '', 'feedback': feedback, 'raw': feedback}
    except Exception as e:
        _server_logger.debug("[nlg] 教师评估失败: %s", str(e)[:80])
    return {'improved': False, 'corrected': '', 'feedback': '教师不可用'}


def _generate_template_response(text, intent, sentiment, model_info):
    model_src_label = ''
    if model_info and model_info.get('class') is not None:
        src = model_info.get('source', '')
        label = '模型推理' if src == 'trunk_model' else '向量模拟'
        model_src_label = f'（{label}: {"一致" if model_info["class"]==1 else "不一致"}, logit={model_info.get("logit",0):.3f}）'

    intent_responses = {
        'greeting': [
            f'你好！我是天道系统，一个多模态认知AI {model_src_label}',
            f'欢迎回来！天道认知系统已就绪，今天有什么可以帮你的？{model_src_label}',
            f'你好啊！检测到你情绪{sentiment}，有什么想聊的吗？',
        ],
        'question': [
            f'这是个好问题。天道正在通过知识图谱和模型分析：「{text[:30]}」{model_src_label}',
            f'关于这个问题，天道认知引擎正在进行语义检索和常识推理…{model_src_label}',
            f'让我想想… 从多模态认知的角度来看，{text[:20]} 涉及多个认知层级的协作。',
        ],
        'query': [
            f'收到查询请求。「{text[:30]}」正在通过意图分析管道处理…{model_src_label}',
            f'天道查询引擎正在分析你的需求，当前语义强度为{model_info.get("embedding_norm",0):.2f}，正在查找相关领域知识。' if model_info else f'正在分析：「{text[:30]}」',
            f'查询已提交。天道系统将在8层认知管线中处理此请求。',
        ],
        'statement': [
            f'收到你的陈述。情感倾向为{sentiment}，天道正在整合到认知上下文中 {model_src_label}',
            f'理解了。你的输入已被编码为目标向量，将通过多层注意力机制处理。',
            f'已记录。天道将持续从你的对话中学习语义模式。',
        ],
        'command': [
            f'指令已接收：{text[:40]}。执行中…',
            f'收到命令，正在调用系统路由进行分发。',
            f'命令确认。天道执行层正在处理…',
        ],
    }
    default = [
        f'天道已收到你的消息。意图识别为「{intent}」，情感倾向{sentiment}。{model_src_label}',
        f'处理中… 天道多模态认知系统正在分析你的输入。',
        f'输入已进入感知层 → 注意门控 → 验证层处理流程。',
    ]
    phrases = intent_responses.get(intent, default)
    idx = abs(hash(text)) % len(phrases)
    return phrases[idx]


def _inject_chat_to_training(user_text, nlg_response, encoding,
                              model_info, intent, sentiment, confidence):
    if not user_text or not nlg_response:
        return
    try:
        feat_vec = np.zeros(256, dtype=np.float32)
        if encoding and encoding.embedding is not None:
            emb = np.asarray(encoding.embedding, dtype=np.float32).flatten()
            feat_vec[:min(emb.size, 256)] = emb[:256]
        else:
            chat_pair = user_text + "|" + nlg_response
            text_hash = abs(hash(chat_pair)) % (2**31)
            for i in range(min(len(chat_pair), 256)):
                feat_vec[i] = (text_hash * (i + 1) + ord(chat_pair[i % len(chat_pair)])) % 65536 / 65536.0
        norm = np.linalg.norm(feat_vec)
        if norm > 0:
            feat_vec = feat_vec / norm

        system = _get_system_singleton()
        orch = getattr(system, "learn_orchestrator", None)
        if orch and orch._consciousness:
            orch._consciousness.update(feat_vec, residual=False, residual_weight=0.3)
            _server_logger.debug("[chat-train] 对话注入意识矩阵: user=%s intent=%s",
                                 user_text[:20], intent)

        if orch and orch._trainer:
            result = orch._trainer.train_step(feat_vec)
            loss_val = result.get("loss", "?") if result else "?"
            _server_logger.debug("[chat-train] LearnTrainer loss=%s intent=%s", loss_val, intent)

        if orch and confidence > 0.3:
            def _async_learn():
                try:
                    source_label = "chat" if intent in ("question", "query") else "statement"
                    orch.run_learn_cycle(
                        goal=user_text[:80],
                        source_type=source_label,
                        sensory_input=feat_vec,
                        user_instruction=nlg_response[:100],
                    )
                except Exception as e:
                    _logger.warning("_async_learn 执行失败: %s", e)
            threading.Thread(target=_async_learn, daemon=True).start()
    except Exception as e:
        _logger.warning("_inject_chat_to_training 执行失败: %s", e)


def _run_model_inference(text: str, encoding=None) -> dict:
    result = {}
    try:
        feat_vec = np.zeros(256, dtype=np.float32)
        if encoding and encoding.embedding is not None:
            emb = np.asarray(encoding.embedding, dtype=np.float32).flatten()
            feat_vec[:min(emb.size, 256)] = emb[:256]
        elif encoding:
            feat_vec[:min(len(encoding.tokens), 256)] = np.array(
                [abs(hash(t) % 65536) / 65536.0 for t in encoding.tokens[:256]],
                dtype=np.float32)
        else:
            text_hash = abs(hash(text)) % 65536
            for i in range(min(len(text), 256)):
                feat_vec[i] = (text_hash * (i + 1)) % 65536 / 65536.0

        norm = np.linalg.norm(feat_vec)
        if norm > 0:
            feat_vec = feat_vec / norm

        trunk_model = None
        orch = _get_orchestrator()

        if orch is not None:
            pipe = getattr(orch, 'trunk', None)
            if pipe is not None and hasattr(pipe, '_trunk') and pipe._trunk is not None:
                trunk_model = pipe._trunk
                _server_logger.debug("[infer] 从 orchestrator.trunk 获取模型")

        if trunk_model is None:
            system = _get_system_singleton()
            if system:
                pipe = getattr(system, 'trunk_pipeline', None)
                if pipe is not None and hasattr(pipe, '_trunk') and pipe._trunk is not None:
                    trunk_model = pipe._trunk
                    _server_logger.debug("[infer] 从 system.trunk_pipeline 获取模型")

        if trunk_model is None:
            system = _get_system_singleton()
            if system:
                trunk_model = getattr(system, 'inference_engine', None)
                if trunk_model is not None:
                    _server_logger.debug("[infer] 从 system.inference_engine 获取模型")

        if trunk_model is None:
            system = _get_system_singleton()
            if system:
                learn_orch = getattr(system, 'learn_orchestrator', None)
                if learn_orch is not None:
                    trunk_model = getattr(learn_orch, '_trunk', None) or getattr(learn_orch, '_model', None)
                    if trunk_model is not None:
                        _server_logger.debug("[infer] 从 learn_orchestrator 获取模型")

        if trunk_model is not None:
            try:
                import torch
                with torch.no_grad():
                    tensor = torch.tensor(feat_vec, dtype=torch.float32).unsqueeze(0)
                    if hasattr(trunk_model, 'encode_sensory'):
                        latent = trunk_model.encode_sensory(tensor)
                        _server_logger.debug("[infer] 使用 encode_sensory 方法")
                    elif hasattr(trunk_model, 'sensory_encoder'):
                        latent = trunk_model.sensory_encoder(tensor)
                        _server_logger.debug("[infer] 使用 sensory_encoder 属性")
                    elif hasattr(trunk_model, 'forward'):
                        latent = trunk_model.forward(tensor)
                        _server_logger.debug("[infer] 使用 forward 方法")
                    else:
                        latent = trunk_model(tensor)
                        _server_logger.debug("[infer] 直接调用模型")

                    if isinstance(latent, tuple):
                        latent = latent[0]

                    if isinstance(latent, torch.Tensor):
                        arr = latent.detach().cpu().numpy().flatten()
                        result['logit'] = float(np.mean(arr))
                        result['embedding_norm'] = float(np.linalg.norm(arr))
                        result['class'] = 1 if result['logit'] > 0 else 0
                    elif isinstance(latent, dict):
                        logits = latent.get('logits', latent.get('output', latent.get('last_hidden_state')))
                        if logits is not None:
                            if isinstance(logits, torch.Tensor):
                                logits_arr = logits.detach().cpu().numpy().flatten()
                                if len(logits_arr) >= 2:
                                    result['class'] = int(logits_arr[1] > logits_arr[0])
                                    result['logit'] = float(max(logits_arr))
                                else:
                                    result['logit'] = float(logits_arr[0]) if len(logits_arr) > 0 else 0.0
                                    result['class'] = 1 if result['logit'] > 0 else 0
                        emb = latent.get('embedding', latent.get('hidden_states'))
                        if emb is not None:
                            if isinstance(emb, torch.Tensor):
                                result['embedding_norm'] = float(np.linalg.norm(emb.detach().cpu().numpy().flatten()))

                    result['source'] = 'trunk_model'
                    _server_logger.debug("[infer] 真实模型推理成功: class=%d logit=%.4f",
                                        result.get('class', -1), result.get('logit', 0))
            except Exception as e:
                _server_logger.warning("[infer] trunk forward failed: %s", str(e)[:120])
                result['fallback'] = True
        else:
            _server_logger.debug("[infer] 未找到 trunk 模型，回退到向量模拟")
            result['fallback'] = True

        if result.get('fallback'):
            _rng = np.random.RandomState(abs(hash(text)) % (2**31))
            w = _rng.randn(256, 2).astype(np.float32) * 0.01
            logits_arr = feat_vec @ w
            result['class'] = int(logits_arr[1] > logits_arr[0])
            result['logit'] = float(max(logits_arr[1], logits_arr[0]))
            result['embedding_norm'] = float(np.linalg.norm(feat_vec))
            result['source'] = 'vector_simulation'

    except Exception as e:
        _server_logger.debug("[infer] 整体异常: %s", str(e)[:120])
    return result


def _parse_command_to_action(text: str) -> dict:
    text_lower = text.lower()
    if any(w in text_lower for w in ['画圆', '画点', '点', '圆点', 'tap', 'circle']):
        return {"action_type": "tap", "params": {"x": 500, "y": 500, "color": [255, 0, 0], "radius": 30}}
    if any(w in text_lower for w in ['画线', '连线', '线条', '划', 'swipe', 'line']):
        return {"action_type": "swipe", "params": {"x1": 100, "y1": 500, "x2": 900, "y2": 500, "color": [200, 0, 0], "width": 3}}
    if any(w in text_lower for w in ['画', '绘画', '绘制', 'draw', 'paint', 'stroke']):
        color = [255, 0, 0]
        if any(c in text_lower for c in ['蓝', 'blue']): color = [0, 0, 255]
        elif any(c in text_lower for c in ['绿', 'green']): color = [0, 200, 0]
        elif any(c in text_lower for c in ['黄', 'yellow']): color = [255, 255, 0]
        elif any(c in text_lower for c in ['黑', 'black']): color = [0, 0, 0]
        elif any(c in text_lower for c in ['白', 'white']): color = [255, 255, 255]
        elif any(c in text_lower for c in ['橙', 'orange']): color = [255, 165, 0]
        points = [(400, 550), (450, 500), (500, 520), (550, 500), (600, 550)]
        return {"action_type": "draw", "params": {"points": points, "color": color, "width": 3}}
    if any(w in text_lower for w in ['擦', '删除', '清除', 'erase', 'delete', 'clear']):
        return {"action_type": "erase", "params": {"x": 500, "y": 500, "radius": 30}}
    if any(w in text_lower for w in ['移动', '光标', 'move']):
        return {"action_type": "move", "params": {"x": 500, "y": 500}}
    return {"action_type": "tap", "params": {"x": 500, "y": 500, "color": [255, 0, 0], "radius": 20}}


def _feed_cognitive_result_to_learning(result, vs):
    try:
        sys = _get_system_singleton()
        if sys is None or sys.learn_orchestrator is None:
            return
        orch = sys.learn_orchestrator
        canvas = vs.snapshot() if vs else None
        if canvas is not None:
            h, w = canvas.shape[:2]
            small = canvas[::max(1, h // 16), ::max(1, w // 16), :][:16, :16, :]
            flat = small.astype(float).reshape(-1)[:256] / 255.0
            if flat.shape[0] < 256:
                flat = np.pad(flat, (0, 256 - flat.shape[0]), mode='constant')
            if orch._consciousness is not None:
                orch._consciousness.update(flat.astype(np.float32), residual=True, residual_weight=0.2)
            verdict = result.get("verdict")
            drift = verdict.drift_score if hasattr(verdict, 'drift_score') else 0
            if drift > 0.15:
                orch.run_learn_cycle(
                    goal=f"认知闭环修正 drift={drift:.3f}",
                    source_type="verify",
                    sensory_input=flat.astype(np.float32),
                )
                _server_logger.info("[Learning] drift=%.3f → 触发学习修正", drift)
    except Exception as e:
        _logger.warning("_feed_cognitive_result_to_learning 执行失败: %s", e)

