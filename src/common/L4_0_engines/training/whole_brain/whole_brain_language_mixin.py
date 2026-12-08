# -*- coding: utf-8 -*-
"""
WholeBrainTrainingEngine 语言 Mixin — P168 代码长度治理提取

从 training_engine.py 提取：
  - _init_language_tokenizer / _tokenize_text / infer_and_collect
  - standard_language_generate / get_standard_language_status / collaborative_generate
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

_logger = logging.getLogger("WholeBrainTrainingEngine")


class WholeBrainLanguageMixin:
    """全脑训练引擎语言 Mixin：tokenizer 初始化 + 推理收集 + 语言生成"""

    def _init_language_tokenizer(self):
        """[P155] 初始化简单的字符级分词器"""
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'\"-()[]{}" 
        self._char_to_id = {c: i+10 for i, c in enumerate(chars)}
        self._id_to_char = {i+10: c for i, c in enumerate(chars)}
        # 特殊token
        self._char_to_id['<pad>'] = 0
        self._char_to_id['<unk>'] = 1
        self._char_to_id['<bos>'] = 2
        self._char_to_id['<eos>'] = 3
        self._char_to_id['<mask>'] = 4
        self._language_tokenizer = True

    def _tokenize_text(self, text, max_len=128):
        """[P155] 简单的字符级分词"""
        ids = [self._char_to_id.get(c, self._char_to_id['<unk>']) for c in text[:max_len-2]]
        ids = [self._char_to_id['<bos>']] + ids + [self._char_to_id['<eos>']]
        if len(ids) < max_len:
            ids = ids + [self._char_to_id['<pad>']] * (max_len - len(ids))
        return ids[:max_len]

    def infer_and_collect(self, visual_frame=None, audio_chunk=None, text=None, tactile_frame=None):
        """推理阶段：处理输入并采集数据到回放缓冲区"""
        result = {"collected": False, "visual_latent": None, "buffer_size": 0}
        if not hasattr(self, '_replay_buffer'):
            result["error"] = "训练推理循环未初始化"
            return result
        try:
            if visual_frame is not None:
                if visual_frame.ndim == 3 and visual_frame.shape[2] == 3:
                    try:
                        import cv2
                        frame = cv2.resize(visual_frame, (64, 64)).astype(np.float32) / 255.0
                    except ImportError as e:
                        _logger.debug("infer_and_collect 执行失败: %s", e)
                        h, w = visual_frame.shape[:2]
                        frame = visual_frame[:min(h,64), :min(w,64), :].astype(np.float32) / 255.0
                        if frame.shape[0] < 64 or frame.shape[1] < 64:
                            frame = np.pad(frame, ((0, 64-frame.shape[0]), (0, 64-frame.shape[1]), (0, 0)))
                else:
                    frame = visual_frame.astype(np.float32)
                frame_tensor = torch.from_numpy(frame.flatten()).unsqueeze(0).to(self._device)
                with torch.no_grad():
                    if self._use_whole_brain_vision and hasattr(self, '_visual_encoder'):
                        # 使用全脑模型视觉区域编码
                        visual_latent = self._visual_encoder.encode_flat(frame_tensor).cpu().numpy()
                    else:
                        # 使用独立Autoencoder编码（前4层）
                        x = frame_tensor
                        for layer in list(self._visual_autoencoder.children())[:4]:
                            x = layer(x)
                        visual_latent = x.cpu().numpy()
                    result["visual_latent"] = visual_latent
                self._replay_buffer.append({"type": "visual", "data": frame.flatten(), "timestamp": time.time()})
                self._replay_buffer_stats["visual_frames"] += 1
                self._replay_buffer_stats["total_added"] += 1
                result["collected"] = True
            if audio_chunk is not None:
                # [P155] 如果听觉区域已启用，对音频进行编码
                if self._use_whole_brain_audio and self._audio_encoder is not None:
                    try:
                        # 转换为mel频谱图
                        mel = self._audio_encoder._waveform_to_mel(audio_chunk)
                        target_len = 100
                        if mel.size(1) < target_len:
                            mel = torch.nn.functional.pad(mel, (0, target_len - mel.size(1)))
                        else:
                            mel = mel[:, :target_len]
                        mel = mel.unsqueeze(0)  # (1, 80, 100)
                        # 编码
                        with torch.no_grad():
                            audio_latent = self._audio_encoder(mel.to(self._device)).cpu().numpy()
                        result["audio_latent"] = audio_latent
                        # 存储展平的mel频谱图用于训练
                        self._replay_buffer.append({"type": "audio", "data": mel.flatten().numpy(), "timestamp": time.time()})
                    except Exception as e:
                        _logger.warning("音频编码失败: %s", e)
                        self._replay_buffer.append({"type": "audio", "data": audio_chunk.flatten(), "timestamp": time.time()})
                else:
                    self._replay_buffer.append({"type": "audio", "data": audio_chunk.flatten(), "timestamp": time.time()})
                self._replay_buffer_stats["audio_chunks"] += 1
                self._replay_buffer_stats["total_added"] += 1
                result["collected"] = True
            # [P225 2026-09-11] 触觉数据采集（触摸屏/触控板触摸向量）
            if tactile_frame is not None:
                if self._use_whole_brain_tactile and self._tactile_encoder is not None:
                    try:
                        tactile_np = np.asarray(tactile_frame, dtype=np.float32).flatten()
                        # 截断或填充到 input_dim
                        input_dim = self._tactile_encoder.input_dim
                        if len(tactile_np) > input_dim:
                            tactile_np = tactile_np[:input_dim]
                        elif len(tactile_np) < input_dim:
                            tactile_np = np.pad(tactile_np, (0, input_dim - len(tactile_np)))
                        tactile_tensor = torch.from_numpy(tactile_np).unsqueeze(0).to(self._device)
                        with torch.no_grad():
                            tactile_latent = self._tactile_encoder.encode(tactile_tensor).cpu().numpy()
                        result["tactile_latent"] = tactile_latent
                        self._replay_buffer.append({"type": "tactile", "data": tactile_np, "timestamp": time.time()})
                    except Exception as e:
                        _logger.warning("触觉编码失败: %s", e)
                        self._replay_buffer.append({"type": "tactile", "data": np.asarray(tactile_frame, dtype=np.float32).flatten(), "timestamp": time.time()})
                else:
                    self._replay_buffer.append({"type": "tactile", "data": np.asarray(tactile_frame, dtype=np.float32).flatten(), "timestamp": time.time()})
                self._replay_buffer_stats["tactile_frames"] = self._replay_buffer_stats.get("tactile_frames", 0) + 1
                self._replay_buffer_stats["total_added"] += 1
                result["collected"] = True
            if text is not None:
                # [P155] 如果语言区域已启用，对文本进行编码
                if self._use_whole_brain_language and self._language_model is not None and self._language_tokenizer is not None:
                    try:
                        input_ids = self._tokenize_text(text)
                        with torch.no_grad():
                            self._language_model.eval()
                            self._language_model.awareness_matrix.reset_state()
                            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self._device)
                            logits, _, meta = self._language_model(input_tensor)
                            # 取最后一个token的隐藏状态作为文本特征
                            text_feature = meta["awareness_state"]["focused"].cpu().numpy()
                        result["text_latent"] = text_feature
                        # 存储token ids用于训练
                        self._replay_buffer.append({"type": "text", "data": np.array(input_ids), "timestamp": time.time()})
                    except Exception as e:
                        _logger.warning("文本编码失败: %s", e)
                        self._replay_buffer.append({"type": "text", "data": text, "timestamp": time.time()})
                else:
                    self._replay_buffer.append({"type": "text", "data": text, "timestamp": time.time()})
                self._replay_buffer_stats["text_samples"] += 1
                self._replay_buffer_stats["total_added"] += 1
                result["collected"] = True

            # [P396] 决策结果接入训练推理循环
            # 推理时调用基底神经节decide()，把决策结果加到缓冲区
            if hasattr(self, 'basal_ganglia') and self.basal_ganglia is not None:
                try:
                    # 用视觉latent作为状态向量
                    if 'visual_latent' in result and result['visual_latent'] is not None:
                        state = torch.from_numpy(result['visual_latent'].flatten()).to(self._device)
                    else:
                        # 没有视觉数据，用随机状态测试
                        state = torch.randn(128, device=self._device)

                    # 调用decide()
                    candidates = ["billing", "technical_support", "account_access"]
                    decision_result = self.basal_ganglia.decide(state, candidates)

                    # 把决策结果加到缓冲区
                    self._replay_buffer.append({
                        "type": "decision",
                        "decision": max(decision_result, key=decision_result.get),  # 选中的决策
                        "decision_probs": decision_result,  # 每个选项的概率分布
                        "decision_confidence": max(decision_result.values()),  # 置信度
                        "timestamp": time.time()
                    })

                    self._replay_buffer_stats["decisions"] = self._replay_buffer_stats.get("decisions", 0) + 1
                    self._replay_buffer_stats["total_added"] += 1
                    result["decision"] = decision_result
                    result["decision_confidence"] = max(decision_result.values())
                except Exception as e:
                    _logger.warning("[P396] 决策结果采集失败: %s", e)

            self._train_infer_config["infer_count"] += 1
            result["buffer_size"] = len(self._replay_buffer)
            result["infer_count"] = self._train_infer_config["infer_count"]
            interval = self._train_infer_config["train_interval_steps"]
            if self._train_infer_config["infer_count"] % interval == 0:
                train_result = self.train_from_replay()
                result["train_executed"] = True
                result["train_loss"] = train_result.get("loss", 0.0)
            else:
                result["train_executed"] = False
            # [P269] 推理路径 writeback flush：推理步也按统一间隔表落盘
            #   （防长时推理期 fast weight pending 积累、Parameter 长期滞后）
            if self.interval_due("writeback", self._train_infer_config["infer_count"]):
                self._flush_writeback_all()
                result["writeback_flushed"] = True
            else:
                result["writeback_flushed"] = False
        except Exception as e:
            _logger.warning("推理采集失败: %s", e)
            result["error"] = str(e)
        return result

    def standard_language_generate(self, prompt, max_new_tokens=50, temperature=0.7, top_k=40, repetition_penalty=1.3, use_chat_template=True):
        """[P226] 标准语言层文本生成（手动生成循环 + Qwen chat template + Qwen BPE tokenizer + repetition_penalty）

        使用手动生成循环（embedding→_run_core_encoder→output_norm→lm_head），
        而非 Mixin 的 generate() 方法，确保 Qwen 架构兼容性。

        Args:
            prompt: 输入文本提示
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度（0=贪心解码）
            top_k: top-k 采样
            repetition_penalty: 重复惩罚系数（1.0=无惩罚，>1.0=抑制重复，推荐1.1-1.5）
            use_chat_template: 是否使用 Qwen chat template

        Returns:
            dict: {success, generated_text, generated_ids, prompt, num_tokens, new_tokens, error}
        """
        if not getattr(self, '_use_standard_language', False) or self._standard_language_model is None:
            # [P907§十] 懒装载待命中 → 推理请求触发按需挂载（mount_on=inference_request）
            if not self._ensure_standard_language_loaded():
                return {"success": False, "error": "标准语言层未启用或未初始化"}
        try:
            import torch
            tok = getattr(self, '_standard_language_tokenizer', None)
            model = self._standard_language_model

            # Qwen 特殊 token
            IM_START = 151644  # <|im_start|>
            IM_END = 151645    # <|im_end|>
            BOS = 151643       # <|endoftext|>

            # 构建输入
            if use_chat_template and tok is not None:
                # Qwen2.5 chat template
                chat_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                input_ids = tok.encode(chat_text)
            elif tok is not None:
                input_ids = tok.encode(prompt)
                if not input_ids or input_ids[0] != BOS:
                    input_ids = [BOS] + input_ids
            else:
                input_ids = [BOS] + [ord(ch) % 151936 for ch in prompt]

            generated = list(input_ids)
            model.eval()

            # 手动生成循环
            for step in range(max_new_tokens):
                input_tensor = torch.tensor([generated], dtype=torch.long).to(self._device)
                with torch.no_grad():
                    # embedding → core_encoder → output_norm → lm_head
                    hidden = model.layers["embedding"](input_tensor)
                    hidden = model._run_core_encoder(hidden)
                    if "output_norm" in model.layers:
                        hidden = model.layers["output_norm"](hidden)
                    logits = model.layers["lm_head"](hidden)

                next_logits = logits[0, -1, :]
                # [P226] repetition_penalty: 对已生成的 token 施加惩罚
                if repetition_penalty > 1.0 and len(generated) > 1:
                    for prev_token in set(generated[1:]):  # 跳过 BOS
                        if next_logits[prev_token] > 0:
                            next_logits[prev_token] /= repetition_penalty
                        else:
                            next_logits[prev_token] *= repetition_penalty
                if temperature > 0 and top_k > 0:
                    # top-k 采样
                    top_k_logits, top_k_indices = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                    probs = torch.softmax(top_k_logits / max(temperature, 1e-6), dim=-1)
                    idx = torch.multinomial(probs, 1).item()
                    next_token = top_k_indices[idx].item()
                else:
                    # 贪心解码
                    next_token = torch.argmax(next_logits).item()

                generated.append(next_token)
                if next_token == IM_END:
                    break

            new_ids = generated[len(input_ids):]
            if tok is not None:
                generated_text = tok.decode(new_ids)
            else:
                generated_text = ''.join(chr(tid) if 32 <= tid < 0x110000 else '?' for tid in new_ids)

            return {
                "success": True,
                "generated_text": generated_text,
                "generated_ids": generated,
                "prompt": prompt,
                "num_tokens": len(generated),
                "new_tokens": len(new_ids),
            }
        except Exception as e:
            import traceback
            return {"success": False, "error": str(e), "traceback": traceback.format_exc()}

    def get_standard_language_status(self):
        """[P226] 获取标准语言层状态"""
        if not getattr(self, '_use_standard_language', False):
            return {"enabled": False}
        model = getattr(self, '_standard_language_model', None)
        if model is None:
            return {"enabled": True, "loaded": False}
        n_params = sum(p.numel() for p in model.parameters())
        device = next(model.parameters()).device
        return {
            "enabled": True, "loaded": True,
            "model_type": type(model).__name__,
            "parameters": n_params,
            "parameters_m": round(n_params / 1e6, 1),
            "device": str(device),
            "frozen": all(not p.requires_grad for p in model.parameters()),
        }

    def collaborative_generate(self, prompt, max_new_tokens=60, temperature=0.7, top_k=40,
                                repetition_penalty=1.3, use_chat_template=True,
                                update_cognitive_state=True):
        """[P226] 标准层与四头层协作生成

        协作流程:
          1. 标准层(Qwen2.5)理解用户输入并生成回复
          2. 从标准层最后一层hidden states提取意图向量(256D)
          3. 四头层(FourHeadLanguageModel)的awareness_matrix接收意图向量，更新认知状态
          4. 返回生成文本 + 认知状态

        Args:
            prompt: 输入文本
            max_new_tokens: 最大生成token数
            temperature: 采样温度
            top_k: top-k采样
            repetition_penalty: 重复惩罚
            use_chat_template: 是否使用Qwen chat template
            update_cognitive_state: 是否更新四头层认知状态

        Returns:
            dict: {success, generated_text, cognitive_state, four_head_updated, error}
        """
        if not getattr(self, '_use_standard_language', False) or self._standard_language_model is None:
            return {"success": False, "error": "标准语言层未启用或未初始化"}

        try:
            import torch
            tok = getattr(self, '_standard_language_tokenizer', None)
            model = self._standard_language_model

            IM_START = 151644
            IM_END = 151645
            BOS = 151643

            if use_chat_template and tok is not None:
                chat_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                input_ids = tok.encode(chat_text)
            elif tok is not None:
                input_ids = tok.encode(prompt)
                if not input_ids or input_ids[0] != BOS:
                    input_ids = [BOS] + input_ids
            else:
                input_ids = [BOS] + [ord(ch) % 151936 for ch in prompt]

            generated = list(input_ids)
            last_hidden = None
            model.eval()

            for step in range(max_new_tokens):
                input_tensor = torch.tensor([generated], dtype=torch.long).to(self._device)
                with torch.no_grad():
                    hidden = model.layers["embedding"](input_tensor)
                    hidden = model._run_core_encoder(hidden)
                    if "output_norm" in model.layers:
                        hidden = model.layers["output_norm"](hidden)
                    logits = model.layers["lm_head"](hidden)
                last_hidden = hidden[:, -1, :].detach()

                next_logits = logits[0, -1, :]
                if repetition_penalty > 1.0 and len(generated) > 1:
                    for prev_token in set(generated[1:]):
                        if next_logits[prev_token] > 0:
                            next_logits[prev_token] /= repetition_penalty
                        else:
                            next_logits[prev_token] *= repetition_penalty

                if temperature > 0 and top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                    probs = torch.softmax(top_k_logits / max(temperature, 1e-6), dim=-1)
                    idx = torch.multinomial(probs, 1).item()
                    next_token = top_k_indices[idx].item()
                else:
                    next_token = torch.argmax(next_logits).item()

                generated.append(next_token)
                if next_token == IM_END:
                    break

            new_ids = generated[len(input_ids):]
            generated_text = tok.decode(new_ids) if tok is not None else ''.join(chr(t) if 32 <= t < 0x110000 else '?' for t in new_ids)

            cognitive_state = None
            four_head_updated = False
            if update_cognitive_state and hasattr(self, '_language_model') and self._language_model is not None:
                try:
                    d_model = last_hidden.shape[-1]
                    # 动态检测 awareness_matrix 期望的意图维度
                    target_intent_dim = 256
                    if hasattr(self._language_model, 'awareness_matrix'):
                        target_intent_dim = getattr(self._language_model.awareness_matrix, 'd_intent', 256)
                    # 投影到正确的意图维度
                    proj_attr = f'_std_to_intent_proj_{target_intent_dim}'
                    if not hasattr(self, proj_attr) or getattr(self, proj_attr).in_features != d_model:
                        setattr(self, proj_attr, torch.nn.Linear(d_model, target_intent_dim).to(self._device))
                    intent_vec = getattr(self, proj_attr)(last_hidden)  # (1, target_intent_dim)

                    if hasattr(self._language_model, 'awareness_matrix'):
                        self._language_model.eval()
                        with torch.no_grad():
                            feedback, awareness_state = self._language_model.awareness_matrix(intent_vec)
                        cognitive_state = {
                            "feedback_norm": float(feedback.norm().item()),
                            "intent_vec_norm": float(intent_vec.norm().item()),
                            "intent_dim": target_intent_dim,
                        }
                        four_head_updated = True
                except Exception as cog_e:
                    cognitive_state = {"error": str(cog_e)}

            return {
                "success": True,
                "generated_text": generated_text,
                "generated_ids": generated,
                "new_tokens": len(new_ids),
                "cognitive_state": cognitive_state,
                "four_head_updated": four_head_updated,
            }
        except Exception as e:
            import traceback
            return {"success": False, "error": str(e), "traceback": traceback.format_exc()}

