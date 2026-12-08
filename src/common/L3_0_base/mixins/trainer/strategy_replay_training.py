"""
[P344] 回放训练策略Mixin

把training_engine.py里的经验回放训练拆出来，
变成独立的可插拔策略。
"""

import logging

import numpy as np
import torch

_logger = logging.getLogger(__name__)


class ReplayTrainingStrategyMixin:
    """[P344] 回放训练策略Mixin

    提供功能：
    - train_from_replay()
    """

    def train_from_replay(self, batch_size=None, enable_alignment=True):
        """训练阶段：从回放缓冲区采样数据，进行自监督训练"""
        result = {"trained": False, "loss": 0.0, "visual_loss": 0.0, "tactile_loss": 0.0}
        if not hasattr(self, '_replay_buffer'):
            result["error"] = "训练推理循环未初始化"
            return result
        # 检查视觉编码器是否存在
        has_vision = (self._use_whole_brain_vision and hasattr(self, '_visual_encoder')) or (not self._use_whole_brain_vision and hasattr(self, '_visual_autoencoder'))
        bs = batch_size or self._train_infer_config["batch_size"]
        if len(self._replay_buffer) < bs:
            result["error"] = f"缓冲区数据不足: {len(self._replay_buffer)}"
            return result
        # [P224 修复] 单模态支持：视觉/听觉/语言各自独立检查样本数，
        # 某模态样本不足时跳过该模态训练，而非整体 return（原逻辑导致只有音频数据时训练永不执行）
        any_trained = False
        total_loss_sum = 0.0
        trained_modalities = 0
        try:
            # ── 视觉自监督训练（仅当有视觉编码器且样本充足时执行）──
            if has_vision and self._visual_optimizer is not None:
                visual_samples = [item for item in self._replay_buffer if item["type"] == "visual"]
                if len(visual_samples) >= bs:
                    indices = np.random.choice(len(visual_samples), size=bs, replace=False)
                    batch_data = np.stack([visual_samples[i]["data"] for i in indices])
                    batch_tensor = torch.from_numpy(batch_data).to(self._device)
                    self._visual_optimizer.zero_grad()
                    if self._use_whole_brain_vision and hasattr(self, '_visual_encoder'):
                        features = self._visual_encoder.encode_flat(batch_tensor)
                        recon = self._visual_encoder.decoder(features)
                        visual_loss = ((recon - batch_tensor) ** 2).mean()
                        visual_loss.backward()
                        if self._train_infer_config.get("gradient_clipping", True):
                            torch.nn.utils.clip_grad_norm_(self._visual_encoder.parameters(), max_norm=self._train_infer_config.get("max_grad_norm", 1.0))
                    else:
                        recon = self._visual_autoencoder(batch_tensor)
                        visual_loss = ((recon - batch_tensor) ** 2).mean()
                        visual_loss.backward()
                        if self._train_infer_config.get("gradient_clipping", True):
                            torch.nn.utils.clip_grad_norm_(self._visual_autoencoder.parameters(), max_norm=self._train_infer_config.get("max_grad_norm", 1.0))
                    self._visual_optimizer.step()
                    loss_val = visual_loss.item()
                    self._train_infer_loss_history["visual_recon"].append(loss_val)
                    self._train_infer_loss_history["total"].append(loss_val)
                    result["visual_loss"] = loss_val
                    total_loss_sum += loss_val
                    trained_modalities += 1
                    any_trained = True
            
            # [P155] 听觉自监督训练（音频重构）
            if self._use_whole_brain_audio and self._audio_encoder is not None and self._audio_optimizer is not None:
                audio_samples = [item for item in self._replay_buffer if item["type"] == "audio"]
                if len(audio_samples) >= bs:
                    try:
                        audio_indices = np.random.choice(len(audio_samples), size=bs, replace=False)
                        audio_batch_data = np.stack([audio_samples[i]["data"] for i in audio_indices])
                        audio_batch_tensor = torch.from_numpy(audio_batch_data).to(self._device)
                        
                        self._audio_optimizer.zero_grad()
                        # 使用AudioEncoder的train_sensory_step
                        train_result = self._audio_encoder.train_sensory_step(mel_flat=audio_batch_tensor)
                        audio_loss = train_result["loss"]
                        audio_loss.backward()
                        if self._train_infer_config.get("gradient_clipping", True):
                            torch.nn.utils.clip_grad_norm_(self._audio_encoder.parameters(), max_norm=self._train_infer_config.get("max_grad_norm", 1.0))
                        self._audio_optimizer.step()
                        
                        audio_loss_val = audio_loss.item()
                        self._train_infer_loss_history["audio_recon"].append(audio_loss_val)
                        result["audio_loss"] = audio_loss_val
                        total_loss_sum += audio_loss_val
                        trained_modalities += 1
                        any_trained = True
                        _logger.info("听觉自监督训练: audio_loss=%.6f", audio_loss_val)
                    except Exception as e:
                        _logger.warning("听觉自监督训练失败: %s", e)
                        result["audio_loss"] = 0.0
            
            # [P225 2026-09-11] 触觉自监督训练（触摸向量重建）
            if self._use_whole_brain_tactile and self._tactile_encoder is not None and self._tactile_optimizer is not None:
                tactile_samples = [item for item in self._replay_buffer if item["type"] == "tactile"]
                if len(tactile_samples) >= bs:
                    try:
                        tactile_indices = np.random.choice(len(tactile_samples), size=bs, replace=False)
                        tactile_batch_data = np.stack([tactile_samples[i]["data"] for i in tactile_indices])
                        tactile_batch_tensor = torch.from_numpy(tactile_batch_data).to(self._device)
                        
                        self._tactile_optimizer.zero_grad()
                        latent, recon = self._tactile_encoder(tactile_batch_tensor)
                        tactile_loss = ((recon - tactile_batch_tensor) ** 2).mean()
                        tactile_loss.backward()
                        if self._train_infer_config.get("gradient_clipping", True):
                            torch.nn.utils.clip_grad_norm_(self._tactile_encoder.parameters(), max_norm=self._train_infer_config.get("max_grad_norm", 1.0))
                        self._tactile_optimizer.step()
                        
                        tactile_loss_val = tactile_loss.item()
                        self._train_infer_loss_history["tactile_recon"].append(tactile_loss_val)
                        result["tactile_loss"] = tactile_loss_val
                        total_loss_sum += tactile_loss_val
                        trained_modalities += 1
                        any_trained = True
                        _logger.info("触觉自监督训练: tactile_loss=%.6f", tactile_loss_val)
                    except Exception as e:
                        _logger.warning("触觉自监督训练失败: %s", e)
                        result["tactile_loss"] = 0.0
            
            # [P155] 语言自监督训练（因果语言建模）
            language_losses = []
            if (self._use_whole_brain_language and self._language_model is not None 
                and self._language_optimizer is not None and self._language_tokenizer is not None):
                text_samples = [item for item in self._replay_buffer if item["type"] == "text" and isinstance(item["data"], np.ndarray)]
                if len(text_samples) >= bs:
                    try:
                        text_indices = np.random.choice(len(text_samples), size=min(bs, len(text_samples)), replace=False)
                        text_batch = [text_samples[i]["data"] for i in text_indices]
                        
                        # 确保所有样本长度一致
                        max_len = max(len(t) for t in text_batch)
                        max_len = min(max_len, 128)
                        padded_batch = []
                        for t in text_batch:
                            if len(t) < max_len:
                                t = np.pad(t, (0, max_len - len(t)), constant_values=0)
                            padded_batch.append(t[:max_len])
                        
                        input_ids = torch.tensor(np.stack(padded_batch), dtype=torch.long, device=self._device)
                        labels = input_ids.clone()
                        labels[labels == 0] = -100  # padding位置忽略损失
                        
                        # 训练
                        self._language_model.train()
                        self._language_model.awareness_matrix.reset_state()
                        self._language_optimizer.zero_grad()
                        logits, lm_loss, meta = self._language_model(input_ids, labels=labels)
                        lm_loss.backward()
                        if self._train_infer_config.get("gradient_clipping", True):
                            torch.nn.utils.clip_grad_norm_(self._language_model.parameters(), max_norm=self._train_infer_config.get("max_grad_norm", 1.0))
                        self._language_optimizer.step()
                        
                        language_losses.append(lm_loss.item())
                        result["language_loss"] = lm_loss.item()
                        result["perplexity"] = torch.exp(lm_loss).item()
                        self._train_infer_loss_history["language_mlm"].append(lm_loss.item())
                        total_loss_sum += lm_loss.item()
                        trained_modalities += 1
                        any_trained = True
                        _logger.info("语言自监督训练: lm_loss=%.4f, ppl=%.2f", lm_loss.item(), torch.exp(lm_loss).item())
                    except Exception as e:
                        _logger.warning("语言自监督训练失败: %s", e)
                        result["language_loss"] = 0.0
            
            # [P155 多模态对齐] 多模态对齐训练（用语言作为桥梁）
            # [P156 优化] 支持分离训练，通过enable_alignment参数控制是否执行对齐训练
            if (enable_alignment and self._use_multimodal_alignment and self._multimodal_alignment_engine is not None
                and self._use_whole_brain_vision and self._use_whole_brain_language):
                try:
                    # 从视觉编码器提取特征
                    visual_features = None
                    if len(visual_samples) >= bs and hasattr(self, '_visual_encoder'):
                        vis_indices = np.random.choice(len(visual_samples), size=min(bs, len(visual_samples)), replace=False)
                        vis_batch = np.stack([visual_samples[i]["data"] for i in vis_indices])
                        vis_tensor = torch.from_numpy(vis_batch).to(self._device)
                        # [P156 改进] 不使用no_grad，允许梯度回传到视觉编码器（端到端训练）
                        visual_features = self._visual_encoder.encode_flat(vis_tensor)
                    
                    # 从语言模型提取特征
                    language_features = None
                    if len(text_samples) >= bs and hasattr(self, '_language_model'):
                        text_indices = np.random.choice(len(text_samples), size=min(bs, len(text_samples)), replace=False)
                        text_batch = [text_samples[i]["data"] for i in text_indices]
                        max_len = max(len(t) for t in text_batch)
                        max_len = min(max_len, 128)
                        padded_batch = []
                        for t in text_batch:
                            if len(t) < max_len:
                                t = np.pad(t, (0, max_len - len(t)), constant_values=0)
                            padded_batch.append(t[:max_len])
                        input_ids = torch.tensor(padded_batch, dtype=torch.long, device=self._device)
                        # [P156 修复] 不使用no_grad，允许梯度回传到语言模型（端到端训练）
                        # 先reset_state，避免复用上一次计算图的状态
                        self._language_model.train()
                        self._language_model.awareness_matrix.reset_state()
                        logits, _, meta = self._language_model(input_ids)
                        if 'hidden_states' in meta and meta['hidden_states'] is not None:
                            # 使用最后一层隐藏状态的均值（seq_len维度平均）
                            hidden = meta['hidden_states']
                            if hidden.dim() == 3:
                                language_features = hidden.mean(dim=1)  # (batch, d_model)
                            else:
                                language_features = hidden[:, -1, :] if hidden.dim() == 3 else hidden
                        else:
                            # [P156 修复] 使用语言模型的d_model而不是硬编码的256维
                            lang_d_model = self._language_model.d_model if hasattr(self._language_model, 'd_model') else 256
                            last_logits = logits[:, -1, :]  # (batch, vocab_size)
                            # 简单的平均池化：将vocab_size维度平均池化到d_model维
                            pool_size = last_logits.shape[1] // lang_d_model
                            if pool_size > 1:
                                language_features = last_logits[:, :pool_size*lang_d_model].view(-1, lang_d_model, pool_size).mean(dim=-1)
                            else:
                                # 如果vocab_size小于d_model，填充到d_model
                                language_features = torch.zeros(last_logits.shape[0], lang_d_model, device=last_logits.device)
                                language_features[:, :last_logits.shape[1]] = last_logits
                    
                    # 从听觉编码器提取特征
                    audio_features = None
                    if (self._use_whole_brain_audio and len(audio_samples) >= bs 
                        and hasattr(self, '_audio_encoder') and self._audio_encoder is not None):
                        aud_indices = np.random.choice(len(audio_samples), size=min(bs, len(audio_samples)), replace=False)
                        aud_batch = np.stack([audio_samples[i]["data"] for i in aud_indices])
                        aud_tensor = torch.from_numpy(aud_batch).to(self._device)
                        # [P156 改进] 不使用no_grad，允许梯度回传到听觉编码器（端到端训练）
                        audio_features = self._audio_encoder.encode_flat(aud_tensor)
                    
                    # [P156 修复] 收集视觉、听觉和语言模型的参数（用于端到端训练）
                    # 语言模型已修复状态管理问题（reset_state），可以参与端到端训练
                    external_params = []
                    if hasattr(self, '_visual_encoder') and self._visual_encoder is not None:
                        external_params.extend(list(self._visual_encoder.parameters()))
                    if hasattr(self, '_audio_encoder') and self._audio_encoder is not None:
                        external_params.extend(list(self._audio_encoder.parameters()))
                    if hasattr(self, '_language_model') and self._language_model is not None:
                        external_params.extend(list(self._language_model.parameters()))
                    
                    # 执行端到端多模态对齐训练（视觉和听觉编码器参与梯度更新）
                    if visual_features is not None and language_features is not None:
                        alignment_result = self._multimodal_alignment_engine.align_e2e(
                            visual_features=visual_features,
                            language_features=language_features,
                            audio_features=audio_features,
                            external_params=external_params,
                            lr=5e-4
                        )
                        alignment_losses = alignment_result['losses']
                        result["alignment_loss"] = alignment_losses.get('total_alignment_loss', 0.0)
                        result["visual_language_alignment_loss"] = alignment_losses.get('visual_language_loss', 0.0)
                        result["language_audio_alignment_loss"] = alignment_losses.get('language_audio_loss', 0.0)
                        result["visual_audio_alignment_loss"] = alignment_losses.get('visual_audio_loss', 0.0)
                        
                        # 更新总损失
                        # [P156 优化] 调整对齐损失权重：从0.25增加到0.4，提升对齐训练效果
                        visual_w = 0.2
                        audio_w = 0.2
                        language_w = 0.2
                        alignment_w = 0.4
                        result["total_loss"] = (result.get("visual_loss", 0.0) * visual_w + 
                                                result.get("audio_loss", 0.0) * audio_w + 
                                                result.get("language_loss", 0.0) * language_w + 
                                                result.get("alignment_loss", 0.0) * alignment_w)
                        
                        _logger.info("[P156 端到端多模态对齐] 对齐训练（视觉+听觉+语言端到端）: VL=%.4f, LA=%.4f, VA=%.4f, Total=%.4f",
                                    alignment_losses.get('visual_language_loss', 0),
                                    alignment_losses.get('language_audio_loss', 0),
                                    alignment_losses.get('visual_audio_loss', 0),
                                    alignment_losses.get('total_alignment_loss', 0))
                except Exception as e:
                    _logger.warning("[P155 多模态对齐] 多模态对齐训练失败: %s", e)
                    result["alignment_loss"] = 0.0
            
            # [P224 修复] 单模态汇总：至少一个模态训练成功即标记 trained（原逻辑仅视觉训练成功才标记）
            if any_trained:
                self._replay_buffer_stats["total_trained"] += 1
                result["trained"] = True
                avg_loss = total_loss_sum / trained_modalities if trained_modalities > 0 else 0.0
                result["loss"] = avg_loss
                result["total_loss"] = avg_loss
            result["batch_size"] = bs
            result["buffer_size"] = len(self._replay_buffer)
            
            if self._replay_buffer_stats["total_trained"] > 0 and self._replay_buffer_stats["total_trained"] % 10 == 0:
                _logger.info("训练推理循环: step=%d, loss=%.6f, buffer=%d",
                           self._replay_buffer_stats["total_trained"], result.get("loss", 0.0), len(self._replay_buffer))
        except Exception as e:
            _logger.warning("回放训练失败: %s", e)
            result["error"] = str(e)
        return result
