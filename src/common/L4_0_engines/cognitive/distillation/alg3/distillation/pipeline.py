from __future__ import annotations
from common.L3_0_base import BaseModule
import logging, os, time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


class ALG3DistillationPipeline(BaseModule):
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.temperature = self.config.get("temperature", 3.0)
        self.alpha = self.config.get("alpha", 0.7)
        self.batch_size = self.config.get("batch_size", 8)
        self.max_grad_norm = self.config.get("max_grad_norm", 1.0)
        self.device = self.config.get("device", "cpu")
        
        self._teacher = None
        self._student = None
        self._optimizer = None
        self._scheduler = None
        self._distillation_controller = None
        self._consciousness_adapter = None
        self._knowledge_graph = None
        self._training_stats = {
            "total_steps": 0,
            "total_epochs": 0,
            "distill_loss_history": [],
            "embed_loss_history": [],
            "cs_loss_history": [],
            "total_loss_history": [],
        }
    
    def initialize(self, existing_modules: Optional[Dict] = None) -> bool:
        modules = existing_modules or {}
        
        self._distillation_controller = modules.get("distillation_controller")
        if self._distillation_controller is None:
            try:
                from common.L4_0_engines.cognitive.distillation.cognitive_distillation import (
                    CognitiveDistillationController)
                self._distillation_controller = CognitiveDistillationController(
                    base_temperature=self.temperature, base_alpha=self.alpha)
                logger.info("蒸馏控制器初始化: T=%.1f alpha=%.2f",
                           self.temperature, self.alpha)
            except Exception as e:
                logger.warning("蒸馏控制器初始化失败: %s", e)
        
        self._teacher = modules.get("teacher")
        if self._teacher is None:
            try:
                from common.L2_0_tools.training.teaching.ollama_teacher_adapter import (
                    OllamaTeacherAdapter)
                self._teacher = OllamaTeacherAdapter(
                    model=self.config.get("teacher_model", "granite4.1:8b"))
                ok, api = self._teacher.check_model()
                if ok:
                    logger.info("教师模型就绪: %s (%s)",
                               self.config.get("teacher_model"), api)
                else:
                    logger.warning("教师模型不可用，将使用模拟教师")
            except Exception as e:
                logger.warning("教师模型初始化失败: %s", e)
        
        self._student = modules.get("student") or modules.get("model")
        if self._student is None:
            try:
                from common.L5_2_services.self_optimizing.base import get_model
                self._student = get_model()
                logger.info("学生模型就绪: %s", type(self._student).__name__)
            except Exception as e:
                logger.error("学生模型初始化失败: %s", e)
                return False
        
        self._consciousness_adapter = modules.get("consciousness")
        if self._consciousness_adapter is None:
            try:
                from common.L4_0_engines.cognitive.consciousness import get_consciousness_class
                EmergentConsciousnessAdapter = get_consciousness_class("emergent_consciousness_adapter")
                self._consciousness_adapter = EmergentConsciousnessAdapter()
                logger.info("意识适配器就绪")
            except Exception as e:
                logger.warning("意识适配器初始化失败: %s", e)
        
        self._knowledge_graph = modules.get("knowledge_graph")
        
        self._optimizer = modules.get("optimizer")
        if self._optimizer is None and self._student is not None:
            try:
                self._optimizer = torch.optim.AdamW(
                    self._student.parameters(),
                    lr=self.config.get("lr", 5e-4),
                    weight_decay=self.config.get("weight_decay", 1e-5))
                logger.info("优化器初始化: AdamW lr=%s", self.config.get("lr", 5e-4))
            except Exception as e:
                logger.warning("优化器初始化失败: %s", e)
        
        if self._optimizer:
            self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self._optimizer, T_max=self.config.get("max_steps", 1000),
                eta_min=self.config.get("lr", 5e-4) * 0.1)
        
        return True
    
    def prepare_training_data(self, topics: List[str]) -> List[Dict]:
        dataset = []
        for topic in topics:
            if self._teacher is None:
                example = self._generate_synthetic_example(topic)
            else:
                example = self._teacher.generate_training_example(topic)
            
            if example.get("teacher_response"):
                dataset.append(example)
        
        logger.info("训练数据准备完成: %d 条", len(dataset))
        return dataset
    
    def _generate_synthetic_example(self, topic: str) -> Dict:
        vocab_size = 512
        teacher_logits = np.random.randn(vocab_size).astype(np.float32)
        teacher_embed = np.random.randn(256).astype(np.float32)
        return {
            "topic": topic,
            "teacher_response": f"关于 {topic} 的合成知识",
            "teacher_logits": teacher_logits.tolist(),
            "teacher_embedding": teacher_embed.tolist(),
        }
    
    def distill_step(self, example: Dict) -> Dict[str, float]:
        topic = example["topic"]
        teacher_logits = np.array(example.get("teacher_logits", []), dtype=np.float32)
        teacher_embed = np.array(example.get("teacher_embedding", []), dtype=np.float32)
        
        distill_loss = 0.0
        embed_loss = 0.0
        cs_loss = 0.0
        
        try:
            if self._student is None:
                return {"distill_loss": 0.0, "embed_loss": 0.0, "total_loss": 0.0}
            
            self._student.train()
            
            text_tokens = torch.randint(0, 500, (1, 16)).to(self.device)
            
            with torch.set_grad_enabled(True):
                if hasattr(self._student, 'forward'):
                    try:
                        logits, aux = self._student.forward(text_tokens)
                    except Exception as e:
                        logger.warning("distill_step 执行失败: %s", e)
                        logits = None
                
                if hasattr(self._student, 'lm_forward'):
                    try:
                        student_lm = self._student.lm_forward(text_tokens)
                        if len(teacher_logits) > 0:
                            t_dim = min(student_lm.size(-1), len(teacher_logits))
                            t_logits = torch.tensor(teacher_logits[:t_dim],
                                                     device=student_lm.device,
                                                     dtype=torch.float32)
                            t_probs = torch.nn.functional.softmax(
                                t_logits / self.temperature, dim=-1)
                            t_probs = t_probs.unsqueeze(0).unsqueeze(0).expand_as(student_lm)
                            student_soft = torch.nn.functional.log_softmax(
                                student_lm / self.temperature, dim=-1)
                            kd_loss = torch.nn.functional.kl_div(
                                student_soft, t_probs, reduction='batchmean') * (self.temperature ** 2)
                            distill_loss = float(kd_loss.item())
                            loss = kd_loss * self.alpha
                            loss.backward(retain_graph=True)
                    except Exception as e:
                        logger.debug("KL蒸馏跳过: %s", e)
                
                if distill_loss == 0 and len(teacher_embed) > 0:
                    try:
                        if hasattr(self._student, 'encode_sensory'):
                            sensory_vec = torch.tensor(teacher_embed[:256],
                                                       dtype=torch.float32,
                                                       device=self.device).unsqueeze(0)
                            student_enc = self._student.encode_sensory(
                                sensory_vec.detach().cpu().numpy().flatten())
                            if isinstance(student_enc, dict):
                                student_vec = torch.tensor(
                                    list(student_enc.values())[0] if student_enc else np.zeros(128),
                                    dtype=torch.float32, device=self.device)
                            else:
                                student_vec = torch.tensor(
                                    np.array(student_enc).flatten()[:128],
                                    dtype=torch.float32, device=self.device)
                            t_embed = torch.tensor(teacher_embed[:128],
                                                   dtype=torch.float32, device=self.device)
                            e_loss = torch.nn.functional.mse_loss(student_vec, t_embed)
                            embed_loss = float(e_loss.item())
                            e_loss.backward()
                    except Exception as e:
                        logger.debug("Embed对齐跳过: %s", e)
            
            if self._optimizer:
                torch.nn.utils.clip_grad_norm_(
                    self._student.parameters(), self.max_grad_norm)
                self._optimizer.step()
                self._optimizer.zero_grad(set_to_none=True)
            
            if self._scheduler:
                self._scheduler.step()
            
            if self._consciousness_adapter and len(teacher_embed) > 0:
                cs_loss = self._update_consciousness(teacher_embed[:128])
        
        except Exception as e:
            logger.debug("蒸馏步骤异常: %s", e)
        
        self._training_stats["total_steps"] += 1
        
        total_loss = distill_loss + embed_loss + cs_loss
        self._training_stats["distill_loss_history"].append(distill_loss)
        self._training_stats["embed_loss_history"].append(embed_loss)
        self._training_stats["cs_loss_history"].append(cs_loss)
        self._training_stats["total_loss_history"].append(total_loss)
        
        return {
            "step": self._training_stats["total_steps"],
            "topic": topic[:20],
            "distill_loss": round(distill_loss, 4),
            "embed_loss": round(embed_loss, 4),
            "cs_loss": round(cs_loss, 4),
            "total_loss": round(total_loss, 4),
        }
    
    def _update_consciousness(self, embed: np.ndarray) -> float:
        if self._consciousness_adapter is None:
            return 0.0
        
        try:
            c_emb = torch.tensor(embed, dtype=torch.float32).unsqueeze(0)
            out = self._consciousness_adapter.forward(c_emb)
            fd = getattr(self._consciousness_adapter, 'frequency_dim', 128)
            r = (fd + 127) // 128
            tgt = torch.tensor(np.tile(embed, r)[:fd], dtype=torch.float32).unsqueeze(0)
            loss = torch.nn.functional.mse_loss(out.get("frequency_spectrum", tgt), tgt)
            return float(loss.item())
        except Exception as e:
            logger.debug("意识更新跳过: %s", e)
            return 0.0
    
    def run_epoch(self, dataset: List[Dict]) -> Dict:
        t0 = time.time()
        epoch_losses = []
        
        for example in dataset:
            result = self.distill_step(example)
            epoch_losses.append(result)
            
            if self._training_stats["total_steps"] % 10 == 0:
                avg_distill = np.mean(self._training_stats["distill_loss_history"][-10:])
                avg_embed = np.mean(self._training_stats["embed_loss_history"][-10:])
                logger.info("步骤 %d: distill=%.4f embed=%.4f",
                           self._training_stats["total_steps"], avg_distill, avg_embed)
        
        elapsed = time.time() - t0
        self._training_stats["total_epochs"] += 1
        
        return {
            "epoch": self._training_stats["total_epochs"],
            "steps": len(dataset),
            "elapsed_s": round(elapsed, 2),
            "avg_distill_loss": round(
                np.mean([l["distill_loss"] for l in epoch_losses]), 4),
            "avg_embed_loss": round(
                np.mean([l["embed_loss"] for l in epoch_losses]), 4),
            "avg_cs_loss": round(
                np.mean([l["cs_loss"] for l in epoch_losses]), 4),
        }
    
    def train(self, topics: List[str], epochs: int = 3) -> Dict:
        logger.info("🚀 ALG-3 蒸馏训练开始: %d 主题, %d 轮", len(topics), epochs)
        
        dataset = self.prepare_training_data(topics)
        if not dataset:
            logger.warning("训练数据集为空")
            return {"error": "训练数据集为空"}
        
        results = []
        for epoch in range(epochs):
            logger.info("📚 Epoch %d/%d", epoch + 1, epochs)
            epoch_result = self.run_epoch(dataset)
            results.append(epoch_result)
            logger.info("  完成: distill=%.4f embed=%.4f cs=%.4f (%.2fs)",
                       epoch_result["avg_distill_loss"],
                       epoch_result["avg_embed_loss"],
                       epoch_result["avg_cs_loss"],
                       epoch_result["elapsed_s"])
        
        final_stats = self.get_stats()
        final_stats["epochs"] = epochs
        final_stats["topics"] = len(topics)
        final_stats["epoch_results"] = results
        
        logger.info("✅ ALG-3 蒸馏训练完成")
        return final_stats
    
    def get_stats(self) -> Dict:
        hist = self._training_stats
        if hist["total_loss_history"]:
            recent_10 = hist["total_loss_history"][-10:]
            avg_recent = np.mean(recent_10)
            min_loss = min(hist["total_loss_history"])
        else:
            avg_recent = 0.0
            min_loss = 0.0
        
        return {
            "total_steps": hist["total_steps"],
            "total_epochs": hist["total_epochs"],
            "avg_recent_loss": round(avg_recent, 4),
            "min_loss": round(min_loss, 4),
            "distillation_controller": {
                "temperature": self.temperature,
                "alpha": self.alpha,
            },
            "teacher_ready": self._teacher is not None,
            "student_ready": self._student is not None,
            "consciousness_ready": self._consciousness_adapter is not None,
        }
    
    def save_checkpoint(self, name: str = "alg3_distill") -> str:
        checkpoint_dir = os.path.join(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))), "data", "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, f"{name}.pt")
        
        state = {
            "model_state_dict": self._student.state_dict() if self._student else {},
            "optimizer_state_dict": self._optimizer.state_dict() if self._optimizer else {},
            "scheduler_state_dict": self._scheduler.state_dict() if self._scheduler else {},
            "training_stats": self._training_stats,
            "config": self.config,
        }
        torch.save(state, path)
        size_mb = os.path.getsize(path) / 1024 / 1024
        logger.info("ALG-3 Checkpoint saved: %s (%.1f MB)", path, size_mb)
        
        if self._consciousness_adapter:
            cs_path = os.path.join(checkpoint_dir, "alg3_consciousness.pt")
            self._consciousness_adapter.save_checkpoint(cs_path)
            logger.info("意识适配器保存: %s", cs_path)
        
        return path
    
    def load_checkpoint(self, name: str = "alg3_distill") -> bool:
        checkpoint_dir = os.path.join(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))), "data", "checkpoints")
        path = os.path.join(checkpoint_dir, f"{name}.pt")
        
        if not os.path.exists(path):
            logger.warning("Checkpoint not found: %s", path)
            return False
        
        state = torch.load(path, map_location=self.device, weights_only=False)
        
        if self._student and "model_state_dict" in state:
            self._student.load_state_dict(state["model_state_dict"], strict=False)
        
        if self._optimizer and "optimizer_state_dict" in state:
            self._optimizer.load_state_dict(state["optimizer_state_dict"])
        
        if self._scheduler and "scheduler_state_dict" in state:
            self._scheduler.load_state_dict(state["scheduler_state_dict"])
        
        if "training_stats" in state:
            self._training_stats = state["training_stats"]
        
        if "config" in state:
            self.config.update(state["config"])
        
        logger.info("ALG-3 Checkpoint loaded: %s (steps=%d)",
                    path, self._training_stats["total_steps"])
        return True


_alg3_instance: Optional[ALG3DistillationPipeline] = None


def get_alg3_distillation_pipeline(config: Optional[Dict] = None) -> ALG3DistillationPipeline:
    global _alg3_instance
    if _alg3_instance is None or config:
        _alg3_instance = ALG3DistillationPipeline(config=config)
    return _alg3_instance
