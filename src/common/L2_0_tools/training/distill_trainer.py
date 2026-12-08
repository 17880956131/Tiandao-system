# -*- coding: utf-8 -*-
"""
教师蒸馏训练 — Ollama教师模型蒸馏Tiandao主模型

P348-P2B 批次 2 第 3 项收编（教师/学生职责拆解）：
  - 教师侧（Ollama）= 外置数据生产，经 produce_batch(topic) 产出软标签 batch，不进训练图；
  - 学生侧 = TrainableComponent，train_step(batch, global_step) 只做前向返回蒸馏 loss，
    不 backward / 不 step / 不 clip（优化器、梯度裁剪与权重更新统一由 WholeBrainTrainingEngine）；
  - 删自建 _consciousness_optimizer 与两处 _orch._optimizer.step()（红线 8）；
  - HTTP 契约 boot/run/get_status 不变。

训练流程:
  1. 教师(Ollama) → produce_batch(topic) 为KG概念生成软标签+嵌入（数据生产，无梯度）
  2. 学生(主模型) → train_step 前向 → logits + embeddings
  3. loss = KL(学生logits, 教师logits) + MSE(学生embed, 教师embed) + 意识重建辅助损失
  4. 引擎统一 backward/step（train_component_step）

用法:
  POST /api/train/distill
    {"topics": ["AI","物理","生物"], "teacher_model":"granite4.1:8b", "epochs":3}
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

from common.L1_0_definitions.brand import get_logger

import json, os, time, logging, threading, urllib.request
from typing import Any, Dict, List, Optional

import numpy as np

# torch 防御性导入（mirror sensory_self_supervised.py:47-58）
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from common.L3_0_base.base.trainer.trainable_component import (
        BaseTrainableComponent,
        ComponentTrainConfig,
        TrainStepResult,
        ComponentRegistry,
    )
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from common.L3_0_base.base.service.service_locator import get_service

# L4 知识图谱验证桥（可选 — 缺失时降级为空结果）
try:
    from common.L4_0_engines.knowledge.graph.kg.verify.bridge import (
        query_kg_facts, query_kg_triples,
    )
except ImportError:
    def query_kg_facts(query: str) -> Dict:  # type: ignore
        return {}
    def query_kg_triples(query: str) -> List:  # type: ignore
        return []

from common.L2_0_tools.training.teaching.ollama.teacher.adapter import (
    OllamaTeacherAdapter,
)

try:
    from common.L2_0_tools.hardware.device_role import resolve_device_default
except Exception:  # pragma: no cover — L8
    def resolve_device_default(explicit, role_path, default="cpu"):  # type: ignore
        return explicit if explicit is not None else default

_logger = get_logger("distill_trainer")

from common.L2_0_tools.training.teaching.ollama_verify import OLLAMA_URL

# 基类选择：torch 可用 → BaseTrainableComponent(nn.Module)；否则 ToolBase（L8 降级）
if _HAS_TORCH:
    _BASE = BaseTrainableComponent
else:
    from common.L2_0_tools.tools_core.tool_base import ToolBase
    _BASE = ToolBase


class DistillationComponent(_BASE):
    """蒸馏可训练组件（P348-P2B 收编）。

    教师侧（Ollama）外置为数据生产（produce_batch），不进训练图；
    学生侧 train_step 只做前向返回蒸馏 loss，优化器/裁剪/step 由引擎统一负责。
    """

    _project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))))
    CHECKPOINT_DIR = os.path.join(_project_root, "data", "checkpoints")

    def __init__(self):
        if _HAS_TORCH:
            super().__init__()
        self._student: Any = None
        self._teacher: Any = None
        self._orch: Any = None
        self._engine: Any = None
        self._steps = 0
        self._losses: List[Dict] = []
        self._running = False
        self._topics: List[str] = []
        self._device = resolve_device_default(None, "training.distill_trainer")
        self._student_type = None
        self._consciousness: Any = None
        # [P348-P2B] 删除 self._consciousness_optimizer（红线 8，交引擎统一优化）
        self._cs_embed_buffer: List[np.ndarray] = []  # 仅用于 ensemble epoch 级缓冲（数据，非优化）
        self._cs_batch_size: int = 8
        self._ensemble: Any = None
        self._use_ensemble: bool = True
        # 多教师支持
        self._multi_teacher: Any = None
        self._use_multi_teacher: bool = False

    # ── 可训练组件契约（P145 / P348-P2B）──

    def get_component_name(self) -> str:
        return "distillation"

    def get_trainable_params(self) -> List[Any]:
        """暴露学生参数 + _consciousness 参数，交引擎统一优化。

        （对 spec §4.3.3 #2 第 3 条的修正：不只暴露 _consciousness，因蒸馏 loss 梯度流经
        学生参数，且 is_trainable() 要求非空。）
        """
        params: List[Any] = []
        seen = set()
        for owner in (self._student, self._consciousness):
            if owner is not None and hasattr(owner, "parameters"):
                try:
                    for p in owner.parameters():
                        if getattr(p, "requires_grad", True) and id(p) not in seen:
                            seen.add(id(p))
                            params.append(p)
                except Exception as e:
                    _logger.warning("get_trainable_params 操作失败: %s", e)
        return params

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception:
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config

    # ── 教师侧：数据生产（不进训练图）──

    def produce_batch(self, topic: str) -> Dict[str, Any]:
        """[P348-P2B] 教师前向 = 数据生产。Ollama 出软标签 + 嵌入，无梯度。"""
        if self._teacher is None:
            return {"topic": topic, "teacher_logits": None,
                    "teacher_embedding": None, "teacher_response": None}
        try:
            sample = self._teacher.generate_training_example(topic)
        except Exception as e:
            _logger.debug("教师取数失败 %s: %s", topic, e)
            return {"topic": topic, "teacher_logits": None,
                    "teacher_embedding": None, "teacher_response": None}
        return {
            "topic": topic,
            "teacher_logits": sample.get("teacher_logits"),
            "teacher_embedding": sample.get("teacher_embedding"),
            "teacher_response": sample.get("teacher_response"),
        }

    # ── 学生侧：单步前向（只做前向，不 backward/step）──

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """[P348-P2B] 单步前向：学生 forward + 蒸馏 loss + 意识辅助 loss。

        优化器、梯度裁剪与权重更新统一由 WholeBrainTrainingEngine 负责；
        无有效 batch 时返回带 grad_fn 的零损失（mirror sensory _zero_loss）。
        """
        if not _HAS_TORCH:
            return TrainStepResult(loss=torch.tensor(0.0), metrics={})

        total_loss = self._zero_loss()
        metrics: Dict[str, float] = {}
        auxiliary: Dict[str, torch.Tensor] = {}

        teacher_logits = batch.get("teacher_logits")
        teacher_embed = batch.get("teacher_embedding")

        if self._student is not None and teacher_logits is not None:
            try:
                self._student.train()
                text_tokens = torch.randint(0, 500, (1, 16))

                # ── KL 蒸馏（lm_forward 可用时）──
                if hasattr(self._student, "lm_forward"):
                    student_lm = self._student.lm_forward(text_tokens)
                    t_dim = student_lm.size(-1)
                    t_logits = torch.tensor(
                        np.array(teacher_logits[:t_dim], dtype=np.float32),
                        device=student_lm.device, dtype=torch.float32)
                    t_probs = F.softmax(t_logits / 3.0, dim=-1).unsqueeze(0).unsqueeze(0)
                    t_probs = t_probs.expand_as(student_lm)
                    student_soft = F.log_softmax(student_lm / 3.0, dim=-1)
                    kd_loss = F.kl_div(student_soft, t_probs, reduction='batchmean') * 9.0
                    total_loss = total_loss + kd_loss
                    metrics["kd_loss"] = float(kd_loss.item())

                # ── 嵌入对齐 MSE（encode_sensory 可用时）──
                if teacher_embed is not None and hasattr(self._student, "encode_sensory"):
                    sensory_vec = torch.tensor(
                        np.array(teacher_embed[:256], dtype=np.float32),
                        dtype=torch.float32).unsqueeze(0)
                    student_enc = self._student.encode_sensory(
                        sensory_vec.numpy().flatten())
                    if isinstance(student_enc, dict):
                        sv = list(student_enc.values())[0] if student_enc else np.zeros(128)
                    else:
                        sv = np.array(student_enc).flatten()[:128]
                    student_vec = torch.tensor(np.array(sv).flatten()[:128],
                                                dtype=torch.float32)
                    t_embed = torch.tensor(np.array(teacher_embed[:128], dtype=np.float32),
                                           dtype=torch.float32)
                    e_loss = F.mse_loss(student_vec, t_embed)
                    total_loss = total_loss + e_loss
                    metrics["embed_loss"] = float(e_loss.item())
            except Exception as e:
                _logger.debug("学生前向跳过: %s", e)

        # ── 意识重建辅助损失（单-adapter 路径；ensemble 路径走 epoch 级 train_consciousness_batch）──
        if (self._consciousness is not None and teacher_embed is not None
                and hasattr(self._consciousness, "forward")):
            try:
                fd = self._consciousness.frequency_dim
                emb128 = np.array(teacher_embed[:128], dtype=np.float32)
                c_emb = torch.tensor(emb128, dtype=torch.float32).unsqueeze(0)
                out = self._consciousness.forward(c_emb)
                r = (fd + 127) // 128
                tgt = torch.tensor(np.tile(emb128, r)[:fd], dtype=torch.float32).unsqueeze(0)
                cs_loss = F.mse_loss(out["frequency_spectrum"], tgt)
                auxiliary["consciousness"] = cs_loss
                metrics["cs_loss"] = float(cs_loss.item())
            except Exception as e:
                _logger.debug("意识辅助损失跳过: %s", e)

        metrics["total"] = float(total_loss.item() if hasattr(total_loss, "item") else 0.0)
        return TrainStepResult(loss=total_loss, metrics=metrics, auxiliary_losses=auxiliary)

    def is_trainable(self) -> bool:
        """[P368] TrainableComponent 接口：检查是否可训练"""
        config = self.get_train_config()
        return config.enabled and not config.freeze and len(self.get_trainable_params()) > 0


    def _zero_loss(self) -> torch.Tensor:
        """无有效可训练参数时零损失仍须带 grad_fn（P337）。"""
        params = self.get_trainable_params()
        if params:
            return 0.0 * sum(p.pow(2).sum() for p in params)
        return torch.tensor(0.0, device=self._device, requires_grad=True)

    # ── boot / 意识初始化 ──

    def boot(self, existing_modules: Optional[Dict] = None, teacher_model: str = "auto",
             load_checkpoint: Optional[str] = None, use_multi_teacher: bool = False,
             max_teachers: int = 0) -> int:
        existing = existing_modules or {}

        # 多教师模式
        if use_multi_teacher:
            try:
                from common.L2_0_tools.training.teaching.multi.teacher.manager import get_multi_teacher_manager
                self._multi_teacher = get_multi_teacher_manager()
                count = self._multi_teacher.auto_setup(max_teachers=max_teachers)
                if count > 0:
                    self._use_multi_teacher = True
                    _logger.info("多教师模式: %d 个教师已就绪（Ollama 服务发现）", count)
                else:
                    _logger.warning("多教师模式无可用教师，回落到单教师")
            except Exception as e:
                _logger.debug("多教师初始化失败: %s", e)

        # 单教师模式（auto 时自动从 Ollama 选第一个可用）
        if teacher_model == "auto":
            try:
                from common.L2_0_tools.training.teaching.ollama_verify import check_ollama_alive
                if check_ollama_alive():
                    import urllib.request
                    import json as _json
                    from common.L2_0_tools.training.teaching.ollama_verify import OLLAMA_URL
                    req = urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3)
                    data = _json.loads(req.read())
                    models = data.get("models", [])
                    if models:
                        models.sort(key=lambda m: m.get("size", 0), reverse=True)
                        teacher_model = models[0].get("name", teacher_model)
                        _logger.info("自动选择教师: %s", teacher_model)
            except Exception:
                teacher_model = "granite4.1:8b"

        self._teacher = OllamaTeacherAdapter(model=teacher_model)
        ok, api = self._teacher.check_model()
        if not ok:
            _logger.error("教师模型 %s 不可用", teacher_model)
            return 0
        _logger.info("教师: %s (%s)", teacher_model, api)

        # 优先从checkpoint加载已训练的模型
        self._student = None
        if load_checkpoint:
            self._student = self._try_load_checkpoint(load_checkpoint)
            if self._student:
                _logger.info("从checkpoint恢复: %s", load_checkpoint)
            else:
                _logger.warning("checkpoint加载失败: %s", load_checkpoint)

        if self._student is None:
            self._student = existing.get("model")
        if self._student is None:
            self._student = existing.get("tiandao_core_model")
        if self._student is None or not hasattr(self._student, 'forward'):
            try:
                from common.L5_2_services.self_optimizing.base import get_model
                self._student = get_model()
                self._student_type = "SelfAssemblingModel"
                _logger.info("获取主模型单例 SelfAssemblingModel")
            except Exception as e:
                _logger.warning("无法获取模型: %s", e)
                self._student = None

        if self._student:
            try:
                self._student.eval() if hasattr(self._student, 'eval') else None
            except Exception as e:
                _logger.warning("boot 操作失败: %s", e)

        # [P348-P2B] 不再 _orch.register("model") / 不再 _orch.build_optimizer()；
        # 学生参数由 get_trainable_params() 暴露，交 WholeBrainTrainingEngine 统一优化。
        self._orch = existing.get("unified_orch")

        self._boot_consciousness()

        # [P348-P2B] 注册组件到 ComponentRegistry，随后 lazy 建引擎（先注册后 load_config）
        if _HAS_TORCH:
            try:
                ComponentRegistry.get_instance().register(self)
            except Exception as e:
                _logger.debug("组件注册跳过: %s", e)
            try:
                from common.L4_0_engines.training.whole_brain.training_engine import (
                    WholeBrainTrainingEngine)
                eng = WholeBrainTrainingEngine()
                if eng.load_config():
                    eng.build_optimizer()
                    self._engine = eng
                    _logger.info("蒸馏组件已接入 WholeBrainTrainingEngine")
            except Exception as e:
                _logger.debug("训练引擎初始化跳过（L8）: %s", e)
                self._engine = None

        return 1 if (self._teacher and self._student) else 0

    def _boot_consciousness(self):
        if self._use_ensemble:
            try:
                # v2.0: 配置驱动工厂，消除硬编码变体接线
                from common.L4_0_engines.cognitive.consciousness import create_consciousness_component
                self._ensemble = create_consciousness_component("consciousness_ensemble")
                loaded = self._ensemble.boot()
                if self._ensemble.load_all():
                    _logger.info("意识集合从checkpoint恢复: %d 组件", loaded)
                else:
                    _logger.info("意识集合新建: %d 组件", loaded)
                return
            except Exception as e:
                _logger.debug("意识集合初始化跳过: %s", e)
                self._use_ensemble = False

        # 回退到单adapter模式
        try:
            from common.L4_0_engines.cognitive.consciousness import create_consciousness_component
            EmergentConsciousnessAdapter = create_consciousness_component("emergent_consciousness_adapter")
            cp_path = os.path.join(self.CHECKPOINT_DIR, "consciousness_latest.pt")
            if os.path.exists(cp_path):
                self._consciousness = EmergentConsciousnessAdapter.load_checkpoint(cp_path)
                _logger.info("意识矩阵从checkpoint恢复(V2): %d 参数",
                            self._consciousness.count_parameters() if self._consciousness else 0)
            if self._consciousness is None:
                self._consciousness = create_consciousness_component("emergent_consciousness_adapter")
                _logger.info("创建新意识矩阵(V2): %d 可训练参数",
                            self._consciousness.count_parameters())

            from common.L3_0_base.models_cognitive.cognitive.execution_loop import \
                CognitiveConsciousnessMatrix
            cm = CognitiveConsciousnessMatrix(
                time_steps=20, entity_dim=64, relation_dim=32, state_dim=128)
            self._consciousness.bind_matrix(cm)
            cm.update(np.random.randn(256).astype(np.float32))
            # [P348-P2B] 删除 self._consciousness_optimizer（红线 8；意识损失改 per-step 辅助损失，
            # 由引擎统一 step）
        except Exception as e:
            _logger.debug("意识训练器初始化跳过: %s", e)
            self._consciousness = None

    def generate_curriculum(self, kg_concepts: List[str], count: int = 30) -> List[str]:
        topics = list(kg_concepts)[:count]
        if len(topics) < count:
            try:
                import json as _j
                for f in ["data/knowledge/ownthink_kg_large.json",
                          "data/knowledge/ownthink_kg.json"]:
                    if os.path.exists(f):
                        with open(f, "r") as fh:
                            d = _j.load(fh)
                        for t in d.get("triples", []):
                            s = t.get("subject", "").split("[")[0].strip()
                            if s and s not in topics:
                                topics.append(s)
                            if len(topics) >= count:
                                break
                    if len(topics) >= count:
                        break
            except Exception as e:
                _logger.warning("generate_curriculum 操作失败: %s", e)
        return topics[:count]

    # ── 单步驱动（run 内部调用；不持优化器）──

    def distill_step(self, topic: str) -> Dict[str, float]:
        """单主题蒸馏步：多教师走指标记录（无梯度）；单教师走 produce_batch + 引擎驱动。"""
        if self._use_multi_teacher and self._multi_teacher:
            return self._multi_teacher_distill_step(topic)

        batch = self.produce_batch(topic)
        if not batch.get("teacher_response"):
            self._steps += 1
            return {"step": self._steps, "distill_loss": 0.0, "total_loss": 0.0}

        # [P348-P2B] 意识缓冲（仅 ensemble epoch 级使用；数据缓冲，非优化）
        if self._ensemble is not None and self._use_ensemble:
            te = np.array(batch.get("teacher_embedding"), dtype=np.float32)
            if te.size:
                self._cs_embed_buffer.append(te[:128].copy())

        result = self._drive_step(batch, self._steps)
        self._steps += 1

        d_loss = float(result.get("loss", 0.0)) if result else 0.0
        metrics = result.get("metrics", {}) if result else {}
        step_losses = {"step": self._steps, "distill_loss": round(d_loss, 4),
                       "total_loss": round(d_loss, 4)}
        for k, v in metrics.items():
            step_losses[k] = round(float(v), 4)
        self._losses.append(step_losses)
        return step_losses

    def _drive_step(self, batch: Dict[str, Any], global_step: int) -> Optional[Dict[str, Any]]:
        """经引擎驱动单步（engine.train_component_step）；引擎不可用时 L8 降级为纯前向。"""
        if self._engine is not None and hasattr(self._engine, "train_component_step"):
            try:
                return self._engine.train_component_step("distillation", batch, global_step)
            except Exception as e:
                _logger.debug("引擎驱动跳过: %s", e)
        # L8 降级：引擎不可用时仅前向记录 loss（不更新权重）
        try:
            res = self.train_step(batch, global_step)
            return {"loss": float(res.loss.item()), "metrics": res.metrics,
                    "component": "distillation"}
        except Exception as e:
            _logger.debug("纯前向降级跳过: %s", e)
            return None

    def _multi_teacher_distill_step(self, topic: str) -> Dict[str, float]:
        """多教师蒸馏步（指标记录；[P348-P2B] 删除越权 _orch._optimizer.step()）。"""
        self._steps += 1
        try:
            result = self._multi_teacher.distill_with_teachers(
                student=self._student, topic=topic, method="weighted_average")
            if "error" in result:
                return {"step": self._steps, "distill_loss": 0.0, "total_loss": 0.0,
                        "error": result["error"]}
            loss = result.get("loss", 0)
            teachers = result.get("teachers_used", [])
            # [P348-P2B] 不再越权 self._orch._optimizer.step()（红线 8）；
            # 多教师路径返回 detached float（无梯度），仅作指标记录。
            step_losses = {
                "step": self._steps,
                "distill_loss": round(float(loss), 4),
                "total_loss": round(float(loss), 4),
                "teachers_count": len(teachers),
                "teachers": teachers,
                "method": result.get("method", "multi_teacher"),
            }
            self._losses.append(step_losses)
            return step_losses
        except Exception as e:
            _logger.debug("多教师蒸馏步骤异常: %s", str(e)[:80])
            return {"step": self._steps, "distill_loss": 0.0, "total_loss": 0.0}

    def run(self, topics: Optional[List[str]] = None, epochs: int = 3,
            kg_concepts: Optional[List[str]] = None) -> Dict[str, Any]:
        if not self._teacher and not self._use_multi_teacher:
            return {"error": "教师未初始化"}

        if topics is None:
            topics = self.generate_curriculum(kg_concepts or [], count=30)

        t0 = time.time()
        for epoch in range(epochs):
            _logger.info("📚 蒸馏 Epoch %d/%d (%d 主题)", epoch + 1, epochs, len(topics))
            for i, topic in enumerate(topics):
                if self._running is False:
                    break
                _logger.info("  [%d/%d] %s", i + 1, len(topics), topic[:30])
                self.distill_step(topic)
                time.sleep(0.2)

            # ── Epoch-level consciousness batch training（仅 ensemble 路径；
            #    单-adapter 意识损失已在 train_step 内 per-step，不再需要 _train_consciousness_batch）──
            if self._cs_embed_buffer and self._ensemble is not None and self._use_ensemble:
                try:
                    cs_results = self._ensemble.train_consciousness_batch(
                        self._cs_embed_buffer, inner_epochs=50)
                    cs_loss = cs_results.get("bridge_loss", 0)
                    emg_loss = cs_results.get("emergence_loss", 0)
                    _logger.info("  🧠 意识集合: %d 概念, bridge=%.5f  emergence=%.5f",
                                len(self._cs_embed_buffer), cs_loss, emg_loss)
                except Exception as e:
                    _logger.debug("意识集合 epoch 训练跳过: %s", e)
                self._cs_embed_buffer.clear()

        # [P348-P2B 附带修复] 原 L445 读从未存在的 "task_loss" → avg_loss 恒为 0；改读 total_loss
        recent = self._losses[-10:]
        avg_loss = sum(l.get("total_loss", 0.0) for l in recent) / max(1, len(recent))
        elapsed = time.time() - t0
        return {
            "epochs": epochs, "topics": len(topics),
            "total_steps": self._steps, "elapsed_s": round(elapsed, 1),
            "avg_loss": round(avg_loss, 4),
            "teacher": self._teacher.model if self._teacher else "none",
            "recent_losses": self._losses[-5:],
        }

    def stop(self):
        self._running = False

    def get_status(self) -> Dict:
        return {
            "steps": self._steps,
            "losses": self._losses[-20:],
            "teacher_model": self._teacher.model if self._teacher else "none",
            "student_ready": self._student is not None,
            "running": self._running,
            "engine_ready": self._engine is not None,
        }

    def save_checkpoint(self, name: str = "latest") -> str:
        """保存模型权重到 data/checkpoints/{name}.pt"""
        if not self._student:
            raise RuntimeError("No model to save")
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        path = os.path.join(self.CHECKPOINT_DIR, "{}.pt".format(name))
        state = {
            "model_state_dict": self._student.state_dict(),
            "steps": self._steps,
            "losses": self._losses[-50:],
            "teacher": self._teacher.model if self._teacher else "unknown",
            "student_type": self._student_type or type(self._student).__name__,
        }
        torch.save(state, path)
        size_mb = os.path.getsize(path) / 1024 / 1024
        _logger.info("Checkpoint saved: %s (%.1f MB, %d steps)", path, size_mb, self._steps)

        if self._consciousness is not None:
            cs_path = os.path.join(self.CHECKPOINT_DIR, "consciousness_latest.pt")
            self._consciousness.save_checkpoint(cs_path)
            _logger.info("Consciousness saved: %s (%d params)",
                         cs_path, self._consciousness.count_parameters())

        if self._ensemble is not None:
            self._ensemble.save_all(os.path.join(self.CHECKPOINT_DIR, "ensemble"))
            _logger.info("Ensemble saved: data/checkpoints/ensemble/")

        return path

    def load_checkpoint(self, name: str = "latest") -> bool:
        """加载模型权重"""
        path = os.path.join(self.CHECKPOINT_DIR, "{}.pt".format(name))
        if not os.path.exists(path):
            _logger.warning("Checkpoint not found: %s", path)
            return False
        # [P494 四十九轮] 配置化装载池统一吞吐
        from common.L5_0_core.loading_pool import load_via_pool
        state = load_via_pool(
            path,
            lambda _p: torch.load(_p, map_location="cpu", weights_only=False),
            pool_key="distill_artifacts",
        )
        if self._student is None:
            self._try_load_checkpoint(name)
            return self._student is not None
        self._student.load_state_dict(state["model_state_dict"])
        self._steps = state.get("steps", 0)
        _logger.info("Checkpoint loaded: %s (steps=%d)", path, self._steps)
        return True

    def _try_load_checkpoint(self, name: str) -> Optional[Any]:
        """尝试从checkpoint重建完整模型"""
        path = os.path.join(self.CHECKPOINT_DIR, "{}.pt".format(name))
        if not os.path.exists(path):
            return None
        try:
            # [P494 四十九轮] 配置化装载池统一吞吐
            from common.L5_0_core.loading_pool import load_via_pool
            state = load_via_pool(
                path,
                lambda _p: torch.load(_p, map_location="cpu", weights_only=False),
                pool_key="distill_artifacts",
            )
            stype = state.get("student_type", "SelfAssemblingModel")
            self._steps = state.get("steps", 0)
            self._losses = state.get("losses", [])

            from common.L5_2_services.self_optimizing.base import get_model
            model = get_model()
            if "model_state_dict" in state:
                model.load_state_dict(state["model_state_dict"], strict=False)
            model.eval()
            self._student_type = stype
            return model
        except Exception as e:
            _logger.warning("Checkpoint重建失败: %s", e)
            return None


_trainer_instance: Optional[DistillationComponent] = None


def get_distillation_trainer() -> DistillationComponent:
    global _trainer_instance
    if _trainer_instance is None:
        _trainer_instance = DistillationComponent()
    return _trainer_instance

