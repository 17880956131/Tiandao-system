"""
多教师管理器 — 支持多个 Ollama 教师模型进行蒸馏

功能：
  1. 自动发现和加载多个 Ollama 教师模型
  2. 兼容模式：支持不同大小的模型组合
  3. 教师权重调整：不同教师可以有不同的影响权重
  4. 多教师集成：聚合多个教师的输出

使用方式：
  manager = MultiTeacherManager()
  manager.add_teacher("granite4.1:8b", weight=0.6, role="primary")
  manager.add_teacher("qwen2.5:7b", weight=0.3, role="secondary")
  manager.add_teacher("llama3.1:8b", weight=0.1, role="diversity")
  
  # 批量蒸馏
  result = manager.distill_with_teachers(
      student=model,
      topic="什么是机器学习",
      method="weighted_average"  # weighted_average / consensus / bootstrap
  )
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import json
import logging
from common.L1_0_definitions.brand import get_logger
import time
import urllib.request
import urllib.error
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L2_0_tools.training.teaching.ollama.teacher.adapter import OllamaTeacherAdapter
from common.L2_0_tools.training.teaching.ollama_verify import OLLAMA_URL

from ._types import EnsembleMethod, MultiTeacherConfig, TeacherModel, TeacherRole

_logger = get_logger("multi_teacher")


class MultiTeacherManager(ToolBase):
    """多教师管理器"""

    def __init__(self, config: Optional[MultiTeacherConfig] = None):
        self._teachers: Dict[str, TeacherModel] = {}
        self._cache: Dict[str, Any] = {}
        self._config = config or MultiTeacherConfig()
        self._lock_lock = False

    # ── 教师管理 ──────────────────────────────────────────────

    def add_teacher(self, model_name: str, weight: float = 1.0,
                    role: str = "PRIMARY") -> bool:
        """添加教师模型"""
        if model_name in self._teachers:
            _logger.warning("教师 %s 已存在", model_name)
            return False

        adapter = OllamaTeacherAdapter(model=model_name)
        ok, api = adapter.check_model()

        teacher = TeacherModel(
            name=model_name,
            adapter=adapter,
            weight=weight,
            role=TeacherRole[role.upper()] if role.upper() in TeacherRole.__members__ else TeacherRole.PRIMARY,
            ready=ok,
            api_type=api,
        )

        self._teachers[model_name] = teacher
        _logger.info("添加教师: %s (权重=%.2f, 角色=%s, 就绪=%s)",
                    model_name, weight, role, "是" if ok else "否")
        return ok

    def remove_teacher(self, model_name: str) -> bool:
        """移除教师模型"""
        if model_name not in self._teachers:
            return False
        del self._teachers[model_name]
        _logger.info("移除教师: %s", model_name)
        return True

    def set_weight(self, model_name: str, weight: float) -> bool:
        """设置教师权重"""
        if model_name not in self._teachers:
            return False
        self._teachers[model_name].weight = weight
        _logger.info("更新权重: %s = %.2f", model_name, weight)
        return True

    def get_ready_teachers(self) -> List[TeacherModel]:
        """获取就绪的教师列表"""
        return [t for t in self._teachers.values() if t.ready]

    # ── 自动发现 ──────────────────────────────────────────────

    def auto_discover(self) -> List[Dict[str, Any]]:
        """自动发现可用的 Ollama 教师模型"""
        discovered = []

        try:
            req = urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5)
            data = json.loads(req.read())
        except Exception as e:
            _logger.warning("Ollama 发现失败: %s", e)
            return discovered

        for m in data.get("models", []):
            name = m.get("name", "")
            size_gb = m.get("size", 0) / 1e9

            # 测试模型是否可用
            adapter = type("Adapter", (), {
                "model": name,
                "_working_api": None,
                "_cache": {},
                "check_model": lambda self, api=["/api/chat", "/api/generate"]: self._check(api),
                "_check": lambda self, apis: self._try_apis(apis),
                "_try_apis": lambda self, apis: self._test_apis(apis),
            })()

            # 简化测试
            test_adapter = _TestAdapter(name)
            ok, api = test_adapter.check()

            if ok:
                # 根据模型大小分配角色
                if size_gb >= 13:  # >=13B
                    role = TeacherRole.PRIMARY
                    weight = 0.5
                elif size_gb >= 7:  # 7-13B
                    role = TeacherRole.SECONDARY
                    weight = 0.3
                else:  # <7B
                    role = TeacherRole.DIVERSITY
                    weight = 0.2

                discovered.append({
                    "name": name,
                    "size_gb": round(size_gb, 1),
                    "api": api,
                    "role": role.name,
                    "weight": weight,
                    "ready": ok,
                })

        return discovered

    def _calc_max_teachers(self, ram_mb: int = None) -> int:
        """根据 RAM 大小计算可同时加载的最大教师数

        每个教师模型在 Ollama 中运行时需要 VRAM/RAM，根据可用内存估算上限。
        算法:
          可用内存 = RAM * 0.3  (留 70% 给系统+训练+学生模型)
          每个教师平均占 4GB
          max_teachers = 可用内存 / 4GB
          最终取 [1, 8] 范围内
        """
        if ram_mb is None:
            try:
                if os.name == "nt":
                    # [P515 修复] Windows ctypes 直读（去 psutil）
                    from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                    _st = _w32.mem_status()
                    ram_mb = (_st[0] // (1024 * 1024)) if _st else 4096
                else:
                    import psutil
                    ram_mb = psutil.virtual_memory().total // (1024 * 1024)
            except Exception:
                ram_mb = 4096

        avg_gb_per_teacher = 4.0
        available_gb = (ram_mb / 1024) * 0.3
        max_t = max(1, min(int(available_gb / avg_gb_per_teacher), 8))
        return max_t

    def auto_setup(self, max_teachers: int = 0) -> int:
        """自动配置多个教师模型

        Args:
            max_teachers: 0 时根据 RAM 自动计算；否则使用指定值
        """
        if max_teachers <= 0:
            cfg_max = getattr(self._config, "max_teachers", 0)
            if cfg_max and cfg_max > 0:
                max_teachers = cfg_max
            else:
                max_teachers = self._calc_max_teachers()

        discovered = self.auto_discover()
        if not discovered:
            _logger.warning("未发现可用 Ollama 模型")
            return 0

        total_size = 0
        for m in discovered:
            total_size += m.get("size_gb", 0)
        _logger.info("Ollama 服务发现 %d 个模型，总大小 %.1f GB",
                     len(discovered), total_size)
        for m in discovered[:5]:
            _logger.info("  - %s (%.1f GB, %s)",
                         m["name"], m.get("size_gb", 0), m.get("role", "?"))

        discovered.sort(key=lambda x: x.get("weight", 0), reverse=True)

        count = 0
        for info in discovered[:max_teachers]:
            if self.add_teacher(
                info["name"],
                weight=info["weight"],
                role=info["role"],
            ):
                count += 1

        _logger.info("自动配置完成: %d/%d 教师就绪 (max=%d)",
                     count, len(discovered), max_teachers)
        return count

    # ── 多教师蒸馏 ──────────────────────────────────────────────

    def distill_with_teachers(
        self,
        student: Any,
        topic: str,
        method: str = "weighted_average"
    ) -> Dict[str, Any]:
        """使用多个教师进行蒸馏"""
        ready = self.get_ready_teachers()
        if not ready:
            return {"error": "无可用教师"}

        method_enum = EnsembleMethod[method.upper()] if method.upper() in EnsembleMethod.__members__ else EnsembleMethod.WEIGHTED_AVERAGE

        # 并行收集所有教师的输出
        teacher_outputs = []
        for teacher in ready:
            output = self._get_teacher_output(teacher, topic)
            if output:
                output["teacher_name"] = teacher.name
                output["teacher_weight"] = teacher.weight
                teacher_outputs.append(output)

        if not teacher_outputs:
            return {"error": "所有教师调用失败"}

        # 根据方法聚合
        if method_enum == EnsembleMethod.WEIGHTED_AVERAGE:
            result = self._weighted_average蒸馏(teacher_outputs, student, topic)
        elif method_enum == EnsembleMethod.CONSENSUS:
            result = self._consensus蒸馏(teacher_outputs, student, topic)
        elif method_enum == EnsembleMethod.BOOTSTRAP:
            result = self._bootstrap蒸馏(teacher_outputs, student, topic)
        else:
            result = self._weighted_average蒸馏(teacher_outputs, student, topic)

        result["teachers_used"] = [t["teacher_name"] for t in teacher_outputs]
        result["method"] = method
        return result

    def _get_teacher_output(self, teacher: TeacherModel, topic: str) -> Optional[Dict]:
        """获取单个教师的输出"""
        t0 = time.time()

        # 检查缓存
        cache_key = f"{teacher.name}:{topic}"
        if self._config.cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]

        try:
            # 生成回复
            response = teacher.adapter.generate(f"请解释: {topic}\n简短回答。", max_tokens=200)
            if not response:
                teacher.failed_calls += 1
                return None

            # 生成 logits
            logits = teacher.adapter.generate_logits(topic)
            embed = teacher.adapter.generate_embedding(response)

            teacher.total_calls += 1
            teacher.latency_ms = (time.time() - t0) * 1000

            result = {
                "response": response,
                "logits": logits,
                "embedding": embed,
                "latency_ms": teacher.latency_ms,
            }

            # 缓存
            if self._config.cache_enabled:
                if len(self._cache) > self._config.max_cache_size:
                    # 清除最老的50%
                    oldest = list(self._cache.keys())[:self._config.max_cache_size // 2]
                    for k in oldest:
                        del self._cache[k]
                self._cache[cache_key] = result

            return result

        except Exception as e:
            teacher.failed_calls += 1
            _logger.debug("教师 %s 调用失败: %s", teacher.name, str(e)[:60])
            return None

    def _weighted_average_distill(
        self,
        teacher_outputs: List[Dict],
        student: Any,
        topic: str
    ) -> Dict[str, Any]:
        """加权平均蒸馏"""
        total_weight = sum(t["teacher_weight"] for t in teacher_outputs)

        # 加权平均 logits
        fused_logits = np.zeros(500, dtype=np.float32)
        fused_embed = np.zeros(128, dtype=np.float32)

        for t in teacher_outputs:
            w = t["teacher_weight"] / total_weight
            fused_logits += w * t["logits"][:500]
            fused_embed += w * t["embedding"][:128]

        # 对学生进行蒸馏
        loss = self._distill_student(student, topic, fused_logits, fused_embed)

        return {
            "loss": loss,
            "teacher_count": len(teacher_outputs),
            "avg_latency_ms": np.mean([t["latency_ms"] for t in teacher_outputs]),
            "consensus_response": teacher_outputs[0]["response"],  # 用最高权重教师的回复
        }

    def _consensus_distill(
        self,
        teacher_outputs: List[Dict],
        student: Any,
        topic: str
    ) -> Dict[str, Any]:
        """共识蒸馏"""
        # 找出共识回复
        responses = [t["response"] for t in teacher_outputs]

        # 简单共识：最长回复（通常更详细）
        consensus = max(responses, key=len)

        # 加权平均 logits
        fused_logits = np.zeros(500, dtype=np.float32)
        fused_embed = np.zeros(128, dtype=np.float32)
        total_weight = sum(t["teacher_weight"] for t in teacher_outputs)

        for t in teacher_outputs:
            w = t["teacher_weight"] / total_weight
            fused_logits += w * t["logits"][:500]
            fused_embed += w * t["embedding"][:128]

        loss = self._distill_student(student, topic, fused_logits, fused_embed)

        return {
            "loss": loss,
            "teacher_count": len(teacher_outputs),
            "consensus_response": consensus,
            "agreement_rate": 1.0,  # 简化
        }

    def _bootstrap_distill(
        self,
        teacher_outputs: List[Dict],
        student: Any,
        topic: str
    ) -> Dict[str, Any]:
        """自举蒸馏：随机选择教师组合"""
        import random

        # 随机选择子集
        subset = random.sample(teacher_outputs, max(1, len(teacher_outputs) // 2 + 1))

        fused_logits = np.zeros(500, dtype=np.float32)
        fused_embed = np.zeros(128, dtype=np.float32)
        total_weight = sum(t["teacher_weight"] for t in subset)

        for t in subset:
            w = t["teacher_weight"] / total_weight if total_weight > 0 else 1.0 / len(subset)
            fused_logits += w * t["logits"][:500]
            fused_embed += w * t["embedding"][:128]

        loss = self._distill_student(student, topic, fused_logits, fused_embed)

        return {
            "loss": loss,
            "teacher_count": len(subset),
            "teachers_used": [t["teacher_name"] for t in subset],
            "bootstrap": True,
        }

    def _distill_student(
        self,
        student: Any,
        topic: str,
        teacher_logits: np.ndarray,
        teacher_embed: np.ndarray
    ) -> float:
        """对学生进行蒸馏"""
        try:
            import torch

            if student is None:
                return 0.0

            # 准备输入
            text_vec = np.zeros(256, dtype=np.float32)
            for i, ch in enumerate(topic[:min(len(topic), 256)]):
                text_vec[i] = (ord(ch) % 256) / 256.0

            tensor = torch.tensor(text_vec, dtype=torch.float32).unsqueeze(0)

            # 学生前向
            if hasattr(student, 'encode_sensory'):
                student_out = student.encode_sensory(tensor)
            elif hasattr(student, 'forward'):
                student_out = student.forward(tensor)
            else:
                return 0.0

            # 计算损失
            if isinstance(student_out, torch.Tensor):
                student_vec = student_out.detach().cpu().numpy().flatten()
                loss = float(np.mean((student_vec[:len(teacher_embed)] - teacher_embed) ** 2))
            else:
                loss = 0.0

            return loss

        except Exception as e:
            _logger.debug("蒸馏损失计算失败: %s", str(e)[:60])
            return 0.0

    # ── 状态查询 ──────────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        """获取多教师状态"""
        teachers = []
        for name, t in self._teachers.items():
            teachers.append({
                "name": name,
                "ready": t.ready,
                "weight": t.weight,
                "role": t.role.name,
                "api": t.api_type,
                "latency_ms": round(t.latency_ms, 1),
                "total_calls": t.total_calls,
                "success_rate": round(t.success_rate, 3),
            })

        return {
            "total_teachers": len(self._teachers),
            "ready_teachers": len(self.get_ready_teachers()),
            "teachers": teachers,
            "cache_size": len(self._cache),
            "config": {
                "ensemble_method": self._config.ensemble_method,
                "cache_enabled": self._config.cache_enabled,
            }
        }

    def reset_stats(self) -> None:
        """重置统计"""
        for t in self._teachers.values():
            t.total_calls = 0
            t.failed_calls = 0
            t.latency_ms = 0.0


class _TestAdapter:
    """快速测试适配器"""
    def __init__(self, model_name: str):
        self.model = model_name
        self._working_api = None

    def check(self) -> Tuple[bool, str]:
        for api in ["/api/chat", "/api/generate"]:
            try:
                if api == "/api/chat":
                    body = json.dumps({
                        "model": self.model,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": False,
                        "options": {"num_predict": 5}
                    }).encode()
                else:
                    body = json.dumps({
                        "model": self.model,
                        "prompt": "Hi",
                        "stream": False,
                        "options": {"num_predict": 5}
                    }).encode()

                req = urllib.request.Request(
                    f"{OLLAMA_URL}{api}",
                    data=body,
                    headers={"Content-Type": "application/json"}
                )
                r = urllib.request.urlopen(req, timeout=5)
                data = json.loads(r.read())
                resp = data.get("response") or data.get("message", {}).get("content", "")
                if resp:
                    return True, api
            except Exception:
                continue
        return False, "none"


# ── 全局单例 ─────────────────────────────────────────────────
_manager: Optional[MultiTeacherManager] = None


def get_multi_teacher_manager() -> MultiTeacherManager:
    """获取多教师管理器单例"""
    global _manager
    if _manager is None:
        _manager = MultiTeacherManager()
    return _manager
