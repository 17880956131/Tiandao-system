# -*- coding: utf-8 -*-
"""LlamaCpp 引擎适配器（主进程侧 client）— P499.10 / 活性链接入

活路径（被真实消费的 standard_language_inference 能力）：
    dashboard_helpers(L8 兜底) → engine_router.think()
      → 本引擎.think()/standard_language_inference()
      → 子进程 scripts/llama_inference_worker.py（Llama() 唯一宿主）
      → GGUF 真实生成

[P608 native-gate] 主进程**绝不** import llama_cpp / 绝不实例化 Llama()：
  本模块顶层只依赖 model_engine_base；llama_cpp 只出现在 worker 子进程内。
[P560/P610] 推理走独立子进程（stdio JSON-RPC），worker 崩溃只死自己，主进程降级不崩。
[P363] 后端/权重路径/设备/量化全走 ``standard_inference.yaml``（配置路由），代码零硬编码。
[训练冻结] GGUF 是黑盒权重，不进统一计算图训练：is_trainable()=False，无可训练参数。
"""
from __future__ import annotations

import os
import sys
import json
import queue
import shutil
import logging
import subprocess
import threading
from typing import Any, Dict, Optional

from common.L4_0_engines.model_engine_base import ModelEngineBase

logger = logging.getLogger("llama_cpp_engine")


class LlamaCppEngine(ModelEngineBase):
    """GGUF 模型引擎（主进程侧薄 client；重活在 worker 子进程）。"""

    # 该引擎对外提供的能力键（zero-match → 新建，被 engine_router/注册表消费）
    PROVIDES = ("standard_language_inference",)

    def __init__(self):
        self._cfg: Dict[str, Any] = {}
        self._model_path: str = ""
        self._backend: str = "llama.cpp"
        self._proc: Optional[subprocess.Popen] = None
        self._worker_pid: Optional[int] = None
        self._worker_ready = False
        self._lock = threading.Lock()
        self._resp_q: "queue.Queue[str]" = queue.Queue(maxsize=64)
        self._reader_started = False

    # ── ModelEngineBase 契约 ──

    def load(self, config: Dict[str, Any]) -> bool:
        """校验配置 + 权重文件存在即视为可加载；**不**在主进程实例化/拉起 worker。

        worker 懒启动（首次 standard_language_inference 时），保持 router 初始化轻量。
        """
        # P363：配置路由读 standard_inference.yaml 为单点真源，入参 config 仅作覆盖
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            base = load_yaml_config("standard_inference", required=False) or {}
        except Exception as e:  # noqa: BLE001
            logger.warning("standard_inference 配置读取失败: %s", e)
            base = {}
        merged: Dict[str, Any] = dict(base)
        if config:
            merged.update({k: v for k, v in config.items() if v is not None})
        self._cfg = merged

        self._backend = str(merged.get("backend", "llama.cpp"))
        self._model_path = str(merged.get("model_path", ""))
        if not self._model_path:
            logger.warning("standard_inference.model_path 为空")
            return False

        # 仅做文件存在性校验（主进程允许的轻量 stat），不碰 llama_cpp
        try:
            from common.L5_0_core.path_canon import path_canon
            abs_model = str(path_canon.canonicalize(self._model_path))
        except Exception as e:  # noqa: BLE001
            logger.warning("load 执行失败: %s", e)
            abs_model = self._model_path
        if not os.path.isabs(abs_model):
            abs_model = os.path.join(self._project_root(), abs_model.replace("/", os.sep))
        if not os.path.exists(abs_model):
            logger.warning("GGUF 权重不存在: %s", abs_model)
            return False
        logger.info("llama_cpp 引擎配置就绪（worker 待首请求拉起）: %s", abs_model)
        return True

    def unload(self) -> None:
        """杀掉 worker 子进程（防孤儿），主进程无 Llama 可释放。

        [A3] 目标对准 worker 真 pid（ping 自报），而非 Popen 的 shim pid：
          1) 先关 stdin（EOF 兜底路径）→ worker 自然退出；
          2) kill shim 进程对象；
          3) best-effort os.kill 真 worker pid（与 shim 不同时），防 shim re-exec 后残留。
        """
        real_pid = self._worker_pid
        try:
            if self._proc and self._proc.stdin:
                self._proc.stdin.close()  # EOF → worker 自行退出
        except Exception as e:  # noqa: BLE001
            logger.warning("unload 执行失败: %s", e)
        try:
            if self._proc and self._proc.poll() is None:
                self._proc.kill()
        except Exception as e:  # noqa: BLE001
            logger.warning("unload 执行失败: %s", e)
        # 真 worker pid 与 shim 不同时，补杀（best-effort，已退出则忽略）
        try:
            shim_pid = self._proc.pid if self._proc else None
            if real_pid and real_pid != shim_pid:
                os.kill(real_pid, 9)
        except Exception as e:  # noqa: BLE001
            logger.warning("unload 执行失败: %s", e)
        self._proc = None
        self._worker_pid = None
        self._worker_ready = False

    def think(self, text: str, context: Optional[Dict] = None) -> str:
        """统一推理接口 → 委托 standard_language_inference。"""
        return self.standard_language_inference(text, context)

    # ── 标准语言推理能力（被消费的活路径）──

    def standard_language_inference(self, text: str,
                                    context: Optional[Dict] = None) -> str:
        """短对话真实推理：主进程 client → worker 子进程 → GGUF 生成。

        [P836 性格-语气-音色三层链路] 当 personality.enabled=true 时，
        用 personality_prompt_assembler 把五维向量动态拼到 system_prompt 后面；
        默认 false（零回归）完全走原静态 system_prompt。context.system 显式传入时
        尊重调用方覆盖，不强行拼装。
        """
        context = context or {}
        try:
            if not self._ensure_worker():
                logger.warning("llama worker 不可用，降级返回空")
                return ""
            # [P836] 解析 system 字符串：优先调用方显式传入 → 其次 personality 动态拼装
            #         → 最后兜底静态 system_prompt。kill switch 关时 assembler 原样返回。
            base_system = self._cfg.get("system_prompt", "")
            if "system" in context and context.get("system"):
                system_str = str(context["system"])
            else:
                system_str = self._resolve_personality_system(base_system, context)
            req = {
                "op": "generate",
                "text": text,
                "system": system_str,
                "max_tokens": context.get("max_tokens", self._cfg.get("max_tokens", 128)),
                "temperature": context.get("temperature", self._cfg.get("temperature", 0.7)),
            }
            timeout = float((self._cfg.get("worker") or {})
                            .get("generate_timeout_s", 120))
            resp = self._rpc(req, timeout=timeout)
            if resp.get("ok"):
                return str(resp.get("text", ""))
            logger.warning("llama worker 推理降级: %s",
                           resp.get("reason") or resp.get("error"))
            return ""
        except Exception as e:  # noqa: BLE001
            logger.warning("standard_language_inference 失败: %s", e)
            return ""

    # ── 训练冻结（黑盒 GGUF 不进统一计算图）──

    def is_trainable(self) -> bool:
        """黑盒 GGUF 权重不可训练：不进 WholeBrainTrainingEngine 统一计算图。"""
        return False

    def get_trainable_params(self):
        """无可训练参数（与 is_trainable=False 等价语义）。"""
        return []

    # ── 状态 ──

    def get_state(self) -> Dict[str, Any]:
        return {
            "loaded": self._worker_ready,
            "backend": self._backend,
            "provides": list(self.PROVIDES),
            "model_path": self._model_path,
            "is_trainable": self.is_trainable(),
            "worker_pid": self._worker_pid,
            "main_pid": os.getpid(),
        }

    # ── [P836] 性格→动态 system_prompt ──

    def _resolve_personality_system(self, base_system: str,
                                     context: Optional[Dict] = None) -> str:
        """[P836] 把 personality 五维拼到 base_system 后面。

        - personality.enabled=false（默认）→ 原样返回 base_system（零回归）。
        - context 可传入 emotion_label（字符串），仅当 personality.emotion_modulation=true
          时才追加情绪语句；生产路径（dashboard_helpers._p831_llama_think）不传，
          即情绪调制默认关闭。
        - 任何异常都降级为 base_system，绝不让 prompt 拼装失败影响生成。
        """
        try:
            from common.L4_0_engines.personality_prompt_assembler import (
                assemble_system_prompt,
                load_personality_config,
            )
            pcfg = load_personality_config()
            if not pcfg or not pcfg.get("enabled", False):
                return base_system
            emotion_label = None
            if context:
                emotion_label = context.get("emotion_label")
            return assemble_system_prompt(base_system, pcfg, emotion_label)
        except Exception as e:  # noqa: BLE001
            logger.debug("personality prompt 拼装降级: %s", e)
            return base_system

    # ── worker 子进程管理（主进程零 Llama）──

    @staticmethod
    def _project_root() -> str:
        """项目根 = 本模块文件（src/common/L4_0_engines/）向上 4 层。"""
        here = os.path.abspath(__file__)
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(here))))

    def _worker_script(self) -> str:
        """worker 脚本绝对路径（canonicalize 返回相对路径，必须拼到项目根，否则 Popen 找不到）。"""
        rel = str((self._cfg.get("worker") or {}).get(
            "script", "scripts/llama_inference_worker.py"))
        try:
            from common.L5_0_core.path_canon import path_canon
            rel = str(path_canon.canonicalize(rel))
        except Exception as e:  # noqa: BLE001
            logger.warning("_worker_script 执行失败: %s", e)
        if not os.path.isabs(rel):
            rel = os.path.join(self._project_root(), rel.replace("/", os.sep))
        return rel

    def _ensure_worker(self) -> bool:
        """懒拉起 worker 子进程 + 握手。仅在此处 spawn；主进程仍不碰 llama_cpp。"""
        if self._worker_ready and self._proc and self._proc.poll() is None:
            return True
        with self._lock:
            if self._worker_ready and self._proc and self._proc.poll() is None:
                return True
            if self._proc and self._proc.poll() is None:
                self._proc.kill()
            script = self._worker_script()
            if not os.path.exists(script):
                logger.warning("llama worker 脚本不存在: %s", script)
                return False
            root = self._project_root()
            env = dict(os.environ)
            env["TIANDAO_WORKER_ROLE"] = str(
                (self._cfg.get("worker") or {}).get("role_value", "inference_llama"))
            env["TIANDAO_WORKER_PAYLOAD_LIMIT_KB"] = "512"
            # [P1035 2026-11-15] worker 解释器可配：缺省继承 sys.executable（原行为零回归）。
            # 背景：主进程跑系统 Python 3.10（llama_cpp 0.3.20），该版本实测无法加载
            # Qwen3.5-0.8B（Failed to load model from file）；.venv 为 0.3.36 可加载。
            # 配置 worker.python_exe 指向另一套解释器即可，不改代码路径。
            _py = str((self._cfg.get("worker") or {}).get("python_exe") or "").strip()
            if _py:
                if not os.path.isabs(_py):
                    _py = os.path.join(root, _py.replace("/", os.sep))
                if os.path.exists(_py):
                    logger.info("llama worker 使用配置解释器: %s", _py)
                else:
                    logger.warning("worker python_exe 不存在(%s)，回退 sys.executable", _py)
                    _py = sys.executable
            else:
                _py = sys.executable
            self._proc = subprocess.Popen(
                [_py, script],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8",
                env=env, cwd=root,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            self._worker_pid = self._proc.pid
            self._resp_q = queue.Queue(maxsize=64)
            self._start_reader()
            self._start_stderr_forwarder()
            # 握手（worker 内冷加载 397MB GGUF）
            hs_timeout = float((self._cfg.get("worker") or {})
                               .get("handshake_timeout_s", 120))
            try:
                resp = self._rpc({"op": "ping"}, timeout=hs_timeout)
            except Exception as e:  # noqa: BLE001
                logger.warning("llama worker 握手失败: %s", e)
                return False
            self._worker_ready = bool(resp.get("ok")) and bool(resp.get("model_loaded"))
            # [A3] 以 worker ping 自报的真实 getpid 为权威 worker pid。
            # uv venv 的 Windows python.exe 是 re-exec launcher shim，Popen.pid 比真宿主高一跳。
            real_pid = resp.get("pid")
            if real_pid:
                self._worker_pid = real_pid
            logger.info("llama worker pid=%s(shim=%s) ready=%s model_loaded=%s main_pid=%s",
                        self._worker_pid, self._proc.pid if self._proc else None,
                        self._worker_ready, resp.get("model_loaded"), os.getpid())
            return self._worker_ready

    def _start_reader(self) -> None:
        if self._reader_started:
            return
        self._reader_started = True
        proc = self._proc

        def _read():
            try:
                assert proc and proc.stdout
                for line in proc.stdout:
                    try:
                        self._resp_q.put_nowait(line.rstrip("\n"))
                    except queue.Full as e:
                        logger.warning("_read 执行失败: %s", e)
            except Exception as e:  # noqa: BLE001
                logger.warning("_read 执行失败: %s", e)
            finally:
                try:
                    self._resp_q.put_nowait("")
                except Exception as e:  # noqa: BLE001
                    logger.warning("_read 执行失败: %s", e)

        threading.Thread(target=_read, daemon=True).start()

    def _start_stderr_forwarder(self) -> None:
        """worker stderr 结构化日志转发进主进程 logger（P610 取证惯例，不污染 stdout RPC 流）。"""
        proc = self._proc

        def _fwd():
            try:
                assert proc and proc.stderr
                for line in proc.stderr:
                    logger.warning("[LLAMA-WORKER] %s", line.rstrip("\n"))
            except Exception as e:  # noqa: BLE001
                logger.warning("_fwd 执行失败: %s", e)

        threading.Thread(target=_fwd, daemon=True).start()

    def _rpc(self, req: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
        """同步发一行 / 读一行（本引擎自己的 worker，非 P610 视觉异步链）。"""
        assert self._proc is not None and self._proc.stdin is not None
        payload = json.dumps(req, ensure_ascii=False)
        if len(payload.encode("utf-8")) > 512 * 1024:
            raise RuntimeError("payload_exceeded")
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()
        try:
            line = self._resp_q.get(timeout=timeout)
        except queue.Empty as e:
            logger.warning("_rpc 执行失败: %s", e)
            raise RuntimeError("llama worker rpc_timeout %.0fs" % timeout)
        if not line:
            raise RuntimeError("llama worker stdin EOF")
        resp = json.loads(line)
        if resp.get("error") and not resp.get("ok"):
            raise RuntimeError(str(resp["error"]))
        return resp


__all__ = ["LlamaCppEngine"]
