# -*- coding: utf-8 -*-
"""
模型驱动执行编排器（ModelDrivenActuator）— 模型是操作主体

愿景落地（用户拍板"完整闭环"）：系统扫描硬件 → **模型自己编写驱动适配** →
沙箱验证 → 门控 → 写入配置加入使用。人的角色退居门控/审计。

闭环：
  ① 扫描：枚举串口 + 摄像头 + SmartActuator 状态 → 硬件报告
  ② 生成：模型（本地 ollama qwen，L12 零流量）按专门 system_prompt
          生成驱动适配（结构化：port / baudrate / cmd_templates）
  ③ 解析：健壮提取模型输出中的 JSON 片段（qwen 输出可能带杂讯）
  ④ 验证：沙箱级门控——端口白名单 / 模板安全字符 / 模板可格式化 /
          mock 串口冒烟（非任意代码执行；驱动适配=配置级薄适配）
  ⑤ 应用：通过 → 写 actuator_backend.yaml（合并模板+端口，enabled=true，
          audit 记录来源/时间/回滚快照）；失败 → 返回原因不写配置
  ⑥ 使用：SmartActuatorBackend.load_config 加载接管（同一 write_actuator 接口）

诚实边界：
  - 模型生成的是"配置+命令模板"（薄适配），协议栈仍用现成组件（pyserial）
  - 当前操作主体=qwen2.5 代跑验证链路（external_soul 或 ollama 直连）；
    全脑主模型长大后热替换接管（BaseReasoner 两轨方法论）
  - 门控白名单可配置（configs/model/cognitive/model_driven_actuator.yaml）

硬约束：配置驱动 / L8（ollama 不可达、输出垃圾、验证失败→如实降级不 crash）/
默认关零回归 / L12（本地 ollama 零网络）/ 审计可回滚。
"""

import json
import logging
import os
import re
import shutil
import time
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# 验证白名单（沙箱级门控，可被配置覆盖）
PORT_PATTERNS = [r"^COM\d+$", r"^/dev/tty[A-Za-z0-9_\-]+$"]
# 模板允许字符：字母/数字/空格/标点/格式符 {v:...f}/换行（防任意注入）
TEMPLATE_SAFE_RE = re.compile(r"^[A-Za-z0-9 {}.v:<>%_\-\\n\\r\\t]+$")
ALLOWED_ACTUATORS = ("left_wheel", "right_wheel", "pan", "tilt")

DEFAULT_SYSTEM_PROMPT = (
    "你是天道系统的硬件驱动适配工程师。根据扫描到的硬件报告，生成串口执行器"
    "驱动适配配置。只输出 JSON，不要任何解释文字。JSON 格式："
    '{"port": "COM3", "baudrate": 115200, "cmd_templates": '
    '{"left_wheel": "L{v:.2f}\\n", "right_wheel": "R{v:.2f}\\n", '
    '"pan": "P{v:.2f}\\n", "tilt": "T{v:.2f}\\n"}}。'
    "port 用扫描报告中存在的串口；cmd_templates 的键必须是 "
    "left_wheel/right_wheel/pan/tilt，值必须是含 {v:.2f} 的简单命令模板。"
)


def _check_ollama_alive() -> bool:
    """探测 ollama（L8：不可达返回 False）"""
    try:
        from common.L2_0_tools.training.teaching.ollama_verify import check_ollama_alive
        return bool(check_ollama_alive())
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_check_ollama_alive 执行失败: %s", e)
        return False


def _call_ollama(prompt: str, model: str, system_prompt: str,
                 temperature: float, max_tokens: int) -> Optional[str]:
    """直连 ollama 生成（复用组件模式；L8：失败返回 None）"""
    try:
        body = json.dumps({
            "model": model,
            "prompt": f"{system_prompt}\n{prompt}",
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }).encode()
        req = urllib.request.Request(OLLAMA_URL + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            result = json.loads(r.read())
        return str(result.get("response", "") or "").strip()
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("ollama 生成失败: %s", e)
        return None


def _extract_json(text: str) -> Optional[dict]:
    """健壮解析模型输出中的 JSON 片段（qwen 可能带杂讯/围栏）"""
    if not text:
        return None
    # 去 markdown 围栏
    t = re.sub(r"```(?:json)?", "", text).strip()
    # 尝试直接解析
    for m in re.finditer(r"\{[^{}]*\}", t):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError) as e:
            logger.warning("_extract_json 执行失败: %s", e)
            continue
    # 全量解析兜底
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except (ValueError, TypeError) as e:
        logger.warning("_extract_json 执行失败: %s", e)
    return None


class ModelDrivenActuator:
    """模型驱动执行编排器 — 扫描→模型生成→沙箱验证→门控→写配置→使用"""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self._enabled = False
        self._ollama_model = "qwen2.5:latest"
        self._temperature = 0.1
        self._max_tokens = 256
        self._system_prompt = DEFAULT_SYSTEM_PROMPT
        self._port_patterns = list(PORT_PATTERNS)
        self._allowed_actuators = list(ALLOWED_ACTUATORS)
        # 路由优先（config_router）→ 失败回退旧路径（L8 降级，不 crash）
        _ap = None
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            _ap = _get_cfg("actuator_backend", required=False)
        except Exception as e:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
            logger.debug("__init__ 执行失败: %s", e)
            _ap = None
        if not _ap:
            _ap = os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "..",
                "configs", "actuator_backend.yaml")
        self._actuator_yaml = os.path.abspath(_ap)

    # ── 配置驱动 ──

    def load_config(self, cfg: Optional[dict] = None) -> bool:
        try:
            if cfg is None and self.config_path and os.path.exists(self.config_path):
                import yaml
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = (yaml.safe_load(f) or {}).get("model_driven_actuator", {})
            cfg = cfg or {}
            self._enabled = bool(cfg.get("enabled", False))
            llm = cfg.get("ollama", {}) or {}
            self._ollama_model = str(llm.get("model", self._ollama_model))
            self._temperature = float(llm.get("temperature", 0.1))
            self._max_tokens = int(llm.get("max_tokens", 256))
            self._system_prompt = str(cfg.get("system_prompt", DEFAULT_SYSTEM_PROMPT))
            patterns = cfg.get("port_patterns")
            if isinstance(patterns, list) and patterns:
                self._port_patterns = [str(p) for p in patterns]
            acts = cfg.get("allowed_actuators")
            if isinstance(acts, list) and acts:
                self._allowed_actuators = [str(a) for a in acts]
            apath = cfg.get("actuator_yaml")
            if apath and os.path.isabs(apath):
                self._actuator_yaml = apath
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("model driven actuator 配置加载失败(默认关): %s", e)
            self._enabled = False
            return False

    # ── ① 硬件扫描 ──

    def scan_hardware(self) -> Dict[str, Any]:
        """扫描硬件（复用组件：SmartActuator 串口枚举 + 摄像头探测）"""
        report: Dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "serial_ports": [],
            "cameras": [],
            "sources": {},
        }
        try:
            from common.L0_0_adapters.hardware.backend.variants.smart_actuator import (
                SmartActuatorBackend)
            report["serial_ports"] = SmartActuatorBackend.detect_serial_ports()
            report["sources"]["serial"] = "pyserial"
        except Exception as e:  # noqa: BLE001 — L8
            report["sources"]["serial"] = f"error:{e}"
        try:
            import cv2
            cams = []
            for i in range(3):
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY)
                if cap.isOpened():
                    cams.append(i)
                    cap.release()
            report["cameras"] = cams
            report["sources"]["camera"] = "opencv"
        except Exception as e:  # noqa: BLE001 — L8
            report["sources"]["camera"] = f"error:{e}"
        return report

    # ── ② 模型生成 ──

    def generate_driver(self, scan_report: Dict[str, Any]) -> Optional[str]:
        """模型生成驱动适配（qwen 直连，L8 降级）"""
        if not _check_ollama_alive():
            logger.warning("[模型驱动] ollama 不可达，跳过生成")
            return None
        prompt = ("扫描到的硬件情况：\n" + json.dumps(scan_report, ensure_ascii=False)
                  + "\n请生成串口执行器驱动适配配置（JSON）。")
        return _call_ollama(prompt, self._ollama_model, self._system_prompt,
                            self._temperature, self._max_tokens)

    # ── ③ 解析 ──

    def parse_response(self, model_text: str) -> Dict[str, Any]:
        """解析模型输出 → 建议配置（port/baudrate/cmd_templates）"""
        result = {"ok": False, "error": None, "suggestion": None, "raw": (model_text or "")[:200]}
        obj = _extract_json(model_text)
        if obj is None:
            result["error"] = "模型输出无法解析为 JSON"
            return result
        suggestion: Dict[str, Any] = {}
        suggestion["port"] = str(obj.get("port", "") or "")
        try:
            suggestion["baudrate"] = int(obj.get("baudrate", 115200))
        except (TypeError, ValueError) as e:
            logger.warning("parse_response 执行失败: %s", e)
            suggestion["baudrate"] = 115200
        templates = obj.get("cmd_templates")
        if not isinstance(templates, dict):
            result["error"] = "缺少 cmd_templates"
            return result
        suggestion["cmd_templates"] = {str(k): str(v) for k, v in templates.items()}
        result["ok"] = True
        result["suggestion"] = suggestion
        return result

    # ── ④ 沙箱验证（门控） ──

    def validate(self, suggestion: Dict[str, Any]) -> Dict[str, Any]:
        """沙箱级验证：端口白名单 / 模板安全字符 / 可格式化 / mock 冒烟"""
        v = {"ok": False, "errors": []}
        port = suggestion.get("port", "")
        if not any(re.match(p, port) for p in self._port_patterns):
            v["errors"].append(f"端口非法: {port!r}（白名单 {self._port_patterns}）")
        templates = suggestion.get("cmd_templates", {})
        if not templates:
            v["errors"].append("cmd_templates 为空")
        for name, tmpl in templates.items():
            if name not in self._allowed_actuators:
                v["errors"].append(f"执行器名非法: {name!r}")
            if not TEMPLATE_SAFE_RE.match(str(tmpl)):
                v["errors"].append(f"模板含非法字符: {name}={tmpl!r}")
            else:
                try:
                    str(tmpl).format(v=0.5)  # 必须可格式化
                except (ValueError, KeyError) as e:
                    v["errors"].append(f"模板格式化失败: {name}={tmpl!r} ({e})")
        # mock 串口冒烟（不连真实设备，仅验证模板生成命令可发送）
        if not v["errors"]:
            try:
                for name, tmpl in templates.items():
                    cmd = str(tmpl).format(v=0.5)
                    if not isinstance(cmd, str) or len(cmd) > 64:
                        v["errors"].append(f"命令过长: {name}={cmd!r}")
            except Exception as e:  # noqa: BLE001
                v["errors"].append(f"冒烟失败: {e}")
        v["ok"] = not v["errors"]
        return v

    # ── ⑤ 门控 + 应用（写配置 + 回滚快照） ──

    def apply(self, suggestion: Dict[str, Any], audit_note: str = "model_generated") -> Dict[str, Any]:
        """验证通过 → 写入 actuator_backend.yaml（合并模板+端口，enabled=true，audit+快照）"""
        v = self.validate(suggestion)
        if not v["ok"]:
            return {"ok": False, "errors": v["errors"], "applied": False}
        try:
            import yaml
            if not os.path.exists(self._actuator_yaml):
                return {"ok": False, "errors": [f"actuator yaml 不存在: {self._actuator_yaml}"]}
            # 回滚快照
            bak = self._actuator_yaml + ".bak_model_driven"
            shutil.copy2(self._actuator_yaml, bak)
            with open(self._actuator_yaml, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            ab = cfg.setdefault("actuator_backend", {})
            ab["enabled"] = True
            ab["serial"] = ab.get("serial", {}) or {}
            ab["serial"]["port"] = suggestion["port"]
            ab["serial"]["baudrate"] = suggestion["baudrate"]
            tmpl = ab["serial"].get("cmd_templates", {}) or {}
            tmpl.update(suggestion["cmd_templates"])
            ab["serial"]["cmd_templates"] = tmpl
            ab["_audit"] = {
                "source": audit_note,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "rollback": bak,
                "port": suggestion["port"],
            }
            with open(self._actuator_yaml, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
            return {"ok": True, "applied": True, "rollback": bak,
                    "port": suggestion["port"]}
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "errors": [f"写配置失败: {e}"], "applied": False}

    # ── ⑥ 加入使用（SmartActuatorBackend 加载） ──

    def use(self) -> Dict[str, Any]:
        """加载新配置到 SmartActuatorBackend（同一 write_actuator 接口接管）"""
        try:
            from common.L0_0_adapters.hardware.backend.variants.smart_actuator import (
                SmartActuatorBackend)
            backend = SmartActuatorBackend(device_id="model_driven")
            backend.load_config({"enabled": True, "serial": {
                "port": "", "baudrate": 115200}})
            # 从 yaml 重新加载真实配置
            if os.path.exists(self._actuator_yaml):
                import yaml
                with open(self._actuator_yaml, "r", encoding="utf-8") as f:
                    cfg = (yaml.safe_load(f) or {}).get("actuator_backend", {})
                backend.load_config(cfg)
            backend.connect()
            return {"ok": True, "mode": backend.get_activation_report().get("mode"),
                    "reason": backend.get_activation_report().get("reason")}
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "errors": [f"加载失败: {e}"]}

    # ── 完整闭环 ──

    def run(self, apply_to_yaml: bool = False) -> Dict[str, Any]:
        """完整闭环：扫描→生成→解析→验证→（可选）应用→使用

        apply_to_yaml=False 时只做扫描+生成+验证（预演，不写配置）。
        """
        out: Dict[str, Any] = {"ok": False, "stages": {}}
        if not self._enabled:
            out["stages"]["enabled"] = "disabled"
            return out
        scan = self.scan_hardware()
        out["stages"]["scan"] = scan
        text = self.generate_driver(scan)
        if text is None:
            out["stages"]["generate"] = {"ok": False, "error": "ollama 不可达/失败"}
            return out
        parsed = self.parse_response(text)
        out["stages"]["generate"] = parsed
        if not parsed["ok"]:
            return out
        verdict = self.validate(parsed["suggestion"])
        out["stages"]["validate"] = verdict
        if not verdict["ok"]:
            return out
        if apply_to_yaml:
            applied = self.apply(parsed["suggestion"])
            out["stages"]["apply"] = applied
            if applied["ok"]:
                out["stages"]["use"] = self.use()
                out["ok"] = True
        else:
            out["stages"]["preview"] = parsed["suggestion"]
            out["ok"] = True
        return out
