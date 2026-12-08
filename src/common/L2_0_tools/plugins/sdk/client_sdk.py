"""
TiandaoClientSDK — 子项目轻量客户端 SDK

零模型依赖设计:
  子项目只依赖 requests 库，不需要安装 PyTorch/OpenCV/ultralytics/numpy 等任何模型依赖。
  所有 AI 能力通过 HTTP/JSON 调用主项目服务器的 API 端点。

架构:
  ┌──────────────────────┐
  │  子项目 (客户端终端)   │
  │  tiandao_client.py   │  ← 仅需 requests
  │  pip install requests │
  └──────────┬───────────┘
             │ HTTP POST/GET
             ▼
  ┌──────────────────────┐
  │  主项目 (服务器)       │
  │  api_service.py:5000  │
  │  + PyTorch + YOLO     │
  │  + 认知矩阵 + KG       │
  └──────────────────────┘

用法:
  from tiandao_client import WholeBrainClient

  client = WholeBrainClient("http://192.168.1.100:5000")  # 主项目地址
  client.health()           # → {"status":"ok","version":"8.1.1"}
  result = client.perceive("画面中有哪些物体", "实时感知")
  print(result["concepts"]) # → ["person", "chair", "laptop"]

部署到子项目:
  pip install requests
  cp tiandao_client.py subproject/tools/
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import json
import time
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get


import logging
_logger = logging.getLogger(__name__)
class WholeBrainClient(ToolBase):
    """天道系统子项目客户端 — 连接主项目服务器的所有 API 窗口

    每个方法对应一个 API 端点，自动处理 JSON 序列化和错误。

    Args:
        base_url: 主项目服务器地址，例如 "http://192.168.1.100:5000"
        timeout: 请求超时秒数
        auto_reconnect: 是否在连接失败时自动重试
    """

    def __init__(self, base_url: str = None,
                 timeout: float = 30, auto_reconnect: bool = True):
        if base_url is None:
            base_url = str(config_get('client_api', 'base_url', default='http://localhost:5000'))
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.auto_reconnect = auto_reconnect
        self._session = None
        self._connected_at: Optional[float] = None

    @property
    def _sess(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
            self._session.headers.update({
                "Content-Type": "application/json",
                "User-Agent": "WholeBrainClient/1.9.1",
            })
        return self._session

    def _url(self, path: str) -> str:
        return "%s%s" % (self.base_url, path)

    def _get(self, path: str, **kwargs) -> Dict[str, Any]:
        try:
            r = self._sess.get(
                self._url(path), timeout=kwargs.pop("timeout", self.timeout), **kwargs)
            if r.status_code == 200:
                ct = r.headers.get("Content-Type", "")
                if "application/json" in ct:
                    return r.json()
                return {"raw": r.text}
            return {"error": "HTTP %d" % r.status_code, "detail": r.text[:200]}
        except Exception as e:
            if self.auto_reconnect:
                time.sleep(0.5)
                try:
                    return self._get(path, timeout=self.timeout * 2, **kwargs)
                except Exception as e:
                    _logger.debug("_get 操作失败: %s", e)
            return {"error": str(e)}

    def _post(self, path: str, data: dict = None, **kwargs) -> Dict[str, Any]:
        try:
            body = json.dumps(data or {})
            r = self._sess.post(
                self._url(path), data=body,
                timeout=kwargs.pop("timeout", self.timeout), **kwargs)
            if r.status_code == 200:
                return r.json()
            return {"error": "HTTP %d" % r.status_code, "detail": r.text[:200]}
        except Exception as e:
            return {"error": str(e)}

    # ═══════════════════════════════════════════════════════════
    # 核心端点
    # ═══════════════════════════════════════════════════════════

    def health(self) -> Dict[str, Any]:
        """健康检查 — 确认主项目是否在线"""
        return self._get("/health")

    def is_online(self) -> bool:
        r = self.health()
        if r.get("status") == "ok":
            self._connected_at = time.time()
            return True
        return False

    def system_info(self) -> Dict[str, Any]:
        """系统信息 — 版本/模式/模块状态"""
        return self._get("/system/info")

    def version(self) -> str:
        info = self.system_info()
        return info.get("version", "unknown")

    # ═══════════════════════════════════════════════════════════
    # 感知 (Perception) — 子项目的"眼睛"
    # ═══════════════════════════════════════════════════════════

    def perceive(self, query: str = "", concept: str = "",
                  image_path: str = None, image_b64: str = None
                  ) -> Dict[str, Any]:
        """单轮感知循环 — 摄像头拍照→YOLO检测→认知矩阵→规划

        Args:
            query: 告知系统关注什么，如 "画面中有哪些物体"
            concept: 概念种子，帮助系统理解上下文
            image_path: 要分析的图片文件路径 (JPEG/PNG)
            image_b64: 图片的 base64 编码 (与 image_path 二选一)

        Returns:
            {"success": True, "status": "success", "tick": 42,
             "concepts": ["person","chair"], "verification_score": 1.0,
             "action": "我看到: person、chair。", "elapsed_ms": 523}
        """
        import base64
        body = {"query": query, "concept": concept}
        if image_path:
            with open(image_path, "rb") as f:
                body["image_b64"] = base64.b64encode(f.read()).decode()
        elif image_b64:
            body["image_b64"] = image_b64
        return self._post("/perceive", body)

    def perceive_status(self) -> Dict[str, Any]:
        """感知循环运行状态 — tick数/认知能量/历史轮次"""
        return self._get("/perceive/status")

    def perceive_live(self, rounds: int = 3, query: str = ""
                       ) -> List[Dict[str, Any]]:
        """连续多轮感知 — 摄像头→N轮循环→返回所有结果

        Args:
            rounds: 运行轮数 (1-10)
            query: 每轮的查询文本

        Returns:
            [{"round":1,"concepts":["person"]}, ...]
        """
        results = []
        for i in range(min(rounds, 10)):
            r = self.perceive(
                query=query or "第%d轮观察" % (i + 1),
                concept="实时感知")
            results.append(r)
            if not r.get("success"):
                break
        return results

    # ═══════════════════════════════════════════════════════════
    # 摄像头窗口 — 实时画面 + 检测
    # ═══════════════════════════════════════════════════════════

    def camera_stream_url(self) -> str:
        """获取 MJPEG 流地址 — 可直接嵌入 <img src="...">"""
        return "%s/camera/stream" % self.base_url

    def camera_status(self) -> Dict[str, Any]:
        """摄像头连接状态 — 已连接/YOLO加载/最近检测"""
        return self._get("/camera/status")

    def camera_capture(self) -> Dict[str, Any]:
        """拍照检测 — 当前帧 + YOLO标注 + base64图像

        Returns:
            {"success": True,
             "image_b64": "...",  # JPEG base64 可直接 <img src="data:image/jpeg;base64,...">
             "detections": [{"class":"person","confidence":0.88,"bbox":[314,233,376,402]}],
             "perception": {"status":"success","verify_score":1.0}}
        """
        return self._get("/camera/capture")

    def camera_capture_image(self) -> Optional[str]:
        """仅获取图像 base64 — 快捷方法"""
        r = self.camera_capture()
        if r.get("success"):
            return r.get("image_b64")
        return None

    # ═══════════════════════════════════════════════════════════
    # 学习窗口 — 子项目的"记忆"
    # ═══════════════════════════════════════════════════════════

    def learn(self, concept: str, feedback: str = "",
               outcome: str = "success") -> Dict[str, Any]:
        """手动学习 — 输入概念+反馈→权重更新

        Args:
            concept: 要学习的概念
            feedback: 反馈文本，描述这次学习的上下文
            outcome: "success" | "failed" | "partial"

        Returns:
            {"success": True, "message": "概念已纳入学习队列"}
        """
        return self._post("/learn", {
            "concept": concept,
            "feedback": feedback,
            "outcome": outcome,
        })

    def kg_pending(self) -> Dict[str, Any]:
        """KG待确认事实列表 — 需要人工确认的知识"""
        return self._get("/learn/kg/pending")

    def kg_confirm(self, entity: str, attribute: str,
                    value: str = None) -> Dict[str, Any]:
        """人工确认KG候选事实"""
        return self._post("/learn/kg/confirm", {
            "entity": entity,
            "attribute": attribute,
            "value": value,
        })

    def learn_export(self) -> Dict[str, Any]:
        """导出知识库 — KG事实+权重快照+经验统计（需认证）"""
        return self._get("/learn/export")

    # ═══════════════════════════════════════════════════════════
    # 管道诊断 — 子项目的"体检"
    # ═══════════════════════════════════════════════════════════

    def pipeline_status(self) -> Dict[str, Any]:
        """管道状态 — YOLO/认知矩阵/权重文件统计"""
        return self._get("/pipeline/status")

    def pipeline_diagnose(self, concept: str = "客户端诊断"
                           ) -> Dict[str, Any]:
        """深度诊断 + 强制学习 — 全链路逐阶段报告"""
        return self._get("/pipeline/diagnose")

    # ═══════════════════════════════════════════════════════════
    # 高级组合 — 子项目常用模式
    # ═══════════════════════════════════════════════════════════

    def see_and_learn(self, query: str, concept: str,
                       auto_confirm: bool = True) -> Dict[str, Any]:
        """感知+学习 一体的快捷方法

        1. 运行感知循环获取检测结果
        2. 将检测到的概念自动送入学习队列
        3. (可选) 自动确认高置信度候选事实

        Returns:
            {"perceive": {...}, "learn": {...}, "kg_pending": [...]}
        """
        result = {}

        pr = self.perceive(query, concept)
        result["perceive"] = pr

        if pr.get("success") and pr.get("concepts"):
            for c in pr["concepts"][:3]:
                lr = self.learn(
                    concept=c,
                    feedback="感知检测: query='%s'" % query[:30],
                    outcome=pr.get("status", "success"))
                result.setdefault("learn", []).append(lr)

        if auto_confirm:
            pending = self.kg_pending()
            result["kg_pending"] = pending
            for item in pending.get("pending", [])[:3]:
                if item.get("confidence", 0) >= 0.8:
                    self.kg_confirm(
                        item["entity"], item["attribute"])

        return result

    def health_report(self) -> str:
        """生成可打印的健康报告"""
        try:
            h = self.health()
            ps = self.pipeline_status()
            si = self.system_info()

            lines = [
                "=" * 50,
                "  天道系统 客户端健康报告",
                "=" * 50,
                "  服务器: %s" % self.base_url,
                "  状态:   %s" % (
                    "在线" if h.get("status") == "ok" else "不可达"),
                "  版本:   %s" % si.get("version", "?"),
                "  模式:   %s" % si.get("mode", "?"),
                "  YOLO:   %s" % (
                    "已加载" if ps.get("yolo_loaded")
                    else "未加载"),
                "  认知能量: %.1f" % ps.get("cognitive_energy", 0),
                "  循环计数: %d" % ps.get("tick", 0),
                "  权重文件: %d" % ps.get("weight_file_count", 0),
                "=" * 50,
            ]
            return "\n".join(lines)
        except Exception as e:
            return "健康报告生成失败: %s" % str(e)

    def close(self):
        if self._session:
            self._session.close()
            self._session = None


__all__ = ["WholeBrainClient"]

TiandaoClient = WholeBrainClient  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainClient）
