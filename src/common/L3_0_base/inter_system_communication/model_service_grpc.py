# -*- coding: utf-8 -*-
"""gRPC ModelService — 外部模型通讯服务（P442 §3.8）

定位：在现有系统间通讯体系之上补 gRPC 协议层，提供多模态模型调用服务：
  - ModelServiceServicer：gRPC 服务端（ModelCall/ModelInfo/ListModels/Health）
  - ModelServiceClient：gRPC 客户端桩（统一调用外部模型）
  - 复用 MDFPayload/MDCodec 做多模态负载序列化
  - 接入现有 ServiceRegistry（能力注册）与 ModelEndpointRegistry（端点路由）

约束：手写 gRPC servicer（零 protoc 编译）；grpcio 缺失时 L8 降级（模块级
标志 MDF_GRPC_AVAILABLE=False，调用方走原降级链，不 crash）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import json

# L8 降级：grpcio 缺失时不导入失败，置标志供调用方判断
try:
    import grpc
    MDF_GRPC_AVAILABLE = True
except Exception:  # noqa: BLE001 — grpcio 未安装时降级
    grpc = None  # type: ignore
    MDF_GRPC_AVAILABLE = False

from .mdf import MDFPayload, MDCodec

logger = logging.getLogger("ModelService")

_DEFAULT_PORT = 50051


class ModelServiceServicer:
    """gRPC ModelService 服务端（手写，零 protoc）

    提供统一模型调用接口（通用 bytes 负载 + JSON 元数据），
    负载内容用 MDF 格式，实现"特征格式解耦"。
    """

    def __init__(self, registry=None, endpoint_registry=None, model_fn=None):
        """model_fn: callable(MDFPayload) -> MDFPayload，实际模型调用处理器"""
        self.registry = registry          # ServiceRegistry（可选）
        self.endpoint_registry = endpoint_registry  # ModelEndpointRegistry（可选）
        self.model_fn = model_fn          # 模型处理回调
        self._models: Dict[str, Dict[str, Any]] = {}
        self._calls = {"total": 0, "ok": 0, "fail": 0}

    def register_model(self, model_id: str, meta: Optional[Dict[str, Any]] = None):
        """登记模型能力（含元信息，供 ListModels/Info）"""
        self._models[str(model_id)] = dict(meta or {})

    # ── gRPC 风格方法（供 grpc handler 绑定；本原型直接可调用）──
    def ModelCall(self, request: bytes, context=None) -> bytes:
        """统一模型调用：request 为 MDF JSON → 返回 MDF JSON"""
        self._calls["total"] += 1
        try:
            req = MDCodec.decode(json.loads(request.decode("utf-8")))
            if self.model_fn is not None:
                resp = self.model_fn(req)
            else:
                resp = MDFPayload(req.modality, f"echo:{req.tensor_ref}",
                                  {"served": True}, req.timestamp)
            self._calls["ok"] += 1
            return json.dumps(resp.to_dict()).encode("utf-8")
        except Exception as e:
            self._calls["fail"] += 1
            logger.warning("ModelService.ModelCall 失败: %s", str(e)[:100])
            err = MDFPayload("text", "", {"error": str(e)[:100]}, 0.0)
            return json.dumps(err.to_dict()).encode("utf-8")

    def ModelInfo(self, request: bytes, context=None) -> bytes:
        """查询模型信息"""
        try:
            mid = request.decode("utf-8")
            meta = self._models.get(mid, {})
            return json.dumps({"model_id": mid, "meta": meta}).encode("utf-8")
        except Exception as e:
            return json.dumps({"error": str(e)[:100]}).encode("utf-8")

    def ListModels(self, request: bytes, context=None) -> bytes:
        """列出可用模型"""
        return json.dumps({"models": list(self._models.keys())}).encode("utf-8")

    def Health(self, request: bytes, context=None) -> bytes:
        """健康检查"""
        return json.dumps({"ok": True, "calls": dict(self._calls)}).encode("utf-8")

    def register_to_server(self, server) -> bool:
        """绑定 servicer 到 gRPC server（通用 unary_unary，零 proto 编译）

        Args:
            server: grpc.Server 实例

        Returns:
            绑定成功返回 True；grpcio 不可用返回 False
        """
        if not MDF_GRPC_AVAILABLE or server is None:
            return False

        def _make_handler(kind):
            def handler(request, context):
                if kind == "ModelCall":
                    return self.ModelCall(request, context)
                if kind == "ModelInfo":
                    return self.ModelInfo(request, context)
                if kind == "ListModels":
                    return self.ListModels(request, context)
                return self.Health(request, context)
            return grpc.unary_unary_rpc_method_handler(handler)

        class _GenericHandler(grpc.GenericRpcHandler):
            """通用 RPC handler：绑定服务名与各方法"""
            service = "ModelService"
            def service(self, handler_call_details):
                method = handler_call_details.method.split("/")[-1]
                if method in ("ModelCall", "ModelInfo", "ListModels", "Health"):
                    return _make_handler(method)
                return None

        server.add_generic_rpc_handlers([_GenericHandler()])
        return True

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._calls)


class ModelServiceClient:
    """gRPC ModelService 客户端桩（零 protoc，直接调 servicer 或远端）

    统一调用入口：任意模态特征 → MDF → 服务端 → 返回 MDF。
    grpcio 不可用时降级为 None（调用方走原降级链）。
    """

    def __init__(self, channel=None, servicer=None):
        """channel: gRPC channel（远程）；servicer: 本地直调（本进程）"""
        self.channel = channel
        self.servicer = servicer
        self._calls = {"total": 0, "ok": 0, "fail": 0}

    def call(self, payload: MDFPayload) -> Optional[MDFPayload]:
        """调用模型服务（远程 gRPC 或本地直调）"""
        self._calls["total"] += 1
        try:
            data = json.dumps(payload.to_dict()).encode("utf-8")
            if self.servicer is not None:
                resp_bytes = self.servicer.ModelCall(data, None)
            elif self.channel is not None:
                # 简化远程调用：走通用 unary_unary（实际绑定需 proto/service 名）
                resp_bytes = self.channel.unary_unary(
                    "/ModelService/ModelCall")(data)
            else:
                raise ValueError("client 需 channel 或 servicer")
            resp = MDCodec.decode(json.loads(resp_bytes.decode("utf-8")))
            self._calls["ok"] += 1
            return resp
        except Exception as e:
            self._calls["fail"] += 1
            logger.warning("ModelServiceClient 调用失败: %s", str(e)[:100])
            return None

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._calls)


__all__ = ["ModelServiceServicer", "ModelServiceClient",
           "MDF_GRPC_AVAILABLE", "_DEFAULT_PORT"]
