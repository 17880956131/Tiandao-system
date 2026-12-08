# -*- coding: utf-8 -*-
"""MCP协议实现 - MCPPProtocol，支持工具注册和请求处理"""

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.protocol.mcp_types import (
    MCPRequest, MCPResponse, MCPToolDescription,
)
from typing import Dict, Any, List, Optional


class MCPPProtocol(BaseModule):
    """MCP协议处理器"""

    def __init__(self):
        self.tools: Dict[str, MCPToolDescription] = {}
        self.tool_handlers: Dict[str, callable] = {}
        self._initialize_default_tools()
        print("[MCPPProtocol] 协议初始化完成")

    def _initialize_default_tools(self):
        self.register_tool(MCPToolDescription(
            name="ping",
            description="健康检查工具",
        ))
        self.register_tool(MCPToolDescription(
            name="status",
            description="获取系统状态",
        ))
        self.register_tool(MCPToolDescription(
            name="execute",
            description="执行指定操作",
            parameters={
                'action': {'type': 'str', 'required': True, 'description': '要执行的操作'},
                'params': {'type': 'dict', 'required': False, 'description': '操作参数'},
            },
        ))
        self.register_tool(MCPToolDescription(
            name="query",
            description="查询信息",
            parameters={
                'query_type': {'type': 'str', 'required': True, 'description': '查询类型'},
                'filters': {'type': 'dict', 'required': False, 'description': '过滤条件'},
            },
        ))

    def register_tool(self, tool: MCPToolDescription):
        """注册工具"""
        self.tools[tool.name] = tool

    def register_handler(self, tool_name: str, handler: callable):
        """注册工具处理器"""
        self.tool_handlers[tool_name] = handler

    def handle_request(self, request: MCPRequest) -> MCPResponse:
        """处理MCP请求"""
        method = request.method

        if method == "ping":
            return MCPResponse(result={"status": "ok"}, request_id=request.request_id)

        if method == "status":
            return MCPResponse(result={
                "tools_registered": len(self.tools),
                "handlers_registered": len(self.tool_handlers),
                "available_tools": list(self.tools.keys()),
            }, request_id=request.request_id)

        if method == "tools/list":
            return MCPResponse(result=[
                {"name": t.name, "description": t.description,
                    "parameters": t.parameters}
                for t in self.tools.values()
            ], request_id=request.request_id)

        if method == "tools/call":
            tool_name = request.params.get('name', '')
            tool_params = request.params.get('arguments', {})

            if tool_name not in self.tools:
                return MCPResponse(
                    error=f"工具 '{tool_name}' 不存在",
                    request_id=request.request_id,
                )

            if tool_name in self.tool_handlers:
                try:
                    result = self.tool_handlers[tool_name](**tool_params)
                    return MCPResponse(result=result, request_id=request.request_id)
                except Exception as e:
                    return MCPResponse(
                        error=str(e),
                        request_id=request.request_id,
                    )

            return MCPResponse(
                error=f"工具 '{tool_name}' 没有注册处理器",
                request_id=request.request_id,
            )

        return MCPResponse(
            error=f"未知方法: {method}",
            request_id=request.request_id,
        )

    def get_tool_descriptions(self) -> List[Dict[str, Any]]:
        """获取所有工具描述"""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self.tools.values()
        ]
