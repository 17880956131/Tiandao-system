# -*- coding: utf-8 -*-
"""确定性推理桩 (StubReasoner) — 测试/离线兜底

不依赖任何模型, 用规则生成确定性响应。用途:
    - 单元测试(结果可预测)
    - 离线环境兜底(Ollama/主模型都不可用时)
    - 明确标注"这是桩", 不冒充智能
"""

from __future__ import annotations

from common.L3_0_base.base.reasoner.reasoner import (
    BaseReasoner, ReasonRequest, ReasonResponse,
)


class DegradedReasoner(BaseReasoner):
    """确定性兜底推理器（规范名；旧名 StubReasoner 为兼容别名）

    多场景兜底能力:

    多场景兜底能力:
      - 对话: 回显输入 + 明确标注 [stub]
      - 工具选择: 关键词匹配选择工具
      - 摘要: 截取前N字 + 长度统计
      - 分类: 关键词匹配分类
    """

    BACKEND_NAME = "stub"

    def __init__(self, mode: str = "echo"):
        super().__init__("stub_reasoner")
        self.mode = mode

    def reason(self, request: ReasonRequest) -> ReasonResponse:
        prompt = request.prompt or ""

        if request.tools:
            return self._reason_with_tools(request, prompt)

        if self.mode == "echo":
            return self._reason_echo(request, prompt)
        elif self.mode == "summary":
            return self._reason_summary(request, prompt)
        elif self.mode == "classify":
            return self._reason_classify(request, prompt)
        else:
            return self._reason_echo(request, prompt)

    def _reason_echo(self, request: ReasonRequest, prompt: str) -> ReasonResponse:
        """回显模式 — 明确标注这是桩"""
        prefix = f"[stub] 已接收 ({len(prompt)} 字符): "
        return ReasonResponse(
            text=prefix + prompt[:200],
            backend=self.BACKEND_NAME,
        )

    def _reason_summary(self, request: ReasonRequest, prompt: str) -> ReasonResponse:
        """摘要模式 — 截取前N字 + 统计"""
        lines = prompt.strip().split("\n")
        first_lines = lines[:5]
        summary_text = "\n".join(first_lines)
        stats = f"\n\n[stub 摘要] 共 {len(lines)} 行, {len(prompt)} 字符"
        return ReasonResponse(
            text=summary_text[:300] + stats,
            backend=self.BACKEND_NAME,
        )

    def _reason_classify(self, request: ReasonRequest, prompt: str) -> ReasonResponse:
        """分类模式 — 关键词匹配"""
        prompt_lower = prompt.lower()
        categories = {
            "技术": ["代码", "程序", "bug", "错误", "开发", "技术", "算法", "系统"],
            "业务": ["需求", "产品", "用户", "客户", "市场", "销售", "运营"],
            "管理": ["计划", "任务", "进度", "会议", "团队", "项目", "管理"],
            "其他": [],
        }
        best_cat = "其他"
        best_score = 0
        for cat, keywords in categories.items():
            score = sum(1 for kw in keywords if kw in prompt_lower)
            if score > best_score:
                best_score = score
                best_cat = cat
        return ReasonResponse(
            text=f"[stub 分类] 类别: {best_cat}, 匹配关键词数: {best_score}",
            backend=self.BACKEND_NAME,
            usage={"category": best_cat, "score": best_score},
        )

    def _reason_with_tools(self, request: ReasonRequest, prompt: str) -> ReasonResponse:
        """带工具的推理 — 关键词匹配选择工具"""
        prompt_lower = prompt.lower()
        tool_keywords = {
            "read_file": ["读取", "读文件", "打开文件", "查看文件", "read", "file content"],
            "write_file": ["写入", "写文件", "保存文件", "创建文件", "write", "save"],
            "execute_code": ["执行", "运行", "代码", "计算", "execute", "run", "code", "python"],
            "list_files": ["列出", "目录", "文件列表", "list", "dir", "ls"],
            "search_knowledge": ["搜索", "知识", "查询", "search", "knowledge", "find"],
        }

        best_tool = None
        best_score = 0
        for tool in request.tools:
            name = tool.get("name", "")
            keywords = tool_keywords.get(name, [])
            score = sum(1 for kw in keywords if kw.lower() in prompt_lower)
            if score > best_score:
                best_score = score
                best_tool = tool

        if best_tool and best_score > 0:
            return ReasonResponse(
                text=f"[stub] 选择工具: {best_tool.get('name', '?')}",
                tool_calls=[{"name": best_tool["name"], "arguments": {}}],
                backend=self.BACKEND_NAME,
            )

        first = request.tools[0]
        name = (first.get("name") if isinstance(first, dict) else None) or "noop"
        return ReasonResponse(
            text=f"[stub] 默认工具: {name}",
            tool_calls=[{"name": name, "arguments": {"query": prompt[:80]}}],
            backend=self.BACKEND_NAME,
        )

    def is_available(self) -> bool:
        return True


# 兼容别名：旧 dotted class_path / 工厂键 "stub" / 既有 import 继续指向本兜底推理器。
StubReasoner = DegradedReasoner
