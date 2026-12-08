# -*- coding: utf-8 -*-
"""工具调用桥接器 — 将预训练模型的 function calling 能力扩散到认知架构

功能:
  1. ToolRegistry: 工具注册中心，管理可用工具及其 schema
  2. ToolCallParser: 解析模型输出中的 tool call 格式
  3. ToolCallExecutor: 执行工具调用并返回结果
  4. ToolCallLoop: 多轮工具调用循环（生成→调用→继续生成）

Qwen 模型的 function calling 格式:
  - 工具调用标记: <|tool_call_start|>...<|tool_call_end|>
  - 格式: [{"name": "tool_name", "arguments": {...}}]
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from common.L3_0_base.base.executor.executor import BaseExecutor
# [补丁30-PathB] ToolRegistry 别名 → L3 统一真相源（修复 NameError：本文件原未定义该类）
from common.L3_0_base.base.tool.tool_registry import BaseToolRegistry as ToolRegistry

_logger = logging.getLogger("ToolCallBridge")

# Qwen function calling 特殊 token
TOOL_CALL_START = "<|tool_call_start|>"
TOOL_CALL_END = "<|tool_call_end|>"
TOOL_RESP_START = "<|tool_response_start|>"
TOOL_RESP_END = "<|tool_response_end|>"


class L4ToolCallBridge:
    """工具注册中心

    管理可用工具的定义（名称、描述、参数 schema）和实现函数。
    """

    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, func: Callable, description: str,
                 parameters: Dict[str, Any]) -> None:
        """注册工具

        Args:
            name: 工具名称
            func: 工具实现函数
            description: 工具描述（用于 prompt）
            parameters: JSON Schema 格式的参数定义
        """
        self._tools[name] = {
            "func": func,
            "description": description,
            "parameters": parameters,
        }
        _logger.info("工具已注册: %s", name)

    def unregister(self, name: str) -> None:
        """注销工具"""
        if name in self._tools:
            del self._tools[name]
            _logger.info("工具已注销: %s", name)

    def get_tool(self, name: str) -> Optional[Dict[str, Any]]:
        """获取工具定义"""
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        """列出所有工具（用于 prompt）"""
        result = []
        for name, tool in self._tools.items():
            result.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                }
            })
        return result

    def has_tool(self, name: str) -> bool:
        """检查工具是否存在"""
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)


class ToolRegistryAdapter:
    """工具注册中心适配器（T-01 技术债修复 2026-08-30）

    统一 BaseToolRegistry（L3 统一真相源，FunctionTool 对象）与
    L4ToolCallBridge（L4 桥接层，dict 格式）的接口差异。

    问题：两套注册中心并存，接口签名不同：
      - BaseToolRegistry.register(tool: BaseTool) — 接受工具对象
      - L4ToolCallBridge.register(name, func, description, parameters) — 接受4参数
    ToolCallExecutor 期望 get_tool() 返回 {"func": callable, ...} 格式。

    解决方案：适配器包装 BaseToolRegistry，提供与 L4ToolCallBridge 兼容的接口，
    内部将 FunctionTool 与 dict 格式互转。ToolCallExecutor 可使用任意一种注册中心。

    用法:
        # 使用 BaseToolRegistry（L3 统一真相源）
        from common.L3_0_base.base.tool.tool_registry import BaseToolRegistry
        base_registry = BaseToolRegistry()
        adapter = ToolRegistryAdapter(base_registry)
        adapter.register("add", lambda x, y: x+y, "加法", {"x": {"type": "number"}})
        executor = ToolCallExecutor(adapter)

        # 或直接使用 L4ToolCallBridge（原有方式）
        bridge = L4ToolCallBridge()
        bridge.register("add", lambda x, y: x+y, "加法", {"x": {"type": "number"}})
        executor = ToolCallExecutor(bridge)
    """

    def __init__(self, base_registry: Any):
        """初始化适配器

        Args:
            base_registry: BaseToolRegistry 实例（L3 统一真相源）
        """
        self._base = base_registry
        _logger.info("ToolRegistryAdapter 已初始化（包装 BaseToolRegistry）")

    def register(self, name: str, func: Callable, description: str,
                 parameters: Dict[str, Any]) -> None:
        """注册工具（L4ToolCallBridge 兼容接口）

        内部转换为 FunctionTool 对象注册到 BaseToolRegistry。

        Args:
            name: 工具名称
            func: 工具实现函数
            description: 工具描述
            parameters: JSON Schema 格式参数定义
        """
        try:
            from common.L1_0_definitions.types.tools.tool_types import (
                ToolCategory, ToolParameter,
            )
            from common.L2_0_tools.tools_core.function_tool import FunctionTool

            # 将 dict 格式的 parameters 转换为 ToolParameter 列表
            param_list = []
            if parameters:
                for pname, pdef in parameters.items():
                    param_list.append(ToolParameter(
                        name=pname,
                        type=pdef.get("type", "string"),
                        description=pdef.get("description", ""),
                    ))

            tool = FunctionTool(
                name=name,
                description=description,
                func=func,
                category=ToolCategory.UTILITY,  # 默认通用类别
                parameters=param_list,
            )
            self._base.register(tool)
            _logger.info("适配器注册工具: %s（FunctionTool → BaseToolRegistry）", name)
        except Exception as e:
            # L8 降级：如果转换失败，回退到 L4ToolCallBridge 方式（在适配器内部存储 dict）
            _logger.warning("FunctionTool 转换失败(降级dict存储): %s", str(e)[:80])
            if not hasattr(self, '_fallback_tools'):
                self._fallback_tools = {}
            self._fallback_tools[name] = {
                "func": func, "description": description, "parameters": parameters,
            }

    def unregister(self, name: str) -> None:
        """注销工具"""
        try:
            self._base.unregister(name)
        except Exception as e:
            _logger.warning("unregister 执行失败: %s", e)
        if hasattr(self, '_fallback_tools') and name in self._fallback_tools:
            del self._fallback_tools[name]

    def get_tool(self, name: str) -> Optional[Dict[str, Any]]:
        """获取工具定义（返回 L4ToolCallBridge 兼容的 dict 格式）

        Returns:
            {"func": callable, "description": str, "parameters": dict} 或 None
        """
        # 先查 fallback（降级存储的 dict）
        if hasattr(self, '_fallback_tools') and name in self._fallback_tools:
            return self._fallback_tools[name]

        # 从 BaseToolRegistry 获取 FunctionTool，转换为 dict
        try:
            tool = self._base.get_tool(name)
            if tool is None:
                return None
            # FunctionTool → dict 格式转换
            params_dict = {}
            if hasattr(tool, 'metadata') and hasattr(tool.metadata, 'parameters'):
                for p in tool.metadata.parameters:
                    params_dict[p.name] = {"type": p.type, "description": p.description}
            return {
                # 优先返回 FunctionTool.func 原始函数（接受位置参数），
                # 而非 tool.execute（仅接受 **kwargs），确保与 L4ToolCallBridge 接口一致
                "func": getattr(tool, 'func', None),
                "description": getattr(tool.metadata, 'description', '') if hasattr(tool, 'metadata') else '',
                "parameters": params_dict,
            }
        except Exception as e:
            _logger.warning("get_tool 转换失败: %s", str(e)[:80])
            return None

    def list_tools(self) -> List[Dict[str, Any]]:
        """列出所有工具（用于 prompt，L4ToolCallBridge 兼容格式）"""
        result = []
        try:
            # BaseToolRegistry 可能没有 list_tools，遍历内部 _tools
            tools_dict = getattr(self._base, '_tools', {})
            for name, tool in tools_dict.items():
                tool_def = self.get_tool(name)
                if tool_def:
                    result.append({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": tool_def.get("description", ""),
                            "parameters": tool_def.get("parameters", {}),
                        }
                    })
        except Exception as e:
            _logger.warning("list_tools 执行失败: %s", e)
        # 加上 fallback tools
        if hasattr(self, '_fallback_tools'):
            for name, tool_def in self._fallback_tools.items():
                result.append({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": tool_def.get("description", ""),
                        "parameters": tool_def.get("parameters", {}),
                    }
                })
        return result

    def has_tool(self, name: str) -> bool:
        """检查工具是否存在"""
        return self.get_tool(name) is not None

    def __len__(self) -> int:
        """工具数量"""
        count = len(getattr(self._base, '_tools', {}))
        if hasattr(self, '_fallback_tools'):
            count += len(self._fallback_tools)
        return count


class ToolCallParser:
    """工具调用解析器

    从模型生成的文本中解析 tool call 格式。
    支持 Qwen 风格的 <|tool_call_start|>...<|tool_call_end|> 格式。
    """

    def __init__(self):
        pass

    def has_tool_call(self, text: str) -> bool:
        """检查文本中是否包含 tool call"""
        return TOOL_CALL_START in text and TOOL_CALL_END in text

    def extract_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """从文本中提取 tool calls

        Returns:
            tool call 列表，每项包含 name 和 arguments
        """
        if not self.has_tool_call(text):
            return []

        tool_calls = []
        start_idx = 0
        while True:
            start_pos = text.find(TOOL_CALL_START, start_idx)
            if start_pos == -1:
                break
            end_pos = text.find(TOOL_CALL_END, start_pos + len(TOOL_CALL_START))
            if end_pos == -1:
                break

            content = text[start_pos + len(TOOL_CALL_START):end_pos].strip()
            try:
                calls = json.loads(content)
                if isinstance(calls, list):
                    tool_calls.extend(calls)
                elif isinstance(calls, dict):
                    tool_calls.append(calls)
            except json.JSONDecodeError as e:
                _logger.warning("extract_tool_calls 执行失败: %s", e)
                _logger.warning("无法解析 tool call JSON: %s", content[:100])

            start_idx = end_pos + len(TOOL_CALL_END)

        return tool_calls

    def format_tool_response(self, tool_name: str, response: Any) -> str:
        """格式化工具响应，用于插入到下一轮 prompt"""
        resp_str = response if isinstance(response, str) else json.dumps(
            response, ensure_ascii=False, default=str
        )
        return f"{TOOL_RESP_START}{{\"name\": \"{tool_name}\", \"response\": {resp_str}}}{TOOL_RESP_END}"

    def build_system_prompt(self, tools: List[Dict[str, Any]]) -> str:
        """构建包含工具定义的 system prompt

        Args:
            tools: ToolRegistry.list_tools() 的返回值

        Returns:
            工具定义的提示文本
        """
        if not tools:
            return ""

        tools_str = json.dumps(tools, ensure_ascii=False, indent=2)
        return (
            "你是一个可以使用工具的 AI 助手。\n"
            "当你需要使用工具时，请使用以下格式输出：\n"
            f"{TOOL_CALL_START}[{{\"name\": \"工具名\", \"arguments\": {{参数}}}}]{TOOL_CALL_END}\n\n"
            "可用工具列表:\n"
            f"{tools_str}\n\n"
            "请根据用户需求选择合适的工具。"
        )


class ToolCallExecutor(BaseExecutor):
    """工具调用执行器

    继承自 BaseExecutor，负责实际执行工具调用。

    [2026-08-30 MEM1第二阶段接入] 支持工作记忆参数验证：
    - 传入 brain_state_manager + slot_id + region_id 时，执行前调用 verify_tool_call 验证参数
    - 关键参数不匹配（action=abort）时拒绝执行，返回验证错误
    - 非关键参数不匹配（action=warn）时记录告警但继续执行
    - L8优雅降级：verify函数不可用时跳过验证，不阻塞执行
    """

    def __init__(self, registry: ToolRegistry,
                 brain_state_manager: Optional[Any] = None):
        super().__init__(executor_type="tool_call")
        self.registry = registry
        self.brain_state_manager = brain_state_manager  # MEM1第二阶段：工作记忆联动（可选）

    def execute(self, action: str, params: Optional[Dict[str, Any]] = None,
                slot_id: Optional[str] = None, region_id: Optional[str] = None) -> Any:
        """执行工具调用

        Args:
            action: 工具名称
            params: 工具参数字典
            slot_id: 工作记忆槽ID（MEM1第二阶段：用于参数验证，可选）
            region_id: 脑区ID（MEM1第二阶段：与slot_id配合使用，可选）

        Returns:
            工具执行结果；若参数验证失败则返回 {"error": "...", "verification": {...}}
        """
        self._is_running = True
        self._metrics = {
            "tool_name": action,
            "params": params,
            "success": False,
            "error": None,
        }

        # ── MEM1第二阶段：工具调用参数验证（防止数值漂移导致的关键参数翻转）──
        if self.brain_state_manager is not None and slot_id is not None and region_id is not None:
            try:
                verification = self.brain_state_manager.verify_tool_call(
                    region_id, slot_id, params or {}
                )
                if verification.get("action") == "abort":
                    # 关键参数不匹配，拒绝执行（对应thr3e实验：接口名翻转导致致命错误）
                    self._metrics["error"] = f"参数验证失败: {verification.get('mismatches', [])}"
                    _logger.warning(
                        "工具调用被参数验证拦截 [%s]: mismatches=%s",
                        action, verification.get("mismatches", [])
                    )
                    self._is_running = False
                    return {"error": "参数验证失败，关键参数与工作记忆不一致",
                            "verification": verification, "tool_name": action}
                elif verification.get("action") == "warn":
                    _logger.info(
                        "工具调用参数验证告警 [%s]: %s 项不匹配，继续执行",
                        action, len(verification.get("mismatches", []))
                    )
            except Exception as e:
                # L8优雅降级：验证失败不阻塞执行
                _logger.warning("工具调用参数验证异常(降级跳过): %s", str(e)[:100])

        try:
            tool = self.registry.get_tool(action)
            if tool is None:
                raise ValueError(f"未知工具: {action}")

            func = tool["func"]
            if params is None:
                result = func()
            else:
                result = func(**params)

            self._last_result = result
            self._metrics["success"] = True
            _logger.info("工具调用成功: %s", action)
            return result

        except Exception as e:
            self._metrics["error"] = str(e)
            _logger.error("工具调用失败 [%s]: %s", action, e)
            return {"error": str(e)}

        finally:
            self._is_running = False


class ToolCallLoop:
    """工具调用循环

    实现多轮工具调用流程：
      1. 用户输入 → 模型生成
      2. 检测 tool call → 执行工具
      3. 工具结果 → 模型继续生成
      4. 直到无 tool call 或达到最大轮次
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        registry: ToolRegistry,
        max_tool_rounds: int = 5,
        brain_state_manager: Optional[Any] = None,
        working_memory_region: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.registry = registry
        self.brain_state_manager = brain_state_manager  # MEM1第二阶段：工作记忆联动（可选）
        self.working_memory_region = working_memory_region  # 工作记忆所在脑区ID
        self.executor = ToolCallExecutor(registry, brain_state_manager=brain_state_manager)
        self.parser = ToolCallParser()
        self.max_tool_rounds = max_tool_rounds
        self._current_slot_id = None  # 当前任务的工作记忆槽ID

    def run(self, prompt: str, system_prompt: Optional[str] = None,
            max_new_tokens: int = 512, temperature: float = 0.7) -> Dict[str, Any]:
        """运行工具调用循环

        Args:
            prompt: 用户输入
            system_prompt: 系统提示（可选，工具定义会自动追加）
            max_new_tokens: 每轮最大生成 token 数
            temperature: 生成温度

        Returns:
            包含最终回复、工具调用历史等的结果字典
        """
        tools = self.registry.list_tools()
        tool_prompt = self.parser.build_system_prompt(tools)

        full_system = system_prompt or ""
        if tool_prompt:
            full_system = (full_system + "\n\n" + tool_prompt).strip() if full_system else tool_prompt

        history = []
        if full_system:
            history.append({"role": "system", "content": full_system})
        history.append({"role": "user", "content": prompt})

        tool_calls_history = []
        final_response = ""

        # ── MEM1第二阶段：工作记忆联动（可选）──
        # 如果有 brain_state_manager，在循环开始时创建/获取工作记忆槽
        if self.brain_state_manager is not None and self.working_memory_region is not None:
            try:
                from common.L1_0_definitions.types.memory.working_memory_types import WorkingMemorySlot
                task_slot = WorkingMemorySlot(
                    goal=prompt[:100],
                    importance=0.8,
                    critical=True,  # 任务目标标记为关键事实，不被修剪
                )
                self._current_slot_id = self.brain_state_manager.add_slot(
                    self.working_memory_region, task_slot
                )
                _logger.info("工作记忆联动: 创建任务槽 slot_id=%s", self._current_slot_id)
            except Exception as e:
                _logger.warning("工作记忆槽创建失败(降级跳过): %s", str(e)[:100])

        for round_idx in range(self.max_tool_rounds):
            text = self._history_to_text(history)

            generated = self._generate(text, max_new_tokens, temperature)
            history.append({"role": "assistant", "content": generated})

            if not self.parser.has_tool_call(generated):
                final_response = generated
                break

            tool_calls = self.parser.extract_tool_calls(generated)
            _logger.info("第 %d 轮: 检测到 %d 个工具调用", round_idx + 1, len(tool_calls))

            for tc in tool_calls:
                tool_name = tc.get("name", "")
                tool_args = tc.get("arguments", {})

                # ── MEM1第二阶段：将工具调用参数写入工作记忆（用于执行前验证）──
                if (self.brain_state_manager is not None and self._current_slot_id is not None
                        and self.working_memory_region is not None):
                    try:
                        self.brain_state_manager.update_slot(
                            self.working_memory_region, self._current_slot_id,
                            {"pending_tool_call": {"tool": tool_name, **tool_args}}
                        )
                    except Exception as e:
                        _logger.warning("工作记忆参数写入失败(降级跳过): %s", str(e)[:100])

                # 执行工具调用（传入 slot_id 和 region_id 触发参数验证）
                tool_result = self.executor.execute(
                    tool_name, tool_args,
                    slot_id=self._current_slot_id,
                    region_id=self.working_memory_region,
                )
                tool_calls_history.append({
                    "name": tool_name,
                    "arguments": tool_args,
                    "result": tool_result,
                    "round": round_idx + 1,
                })

                # ── MEM1第二阶段：将工具调用结果更新到工作记忆 ──
                if (self.brain_state_manager is not None and self._current_slot_id is not None
                        and self.working_memory_region is not None):
                    try:
                        self.brain_state_manager.update_slot(
                            self.working_memory_region, self._current_slot_id,
                            {"confirmed_facts": {f"tool_result_{tool_name}": str(tool_result)[:200]}}
                        )
                    except Exception as e:
                        _logger.warning("工作记忆结果更新失败(降级跳过): %s", str(e)[:100])

                resp_text = self.parser.format_tool_response(tool_name, tool_result)
                history.append({"role": "tool", "content": resp_text})

        # ── MEM1第二阶段：循环结束后修剪工作记忆 ──
        if self.brain_state_manager is not None and self.working_memory_region is not None:
            try:
                self.brain_state_manager.prune_slots(
                    self.working_memory_region, max_slots=20, current_goal=prompt[:100]
                )
            except Exception as e:
                _logger.warning("工作记忆修剪失败(降级跳过): %s", str(e)[:100])

        return {
            "response": final_response,
            "tool_calls": tool_calls_history,
            "rounds": len(tool_calls_history),
            "history": history,
        }

    def _history_to_text(self, history: List[Dict[str, str]]) -> str:
        """将对话历史转换为模型输入文本"""
        texts = []
        for msg in history:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                texts.append(f"<|im_start|>system\n{content}<|im_end|>")
            elif role == "user":
                texts.append(f"<|im_start|>user\n{content}<|im_end|>")
            elif role == "assistant":
                texts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
            elif role == "tool":
                texts.append(f"<|im_start|>tool\n{content}<|im_end|>")

        texts.append("<|im_start|>assistant\n")
        return "\n".join(texts)

    def _generate(self, text: str, max_new_tokens: int, temperature: float) -> str:
        """调用模型生成文本"""
        try:
            device = next(self.model.parameters()).device
        except Exception as e:
            _logger.warning("_generate 执行失败: %s", e)
            device = "cpu"

        input_ids = torch.tensor(
            self.tokenizer.encode(text, max_len=min(len(text) + 10, 2048)),
            device=device
        ).unsqueeze(0)

        generated = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

        full_text = self.tokenizer.decode(generated[0].tolist())
        new_text = full_text[len(text):] if len(full_text) > len(text) else full_text

        stop_token = "<|im_end|>"
        if stop_token in new_text:
            new_text = new_text[:new_text.index(stop_token)]

        return new_text.strip()


import torch

__all__ = [
    "ToolRegistry",
    "ToolRegistryAdapter",
    "L4ToolCallBridge",
    "ToolCallParser",
    "ToolCallExecutor",
    "ToolCallLoop",
    "TOOL_CALL_START",
    "TOOL_CALL_END",
]
