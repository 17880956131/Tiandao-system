# -*- coding: utf-8 -*-
"""BaseToolIntegrator - 通用工具集成基类 — A类接线型（保留：基础设施）

接线模式: 注册调度
保留原因: BaseToolIntegrator基类，28个集成文件的公共基础设施，不可降解

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class BaseToolIntegrator:
    """
    通用工具集成器基类

    标准化 register_xxx_tools() 模式：
    1. 声明式工具名和描述
    2. 自动生成 register_xxx_tools() 方法
    3. 统一的 if __name__ == "__main__" 入口
    4. 内置重试和错误处理

    属性:
        tool_name: 工具名称（子类必须定义）
        description: 工具描述
        version: 工具版本
        max_retries: 注册失败时的最大重试次数
    """

    tool_name: str = ""
    description: str = ""
    version: str = "1.0"
    max_retries: int = 1

    def _do_register(self) -> Dict[str, Any]:
        """
        子类必须实现：执行实际注册逻辑

        Returns:
            {"status": "ok", "registered": {...}} 或 {"status": "error", "error": "..."}
        """
        raise NotImplementedError

    def _do_test(self) -> Dict[str, Any]:
        """
        子类可重写：测试逻辑

        Returns:
            {"status": "ok", ...}
        """
        return {"status": "skipped", "reason": "no test defined"}

    def register(self) -> Dict[str, Any]:
        """
        执行注册（带重试和错误处理）

        Returns:
            {
                "status": "ok" | "error",
                "tool": self.tool_name,
                "description": self.description,
                ...
            }
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                result = self._do_register()
                return {
                    "status": result.get("status", "ok"),
                    "tool": self.tool_name,
                    "description": self.description,
                    "registered": result,
                    "attempt": attempt,
                }
            except ImportError as e:
                logger.debug("[%s] 导入失败 (attempt %d): %s", self.tool_name, attempt, e)
                if attempt >= self.max_retries:
                    return {
                        "status": "error",
                        "tool": self.tool_name,
                        "error": f"ImportError: {e}",
                        "attempt": attempt,
                    }
            except Exception as e:
                logger.exception("[%s] 注册异常", self.tool_name)
                return {
                    "status": "error",
                    "tool": self.tool_name,
                    "error": str(e),
                }

        return {"status": "error", "tool": self.tool_name, "error": "max_retries exceeded"}

    def test(self) -> Dict[str, Any]:
        """执行测试（带错误处理）"""
        try:
            result = self._do_test()
            return {
                "status": result.get("status", "skipped"),
                "tool": self.tool_name,
                "result": result,
            }
        except Exception as e:
            logger.exception("[%s] 测试异常", self.tool_name)
            return {
                "status": "error",
                "tool": self.tool_name,
                "error": str(e),
            }

    @classmethod
    def run(cls, test_first: bool = True) -> Dict[str, Any]:
        """
        标准入口：先测试后注册

        Args:
            test_first: 是否先执行测试

        Returns:
            包含注册和测试结果的字典
        """
        instance = cls()
        results: Dict[str, Any] = {
            "tool": instance.tool_name,
            "description": instance.description,
            "version": instance.version,
        }

        if test_first:
            results["test"] = instance.test()
            if results["test"].get("status") == "error":
                results["status"] = "test_failed"
                return results

        results["register"] = instance.register()
        results["status"] = results["register"].get("status", "ok")
        return results

    @classmethod
    def main(cls) -> int:
        """
        脚本入口（if __name__ == "__main__" 的标准实现）

        Returns:
            exit code (0=成功, 1=失败)
        """
        import json
        import sys

        result = cls.run(test_first="--test" in sys.argv)
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return 0 if result.get("status") in ("ok", "test_skipped") else 1


def register_all(
    *integrator_classes: type,
    test_first: bool = True,
) -> List[Dict[str, Any]]:
    """
    批量注册多个工具集成器

    Args:
        integrator_classes: BaseToolIntegrator 子类列表
        test_first: 是否先执行测试

    Returns:
        每个集成器的注册结果列表
    """
    results = []
    for integrator_cls in integrator_classes:
        try:
            instance = integrator_cls()
            result = {
                "tool": instance.tool_name,
                "test": instance.test() if test_first else {"status": "skipped"},
            }
            if result["test"].get("status") != "error":
                result["register"] = instance.register()
                result["status"] = result["register"].get("status", "ok")
            else:
                result["status"] = "test_failed"
            results.append(result)
        except Exception as e:
            results.append({
                "tool": getattr(integrator_cls, "tool_name", integrator_cls.__name__),
                "status": "error",
                "error": str(e),
            })
    return results
