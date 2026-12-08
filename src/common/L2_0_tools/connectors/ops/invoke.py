# -*- coding: utf-8 -*-
"""
通用组件调用算子（invoke_component）

从 dynamic.py _run_amygdala_stage / _run_cerebellum_stage / _run_sleep_stage
提取的通用逻辑：
  按名称查找组件 → 调用指定方法 → 获取结果 → 异常回退

剥离了具体组件名和方法名，只保留"查找+调用+回退"的通用模式。
"""

from typing import Any, Dict, Optional, Callable, List
import logging

_logger = logging.getLogger("connectors.invoke")


def invoke_component(
    instances: Dict[str, Any],
    name: str,
    method: str,
    args: Optional[List[Any]] = None,
    kwargs: Optional[Dict[str, Any]] = None,
    fallback_result: Optional[Any] = None,
    state_key: Optional[str] = None,
    state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """按名称查找组件并调用指定方法。

    通用模式（从多个 _run_*_stage 提取）：
      1. 在 instances 中按 name 查找组件
      2. 检查组件是否有 method 方法
      3. 调用方法并获取结果
      4. 若指定了 state_key，将结果写入 state
      5. 异常时返回 fallback_result

    Args:
        instances: 组件实例字典
        name: 要查找的组件名称
        method: 要调用的方法名
        args: 位置参数列表
        kwargs: 关键字参数字典
        fallback_result: 异常时的回退结果
        state_key: 若指定，将结果写入 state[state_key]
        state: 状态字典（用于写入结果）

    Returns:
        {"result": result, "ok": bool, "error": str_or_None}
    """
    args = args or []
    kwargs = kwargs or {}

    inst = instances.get(name)
    if inst is None:
        return {
            "result": fallback_result,
            "ok": False,
            "error": f"组件 {name} 未找到",
        }

    # [契约解包] 泛化：组件实例子树若被 apply_checkpointing 包成 CheckpointWrapper，
    #   其内部容器[i] 抛 not subscriptable（日志 connectors.invoke: self_assembling_model
    #   .lm_forward / graph_fusion_layer.forward）。遇包装器即 setattr 重挂同一 .module
    #   （Parameter 不复制）。仅守卫导入；递归不吞业务错——若不解包，下方调用仍按既有
    #   except 日志暴露真错。
    try:
        from common.L2_0_tools.training.train_system.gradient_checkpoint import (
            CheckpointWrapper,
        )
    except Exception:  # noqa: BLE001 — 解包为可选增强
        CheckpointWrapper = None
    if CheckpointWrapper is not None and hasattr(inst, "named_children"):
        def _uw_ckpt(_m):
            for _n, _c in list(_m.named_children()):
                if isinstance(_c, CheckpointWrapper):
                    setattr(_m, _n, _c.module)
                    _uw_ckpt(_c.module)
                else:
                    _uw_ckpt(_c)
        _uw_ckpt(inst)

    if not hasattr(inst, method):
        return {
            "result": fallback_result,
            "ok": False,
            "error": f"组件 {name} 无方法 {method}",
        }

    try:
        result = getattr(inst, method)(*args, **kwargs)
        if state is not None and state_key is not None:
            state[state_key] = result
        return {"result": result, "ok": True, "error": None}
    except Exception as e:
        _logger.debug("调用 %s.%s 失败: %s", name, method, e)
        return {"result": fallback_result, "ok": False, "error": str(e)}


def invoke_chain(
    instances: Dict[str, Any],
    chain: List[Dict[str, Any]],
    state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """按链式顺序调用多个组件方法。

    Args:
        instances: 组件实例字典
        chain: 调用链，每项为 {"name": str, "method": str, "args": [], "kwargs": {}, "state_key": str}
        state: 状态字典

    Returns:
        {"results": [result, ...], "ok_count": int, "errors": [str, ...]}
    """
    results = []
    errors = []
    ok_count = 0

    for step in chain:
        name = step.get("name", "")
        method = step.get("method", "")
        args = step.get("args", [])
        kwargs = step.get("kwargs", {})
        state_key = step.get("state_key")
        fallback = step.get("fallback")

        ret = invoke_component(
            instances, name, method,
            args=args, kwargs=kwargs,
            fallback_result=fallback,
            state_key=state_key,
            state=state,
        )
        results.append(ret.get("result"))
        if ret["ok"]:
            ok_count += 1
        else:
            errors.append(ret.get("error", "未知错误"))

    return {
        "results": results,
        "ok_count": ok_count,
        "errors": errors,
    }
