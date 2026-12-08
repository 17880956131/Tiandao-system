# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any


def _resolve_device(device_str: str) -> str:
    if device_str == "auto":
        # [DeviceRole-P1 2026-08-18] 硬编码设备收口
        from common.L2_0_tools.hardware.device_role import resolve_device_default
        return resolve_device_default(None, "training.matrix_core")
    return device_str


def _import_and_instantiate(class_path: str, init_kwargs: Any):
    if not class_path:
        return None

    method_name = None
    parts = class_path.rsplit('.', 1)
    if len(parts) == 2:
        mod_name, cls_name = parts
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
        except (ImportError, ModuleNotFoundError):
            parts2 = mod_name.rsplit('.', 1)
            if len(parts2) == 2:
                mod = __import__(parts2[0], fromlist=[parts2[1]])
                cls = getattr(mod, parts2[1])
                method_name = cls_name
            else:
                raise
    else:
        mod = __import__(class_path, fromlist=[class_path])
        cls = getattr(mod, class_path)

    import torch as _torch_local
    if isinstance(init_kwargs, dict):
        if cls is _torch_local.nn.Parameter and 'data' in init_kwargs and isinstance(init_kwargs['data'], list):
            init_kwargs = dict(init_kwargs, data=_torch_local.tensor(init_kwargs['data']))
        instance = cls(**init_kwargs)
    elif isinstance(init_kwargs, list):
        instance = cls(*init_kwargs)
    elif init_kwargs is None:
        instance = cls()
    else:
        instance = cls(init_kwargs)

    if method_name:
        return getattr(instance, method_name)()
    return instance
