# -*- coding: utf-8 -*-
"""薄壳: auto scanner core"""
from common.L4_0_engines.infra.module_collection.module_registry.auto.scanner import ModuleAutoScanner
__all__ = ["ModuleAutoScanner"]

def yaml_quote(s): return repr(s)

def yaml_list(s): return list(s) if s else []

def normalize_python_path(s): return s
