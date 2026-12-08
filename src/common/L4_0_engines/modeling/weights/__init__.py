"""权重子包 - 兼容重定向到 common.L2_0_tools.modeling.weights"""
def __getattr__(name):
    import importlib
    _M = {
        "WeightRegistry": ("common.L2_0_tools.modeling.weights.weight_registry", "WeightRegistry"),
        "WeightAutoLoader": ("common.L2_0_tools.modeling.weights.auto_loader.loader", "WeightAutoLoader"),
        "WeightManager": ("common.L2_0_tools.modeling.weights.core.manager", "WeightManager"),
        "WeightSynchronizationManager": ("common.L2_0_tools.modeling.weights.synchronization.manager", "WeightSynchronizationManager"),
    }
    if name in _M:
        mod_path, attr = _M[name]
        mod = importlib.import_module(mod_path)
        return getattr(mod, attr)
    raise AttributeError(f"'weights' has no attribute {name!r}")
