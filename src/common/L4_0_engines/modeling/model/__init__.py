"""模型子包 - 兼容重定向到 common.L4_1_models.base"""
def __getattr__(name):
    import importlib
    if name in ("get_model", "CHECKPOINT_PATH"):
        mod = importlib.import_module("common.L4_1_models.base")
        return getattr(mod, name)
    raise AttributeError(f"'model' has no attribute {name!r}")
