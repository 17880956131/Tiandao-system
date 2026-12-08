# -*- coding: utf-8 -*-

class TurboQuantEngineCore:
    """(P37 审计：项目共约100个Engine类。TurboQuantEngineCore当前仅pass存根，未实现。)
    [2026-08-28] 明确标注为未实现，调用即报错，避免空壳静默失败。
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "TurboQuantEngineCore is a stub and not implemented. "
            "Use builtin quantization via WholeBrainCompressionHook instead."
        )

class TurboQuantConfig:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TurboQuantConfig is a stub and not implemented.")

class EngineState:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("EngineState is a stub and not implemented.")
