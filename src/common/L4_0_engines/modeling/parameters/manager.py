"""薄壳: parameters.manager"""
import importlib
_pass_manager = importlib.import_module("common.L4_0_engines.modeling.parameters.pass.manager")
ParameterValidationError = _pass_manager.ParameterValidationError
