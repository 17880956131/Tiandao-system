import logging
_logger = logging.getLogger(__name__)
try:
    from common.L5_2_services.runtime_validator.runtime.self.validator_types import (
        DiffReport,
        DiffSeverity,
        ModuleTrack,
        TrackOutput
    )
except ImportError as e:
    _logger.debug("validator 执行失败: %s", e)
    DiffReport = None
    DiffSeverity = None
    ModuleTrack = None
    TrackOutput = None
from common.L4_0_engines.cognitive.validator.runtime.self.validator_engine import (
    RuntimeSelfValidator,
    get_validator,
    register_consciousness_pipeline,
)
from common.L3_0_base.runtime.self.validator.baseline import GoldenBaselineStore, get_golden_store
try:
    from common.L5_2_services.runtime_validator.runtime.self.validator.checkpoint import (
        ThreeLayerCheckpoint,
        _demo
    )
except ImportError as e:
    _logger.debug("validator 执行失败: %s", e)
    ThreeLayerCheckpoint = None
    _demo = lambda: None

__all__ = [
    "DiffSeverity",
    "TrackOutput",
    "DiffReport",
    "ModuleTrack",
    "RuntimeSelfValidator",
    "get_validator",
    "register_consciousness_pipeline",
    "GoldenBaselineStore",
    "get_golden_store",
    "ThreeLayerCheckpoint",
]


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="运行演示")
    args = parser.parse_args()

    if args.demo or len(sys.argv) == 1:
        _demo()
    else:
        _demo()
