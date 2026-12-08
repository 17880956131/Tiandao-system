# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ScanResult:
    module_name: str
    python_path: str
    file_path: str
    layer: str
    dependencies: List[str]
    exports: List[str]
    class_names: List[str]
    func_names: List[str]
    description: str
    import_status: str = "unknown"
    import_error: str = ""
    main_model: bool = False
    autoload: bool = False
    already_registered: bool = False
    class_name: 'Any' = None
    detected_at: 'Any' = None


from common.L2_0_tools.modeling.weights.auto_loader._types import ScanReport
