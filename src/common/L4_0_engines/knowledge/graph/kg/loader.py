"""知识图谱批量加载器 — 已降解为薄壳（重导出L2实现）

正本已下沉到 common.L2_0_tools.knowledge.graph.kg_loader。
本文件保留兼容入口。

整改记录：
  - 2026-07-XX: 标记为薄壳重导出（原文件与L2版本100%重复）
"""

from common.L2_0_tools.knowledge.graph.kg_loader import (
    load_from_file,
    import_to_kg,
    load_all,
)

__all__ = ["load_from_file", "import_to_kg", "load_all"]
