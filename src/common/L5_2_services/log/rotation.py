"""启动时日志巡检 — 轮转过期日志 + 重置错误计数"""
import os, logging, time
from pathlib import Path
from common.L1_0_definitions.brand import get_logger

_logger = get_logger("log_rotation")

LOG_CATEGORIES = (
    "system", "health", "training", "output",
    "cognitive", "diagnostics", "self_check",
)


def rotate_logs_on_startup(log_dir: str = "logs",
                           max_age_days: int = 3,
                           max_size_mb: int = 100) -> dict:
    """启动时轮转过期/超大日志文件，返回清理统计"""
    root = Path(log_dir)
    if not root.exists():
        return {"status": "no_logs", "cleaned": 0, "freed_mb": 0}

    cutoff = time.time() - max_age_days * 86400
    result = {"cleaned": 0, "freed_mb": 0, "errors": 0,
              "details": []}

    for category in LOG_CATEGORIES:
        cat_dir = root / category
        if not cat_dir.is_dir():
            continue

        for fpath in cat_dir.iterdir():
            if not fpath.is_file():
                continue
            try:
                stat = fpath.stat()
                age_days = (time.time() - stat.st_mtime) / 86400
                size_mb = stat.st_size / (1024 * 1024)

                should_clean = (
                    age_days > max_age_days
                    or size_mb > max_size_mb
                )

                if should_clean:
                    fpath.unlink()
                    result["cleaned"] += 1
                    result["freed_mb"] += size_mb
                    result["details"].append(
                        f"{fpath.name}: age={age_days:.0f}d size={size_mb:.0f}MB")
            except Exception:
                result["errors"] += 1

    if result["cleaned"] > 0:
        _logger.info("[日志轮转] 清理 %d文件 %.0fMB",
                    result["cleaned"], result["freed_mb"])
    return result


def seed_memory_preloader(learn_orchestrator=None) -> dict:
    """如果 MemoryPreloader 空载，补种默认记忆数据"""
    result = {"seeded": False, "nodes": 0, "edges": 0}

    try:
        from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
        kg = KnowledgeGraph("startup_kg")
        kg.initialize()

        kg.add_entity("天道系统", {"label": "天道系统", "type": "system"})
        kg.add_entity("认知意识", {"label": "认知意识矩阵", "type": "component"})
        kg.add_entity("知识图谱", {"label": "OwnThink知识图谱", "type": "component"})
        kg.add_entity("学习编排", {"label": "学习编排器", "type": "component"})
        kg.add_relation("天道系统", "包含", "认知意识")
        kg.add_relation("天道系统", "包含", "知识图谱")
        kg.add_relation("认知意识", "驱动", "学习编排")
        kg.add_relation("知识图谱", "提供_事实", "认知意识")

        if learn_orchestrator and hasattr(learn_orchestrator, '_kg'):
            learn_orchestrator._kg = kg

        result = {"seeded": True, "nodes": 4, "edges": 4}
        _logger.info("[MemoryPreloader] 补种: %d节点 %d边", 4, 4)
    except Exception as e:
        _logger.debug("MemoryPreloader 补种跳过: %s", e)

    return result
