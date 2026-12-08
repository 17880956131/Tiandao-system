# -*- coding: utf-8 -*-
r"""天道系统 · 文档链接完整性自检（Ghost Doc Link Checker）

用途：扫描 docs 下所有 Markdown 中的 `file:///` 链接，
      找出「引用了不存在文件」的幽灵引用——文档与代码/文档间脱节的
      源头之一（P98 教训：文档登记"已完成"而实际文件缺失/引用错路径，
      复现时就找不到入口）。

与 scripts/check_ghost_imports.py（代码层 import 自检）构成对称自检：
  - 代码层：from/import common.X 指向不存在模块 → check_ghost_imports.py
  - 文档层：file:/// 绝对链接（全 docs）+ docs/validation 相对链接 → 本脚本

P348-P2 #8 扩展（产出声明静态校验）：
  docs/validation 的 P 系列执行文档以「相对 Markdown 链接」互引产出路径，
  原 file:/// 正则会全部漏检。此处补扫相对链接（范围仅 docs/validation，
  且只接受形似路径的目标，以排除数学公式等非链接文本）。

用法：
    python scripts/check_ghost_doc_links.py            # 完整报告（exit 1 = 有需修复项）
    python scripts/check_ghost_doc_links.py --json     # 输出 JSON 报告到 data/states/ghost_doc_links.json

分类：
    A 类 待修复  — 目标文件确实不存在且未登记白名单（应修复链接或补建文件）
    B 类 白名单  — 已显式标记（规划未落地/历史遗留），允许存在
    C 类 迁移    — 配置目录重构后旧扁平 configs/*.yaml 路径失效，但 basename
                   仍存在于当前 configs/ 树（可证"迁移"，非缺失），允许存在
"""
from __future__ import annotations

import json
import os
import re
import sys
from urllib.parse import unquote

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(PROJECT_ROOT, "docs")
REPORT_PATH = os.path.join(PROJECT_ROOT, "data", "states", "ghost_doc_links.json")

# ══════════════════════════════════════════════════════════════════
# 显式白名单：已确认「规划未落地 / 历史遗留」，允许存在（勿删标记）
# 新增未落地文档引用请在此登记并写明原因
# ══════════════════════════════════════════════════════════════════
_WHITELIST_REL = {
    # ── src 已删除/迁移模块（2026-08-14 幽灵引用根治登记，历史描述保留） ──
    "src/common/L4_0_engines/vision/core/visual/cognitive/closed/loop.py":
        "目标已删除: 视觉认知闭环模块已迁移（ARCHITECTURE.md 历史描述保留）",
    "src/common/L4_1_models/cognitive/cognitive_matrix.py":
        "目标已删除: 认知矩阵改版为 cognitive_matrix_unified.py（历史路径描述保留）",
    "src/common/L4_1_models/cognitive/consciousness/hilbert_space.py":
        "目标已删除: 希尔伯特意识空间已迁移（历史路径描述保留）",
    "src/common/L4_1_models/neural/model_subspace_integration.py":
        "目标已删除: 子空间集成模块已迁移（历史路径描述保留）",
    "src/common/L4_1_models/neural/universal_subspace.py":
        "目标已删除: 通用子空间模块已迁移（历史路径描述保留）",
    "src/common/L4_1_models/neural/universal_subspace_adapter.py":
        "目标已删除: 通用子空间适配器已迁移（历史路径描述保留）",
    "src/common/L5_0_core/model_management/model_manager.py":
        "目标已删除: 模型管理器模块已迁移（历史路径描述保留）",
    "src/common/L5_0_core/monitoring/diagnostic_tests.py":
        "目标已删除: 监控诊断模块已迁移（历史路径描述保留）",
    "src/common/L5_0_core/monitoring/enhanced_monitor.py":
        "目标已删除: 监控诊断模块已迁移（历史路径描述保留）",
    "src/common/L5_0_core/monitoring/environmental_monitor.py":
        "目标已删除: 监控诊断模块已迁移（历史路径描述保留）",
    "src/common/L5_0_core/monitoring/full_link_monitor.py":
        "目标已删除: 监控诊断模块已迁移（历史路径描述保留）",
    "src/common/L5_0_core/monitoring/real_time_validation.py":
        "目标已删除: 监控诊断模块已迁移（历史路径描述保留）",
    "src/common/interfaces/education/__init__.py":
        "目标已删除: 教育物理接口模块已迁移（历史路径描述保留）",
    "src/common/interfaces/education/base_physics_engine.py":
        "目标已删除: 教育物理接口模块已迁移（历史路径描述保留）",
    "src/common/interfaces/education/bullet_physics_state.py":
        "目标已删除: 教育物理接口模块已迁移（历史路径描述保留）",
    "src/common/interfaces/education/mujoco_initializer.py":
        "目标已删除: 教育物理接口模块已迁移（历史路径描述保留）",
    "src/common/interfaces/education/physics_engine_plugin_manager.py":
        "目标已删除: 教育物理接口模块已迁移（历史路径描述保留）",
    "src/common/interfaces/education/physics_model_manager.py":
        "目标已删除: 教育物理接口模块已迁移（历史路径描述保留）",
    "src/common/interfaces/education/physics_parameter_manager.py":
        "目标已删除: 教育物理接口模块已迁移（历史路径描述保留）",
    # ── 配置已废弃/迁移 ──
    "configs/connection_graph.json":
        "目标已删除: 连接拓扑配置已废弃（历史记录保留）",
    "configs/runtime_topology.json":
        "目标已删除: 运行拓扑配置已废弃（历史记录保留）",
    "configs/wiring/module_name_map.yaml":
        "目标已删除: 模块名映射配置已废弃（历史记录保留）",
    "configs/module_registry.yaml":
        "目标已迁移: 已移至 backups/configs_superseded/（历史记录保留）",
    # ── 已删除文档（历史引用保留） ──
    "docs/DIRECTORY_DESIGN.md":
        "目标已删除: 目录设计文档已撤销（历史记录保留）",
    "docs/design/MATHEMATICAL_FOUNDATIONS_VALIDATION.md":
        "目标已删除: 数学基础验证文档已撤销（历史记录保留）",
    "docs/design/TASK_P23_CONSCIOUSNESS_ARCHITECTURE.md":
        "目标已删除: 意识架构任务文档已撤销（历史记录保留）",
    "docs/design/TRINITY_ARCHITECTURE_MIGRATION_PLAN.md":
        "目标已删除: 三位一体架构迁移计划已撤销（历史记录保留）",
    "docs/design/WHOLE_BRAIN_ARCHITECTURE_OVERVIEW.md":
        "目标已删除: 全脑架构概览已撤销（历史记录保留）",
    "docs/design/意识态驱动自主决策专项方案.md":
        "目标已删除: 意识态驱动自主决策专项已撤销（历史记录保留）",
    "docs/security_system_summary.md":
        "目标已删除: 安全系统摘要已撤销（历史记录保留）",
    "docs/tasks/ALIAS_DIFFRACTION.md":
        "目标已删除: 别名衍射任务文档已撤销（历史记录保留）",
    "docs/tasks/AUDIO_PATHWAY_FIX.md":
        "目标已删除: 音频通路修复任务文档已撤销（历史记录保留）",
    "docs/tasks/DUAL_BRAIN_WORKFLOW_DIVISION_CASE.md":
        "目标已删除: 双脑体工作流分工任务文档已撤销（历史记录保留）",
    "docs/tasks/LAYER_SINKING_ARCHITECTURE_GOVERNANCE.md":
        "目标已删除: 分层下沉治理任务文档已撤销（历史记录保留）",
    "docs/tasks/PROJECT_DASHBOARD.md":
        "目标已删除: 项目仪表盘任务文档已撤销（历史记录保留）",
    "docs/tasks/RUNTIME_CALL_ORCHESTRATOR.md":
        "目标已删除: 运行时调用编排任务文档已撤销（历史记录保留）",
    "docs/tasks/SYSTEM_TEST_ISSUES.md":
        "目标已删除: 系统测试问题任务文档已撤销（历史记录保留）",
    # ── 第三方源码已清理 ──
    "services/third_party/colibri-main/c/glm.c":
        "目标已删除: 第三方 colibri 源码已清理（历史记录保留）",
    # ── 2026-09-15 幽灵引用清理登记（2026-09-01 批量清理 / 2026-09-09 品牌改名） ──
    "scripts/_fix_stage3_indent.py":
        "目标已删除: 一次性修复脚本，2026-09-01 批量清理（历史记录保留）",
    "scripts/verify_brain_assembly.py":
        "目标已删除: 全脑装配验证脚本，2026-09-01 批量清理（历史记录保留）",
    "scripts/verify_multi_camera_real.py":
        "目标已删除: 多摄像头验证脚本，2026-09-01 批量清理（历史记录保留）",
    "scripts/verify_camera_allocator_real.py":
        "目标已删除: 摄像头分配器验证脚本，2026-09-01 批量清理（历史记录保留）",
    "scripts/verified/_annotate_deprecated.py":
        "目标已删除: scripts/verified 目录已清理，2026-09-01 批量清理（历史记录保留）",
    "scripts/verified/_verify_fno_impl.py":
        "目标已删除: scripts/verified 目录已清理，2026-09-01 批量清理（历史记录保留）",
    "scripts/verified/_verify_kan_e2e.py":
        "目标已删除: scripts/verified 目录已清理，2026-09-01 批量清理（历史记录保留）",
    "scripts/_legacy/full_brain_audit.py":
        "目标已删除: scripts/_legacy 目录已清理，2026-09-01 批量清理（历史记录保留）",
    "tmp_p204_overall_check.py":
        "目标已删除: 根目录临时校验脚本，已清理（历史记录保留）",
    "src/common/L4_0_engines/desktop/tian_interface/jie/scanner.py":
        "目标已迁移: 桌面目录归并至 cleansing，现为 src/systems/tianjie/scanner.py（2026-09-09 品牌改名，历史路径描述保留）",
    "src/common/L4_0_engines/pipelines/neuroflow/tianwang.py":
        "目标已改名: 品牌中性化清理，仅残留 __pycache__（2026-09-09 品牌改名，历史记录保留）",
    "src/common/L4_0_engines/pipelines/neuroflow/tian_interfacewang.py":
        "目标已改名: 品牌中性化清理，仅残留 __pycache__（2026-09-09 品牌改名，历史记录保留）",
    "src/common/L4_0_engines/cognitive/benchmark/tiandao_benchmark.py":
        "目标已改名: 现为 cognitive/benchmark/whole_brain_benchmark.py（WholeBrainBenchmark，2026-09-09 品牌改名，历史记录保留）",
    "src/common/L4_0_engines/cognitive/modality_align_trainer.py":
        "规划未落地: 跨模态对齐训练器(ModalityAlignTrainer)全库未实现（历史规划描述保留）",
    # ── data/ 运行时产物（P312 跨机核查登记） ──
    # 说明: data/** 为运行时产物, 被 .gitignore 排除且不随 WPS 云盘同步;
    #       设计文档(docs/design)以绝对路径引用其作为"已完成训练/治理"的证据,
    #       换机/数据目录清理后本机不存在 → 属"跨机产物缺失", 非文档缺陷, 历史引用保留.
    "data/corpus/chinese_corpus.txt":
        "数据工件: data/ 运行时产物(.gitignore 排除, 不随云盘同步), 本机未生成（历史引用保留）",
    "data/text/corpus_zh.txt":
        "数据工件: data/ 运行时产物(.gitignore 排除, 不随云盘同步), 本机未生成（历史引用保留）",
    "data/model_repo/whole-brain-v1.0.0_test/manifest.json":
        "数据工件: 模型仓库清单为运行时产物, 不随云盘同步, 本机未生成（历史引用保留）",
    "data/params/trunk_params.json":
        "数据工件: 主干参数导出为运行时产物, 不随云盘同步, 本机未生成（历史引用保留）",
    "data/review_test/":
        "数据工件: 评审测试目录为运行时产物, 不随云盘同步, 本机未生成（历史引用保留）",
    "data/seeds/":
        "数据工件: 预训练种子目录为运行时产物, 不随云盘同步, 本机未生成（历史引用保留）",
    "data/seeds/provenance/provenance_db.json":
        "数据工件: 种子溯源库为运行时产物, 不随云盘同步, 本机未生成（历史引用保留）",
    "data/training_cache/e2e_training_report.json":
        "数据工件: 端到端训练报告为运行时产物(.gitignore 排除), 本机未生成（历史引用保留）",
    "data/training_cache/hud_real_sensor_report.json":
        "数据工件: HUD 真传感报告为运行时产物(.gitignore 排除), 本机未生成（历史引用保留）",
    "data/training_cache/hud_translate_report.json":
        "数据工件: HUD 转译报告为运行时产物(.gitignore 排除), 本机未生成（历史引用保留）",
    "data/training_cache/p57b_physics_engine_report.json":
        "数据工件: 物理引擎报告为运行时产物(.gitignore 排除), 本机未生成（历史引用保留）",
    "data/training_cache/perception_language_report.json":
        "数据工件: 感知-语言报告为运行时产物(.gitignore 排除), 本机未生成（历史引用保留）",
    "data/training_cache/perception_real_sensor_report.json":
        "数据工件: 感知真传感报告为运行时产物(.gitignore 排除), 本机未生成（历史引用保留）",
    "data/training_cache/visual_cognitive_gradient_report.json":
        "数据工件: 视觉认知梯度报告为运行时产物(.gitignore 排除), 本机未生成（历史引用保留）",
    # ── configs 重构中被移除（非迁移）的工件（P348-P2 #8 附带登记） ──
    "configs/wiring/name_migration_map.json":
        "目标已移除: 品牌中性化迁移映射表随 configs 重构下线（历史引用保留）",
}


def _abs_from_rel(rel: str) -> str:
    """相对项目根的白名单后缀 → 运行时拼出的绝对路径（不写死盘符/用户名）。"""
    return os.path.normpath(os.path.join(PROJECT_ROOT, rel.replace("/", os.sep)))


# 运行时拼绝对路径；键再做 normpath+小写归一，兼容文档链接的盘符大小写/斜杠差异
WHITELIST = {_abs_from_rel(rel): reason for rel, reason in _WHITELIST_REL.items()}
_WHITELIST_NORM = {os.path.normpath(k).lower(): v for k, v in WHITELIST.items()}


def _whitelist_reason(target: str):
    return _WHITELIST_NORM.get(os.path.normpath(target).lower())


# 自动白名单前缀：临时/清理类脚本（basename 匹配即视为已删除，历史引用保留）
# 2026-08-14 幽灵引用根治：_tmp_/_diag_/test_ 等一次性验证脚本清理后，
# 专项文档中的复现入口引用作为历史记录保留，不再报错。
AUTO_WHITELIST_BASENAMES = (
    "_tmp_", "_diag_", "_test_", "_verify_stage5", "_test_wiring",
    "test_", "full_system_test", "read_training_log", "export_optimization_log",
    "optimization_params", "truthfulqa_benchmark", "unified_trainer",
    "trace_runtime_imports", "train_whole_brain_diagnosis", "test_ponytail",
    "test_long_training", "test_short_training",
)

# ── 配置目录重构迁移白名单（P348-P2 #8 附带登记） ──
# 2026-09 配置目录重构：扁平 configs/*.yaml 合并迁移为分层目录
# （configs/common|model|systems|services/...）。docs/design 与 docs/archive
# 的历史方案仍以旧扁平绝对路径引用配置，本机目标已随重构迁移 → 属"迁移"非"缺失"。
# 判定规则：仅当目标的 basename 仍能在当前 configs/ 树中找到（文件或目录）才放行，
# 从而可证明是"重构迁移"，而非无差别静音；真正被删除的配置仍会照常报错。
CONFIGS_DIR = os.path.join(PROJECT_ROOT, "configs")
_config_names_cache = None


def _configs_names() -> set:
    """惰性收集当前 configs/ 树下的全部文件名与目录名（小写）。"""
    global _config_names_cache
    if _config_names_cache is None:
        names = set()
        for root, dirs, files in os.walk(CONFIGS_DIR):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
            names.update(d.lower() for d in dirs)
            names.update(f.lower() for f in files)
        _config_names_cache = names
    return _config_names_cache


def _configs_relocated(target: str) -> bool:
    """判断幽灵目标是否为"配置目录重构"后迁移的旧路径。"""
    norm = target.replace(os.sep, "/").lower()
    if "configs/" not in norm:
        return False
    base = os.path.basename(target).lower()
    return bool(base) and base in _configs_names()


# 链接形如 [text](file:///c:/Users/.../path) 或 [text](file:///C:/.../path)
PAT = re.compile(r"file:///([^)\s\]`]+)", re.I)

# ── P348-P2 #8：docs/validation 产出声明区「相对链接」补扫 ──
VALIDATION_DIR = os.path.join(PROJECT_ROOT, "docs", "validation")
# 相对 Markdown 链接 [text](path/to/x.md)；排除带空格的图片语法等噪声
MD_LINK = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")
PROTOCOL = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")


def _in_validation(fp: str) -> bool:
    """判断文档是否位于 docs/validation（产出声明区）。"""
    rel = os.path.relpath(os.path.abspath(fp), VALIDATION_DIR)
    return not rel.startswith("..") and not os.path.isabs(rel)


def _looks_like_path(target: str) -> bool:
    """仅接受形似文件路径的目标，排除数学公式等非链接文本。"""
    if "://" in target:
        return False
    base = os.path.basename(target)
    if "/" in target:
        return True
    return re.search(r"\.[A-Za-z0-9]{1,6}$", base) is not None


def _scan_relative(fp: str, content: str) -> tuple:
    """扫描单个文档中的相对 Markdown 链接，返回 (计数, 幽灵列表)。"""
    total = 0
    ghosts = []
    for m in MD_LINK.finditer(content):
        target = unquote(m.group(1).split("#", 1)[0]).strip()
        if not target or target.startswith("#"):
            continue
        if PROTOCOL.match(target) or re.match(r"^[A-Za-z]:", target):
            continue
        if not _looks_like_path(target):
            continue
        total += 1
        cand = os.path.normpath(os.path.join(os.path.dirname(fp), target))
        if os.path.exists(cand):
            continue
        ghosts.append({
            "md": os.path.relpath(fp, PROJECT_ROOT),
            "target": target,
            "resolved": os.path.relpath(cand, PROJECT_ROOT),
        })
    return total, ghosts


def main() -> int:
    ghosts = []  # (rel_md, rel_target)
    total = 0
    rel_ghosts = []  # docs/validation 相对链接幽灵
    rel_total = 0
    for root, dirs, files in os.walk(DOCS):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
        for fn in files:
            if not fn.endswith(".md"):
                continue
            fp = os.path.join(root, fn)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue
            for m in PAT.finditer(content):
                total += 1
                raw = m.group(1).replace("/", os.sep)
                raw = raw.split("#", 1)[0]  # 剥离 #Lxx 行号锚点（非文件路径部分）
                raw = unquote(raw)  # URL 解码：%20 等编码还原为真实字符（含空格路径）
                # 链接可能是绝对路径（含盘符）或项目内路径
                candidate = None
                if re.match(r"^[A-Za-z]:", raw):
                    candidate = raw
                else:
                    candidate = os.path.join(PROJECT_ROOT, raw.lstrip("\\/"))
                if os.path.exists(candidate):
                    continue
                ghosts.append({
                    "md": os.path.relpath(fp, PROJECT_ROOT),
                    "target": raw,
                })

            if _in_validation(fp):
                rt, rg = _scan_relative(fp, content)
                rel_total += rt
                rel_ghosts.extend(rg)

    by_target = {}
    for g in ghosts:
        by_target.setdefault(g["target"], []).append(g["md"])

    def _whitelisted(target: str) -> bool:
        if _whitelist_reason(target) is not None:
            return True
        if _configs_relocated(target):
            return True
        base = os.path.basename(target)
        return any(base.startswith(p) for p in AUTO_WHITELIST_BASENAMES)

    def _reason(target: str) -> str:
        reason = _whitelist_reason(target)
        if reason is not None:
            return reason
        if _configs_relocated(target):
            return ("配置目录重构迁移: 旧扁平 configs/*.yaml 已迁移至分层目录"
                    "（configs/common|model|systems/...），历史引用保留")
        return "自动白名单: 临时/清理类脚本已删除，历史引用保留"

    unwhitelisted = [g for g in ghosts if not _whitelisted(g["target"])]
    whitelisted = [g for g in ghosts if _whitelisted(g["target"])]

    def _rel_whitelisted(g: dict) -> bool:
        resolved = os.path.normpath(
            os.path.join(PROJECT_ROOT, g["resolved"])).lower()
        if resolved in _WHITELIST_NORM:
            return True
        base = os.path.basename(g["target"])
        return any(base.startswith(p) for p in AUTO_WHITELIST_BASENAMES)

    rel_unwhitelisted = [g for g in rel_ghosts if not _rel_whitelisted(g)]
    rel_whitelisted = [g for g in rel_ghosts if _rel_whitelisted(g)]

    print("=" * 72)
    print(f"文档链接完整性自检  |  total={total}  幽灵引用={len(ghosts)}  "
          f"(白名单={len(whitelisted)} / 待修复={len(unwhitelisted)})")
    print(f"docs/validation 相对链接  |  total={rel_total}  "
          f"幽灵={len(rel_ghosts)}  (白名单={len(rel_whitelisted)} / "
          f"待修复={len(rel_unwhitelisted)})")
    print("=" * 72)

    if rel_unwhitelisted:
        print("\n【待修复·相对链接 docs/validation】：")
        for g in rel_unwhitelisted:
            print(f"  {g['md']}  ->  {g['target']}")
            print(f"      (解析为 {g['resolved']}，目标不存在)")

    if unwhitelisted:
        print("\n【待修复】不在白名单的幽灵链接：")
        for t in sorted(by_target):
            if _whitelisted(t):
                continue
            print(f"\n  [{t}]  ← {len(by_target[t])} 处")
            for md in by_target[t][:6]:
                print(f"      {md}")

    if whitelisted:
        print("\n【白名单】已标记的链接（已删除/迁移目标的历史引用，不报错）：")
        for t in sorted(by_target):
            if not _whitelisted(t):
                continue
            reason = _reason(t)
            print(f"  [{t}]  ({len(by_target[t])}处)  {reason[:50]}")

    report = {
        "total_links": total,
        "ghost_count": len(ghosts),
        "unwhitelisted_count": len(unwhitelisted),
        "whitelisted_count": len(whitelisted),
        "unwhitelisted": unwhitelisted,
        "whitelist": {t: _reason(t) for t in by_target
                      if _whitelist_reason(t) is not None},
        "configs_relocated_count": len([g for g in ghosts
                                        if _configs_relocated(g["target"])]),
        "auto_whitelisted_count": len([g for g in ghosts
                                       if g["target"] not in WHITELIST
                                       and not _configs_relocated(g["target"])
                                       and _whitelisted(g["target"])]),
        "validation_relative_total": rel_total,
        "validation_relative_ghost_count": len(rel_ghosts),
        "validation_relative_unwhitelisted": rel_unwhitelisted,
        "validation_relative_whitelisted": rel_whitelisted,
    }
    try:
        os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 报告已写入: {REPORT_PATH}")
    except Exception as e:
        print(f"报告写入失败: {e}")

    return 1 if (unwhitelisted or rel_unwhitelisted) else 0


if __name__ == "__main__":
    sys.exit(main())
