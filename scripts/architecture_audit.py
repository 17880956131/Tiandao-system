# -*- coding: utf-8 -*-
"""
P145 架构审查工具 — 自动检测独立模块和训练孤岛

用法：
    python scripts/architecture_audit.py
    python scripts/architecture_audit.py --update-dup-baseline   # 治理存量重复后，重建基线

检测规则：
1. 未注册到module_registry的模块（ERROR，存在即失败）
2. 自带trainer的组件（训练孤岛）
3. 独立验证脚本（P*_verify*.py）
4. 补丁脚本（P*_patch*.py）
5. 未接入WholeBrainTrainingEngine的训练类
6. 备份目录中的训练类
7. 新增模块目录（L3_0_base下的新目录）
8. wiring.output_targets 声明无消费方（P228 接线消费方校验，制度性根因）
9. 类名高度相似（相似度>80%）[P326]：新增重复=ERROR，基线内历史重复=WARNING
10. 同目录下高度相似文件 [P326]：新增重复=ERROR，基线内历史重复=WARNING
"""
from __future__ import annotations

import ast
import difflib
import glob
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

# 项目根目录
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")
CONFIGS_DIR = os.path.join(PROJECT_ROOT, "configs")
# [P438 O3] 状态读取边界隔离校验基线（存量入库，新增文件才告警）
O3_BASELINE = os.path.join(PROJECT_ROOT, "data", "training_cache",
                           "o3_state_boundary_baseline.json")

# [P326] 重复实现基线：登记已确认的存量重复，避免「存量误伤／新增漏网」
DUP_BASELINE_PATH = os.path.join(
    CONFIGS_DIR, "common", "registries", "dup_baseline.yaml"
)

# 非组件类后缀：数据类/配置类/Mixin 等，不属于独立业务组件
NON_COMPONENT_CLASS_SUFFIXES = (
    "Mixin", "Config", "Result", "State", "Snapshot",
    "Schema", "Contract", "Metrics", "Spec", "Definition",
)
# 非组件文件名后缀：被继承或作为数据结构使用的辅助文件
NON_COMPONENT_FILE_SUFFIXES = (
    "_mixin", "_types", "_context", "_metrics",
    "_patch", "_check", "_contract", "_schema",
)


import logging
_logger = logging.getLogger(__name__)
def _extract_real_classes(content: str) -> List[str]:
    """提取文件中的「真实组件类」名称（过滤数据类/配置类/Mixin/私有类）"""
    names = re.findall(r'^class\s+(\w+)', content, re.MULTILINE)
    return [
        c for c in names
        if not c.startswith("_")
        and not c.endswith(NON_COMPONENT_CLASS_SUFFIXES)
    ]


def _is_service_utility(content: str) -> bool:
    """识别服务/客户端/工具类（经直接 import 单例消费，不经 ComponentRegistry 实例化）。

    判定（须同时满足"非 model 组件"与"服务消费特征"）：
      - 非 model 组件：文件不继承 BaseTrainableComponent / BaseModule；
      - 服务消费特征满足其一：
        ① 模块级存在单例工厂函数 ``def get_xxx``（调用方直接 import 取单例）；
        ② 真实类名以 Client/Bridge 结尾（worker 子进程客户端/设备桥，直接 import 实例化）。
    这类文件是 L4/L5 服务进程与硬件接入工具，本就不进 model 级 module_registry，
    对其报 REG-001 属误报。
    """
    if re.search(r'BaseTrainableComponent|BaseModule', content):
        return False
    has_factory = bool(re.search(r'^def\s+get_\w+\s*\(', content, re.MULTILINE))
    class_names = _extract_real_classes(content)
    has_client_bridge = any(n.endswith(("Client", "Bridge")) for n in class_names)
    return has_factory or has_client_bridge


# [P326 §3.4] 桥接/适配层标记：shim/stub/deprecated 占位按治理原则「保留不删」，
# 天然与主实现正文高度相似，不应作为重复实现候选。
SHIM_STUB_MARKERS = (
    "品牌兼容 shim",
    "兼容 shim",
    "桩类:",
    "薄壳:",
    "占位状态: deprecated",
    "占位状态：deprecated",
)

# [P326] 内容相似度阈值：名称相似但正文实质不同 → 判为「名称噪声」误报，不计入
CONTENT_SIMILARITY_THRESHOLD = 0.5


def _norm_source(text: str) -> str:
    """归一化源码正文：去空行、去整行注释、去行首尾空白"""
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append(stripped)
    return "\n".join(lines)


def _is_pure_reexport(content: str) -> bool:
    """仅由 import / `__all__` / 文档字符串组成、无自定义类或函数实现的文件

    典型形态：品牌兼容 shim（`from ... import *` 后显式重导出规范类名）。
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return False
    has_import = False
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            has_import = True
            continue
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if names and all(n == "__all__" for n in names):
                continue
            return False
        return False
    return has_import


def _is_shim_or_stub(content: str) -> bool:
    """[P326 §3.4] 判断文件是否为桥接/适配层（shim/stub/deprecated 占位）"""
    head = content[:3000]
    if any(m in head for m in SHIM_STUB_MARKERS):
        return True
    return _is_pure_reexport(content)


def _extract_class_bodies(content: str) -> Dict[str, str]:
    """提取「类名 → 归一化类正文源码」映射，用于内容级重复复核"""
    bodies: Dict[str, str] = {}
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return bodies
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            segment = ast.get_source_segment(content, node) or ""
            bodies[node.name] = _norm_source(segment)
    return bodies


def _load_dup_baseline() -> Set[str]:
    """加载重复实现基线（返回已登记重复对的 key 集合）"""
    if not os.path.exists(DUP_BASELINE_PATH):
        return set()
    try:
        import yaml
        with open(DUP_BASELINE_PATH, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except Exception:
        return set()
    keys: Set[str] = set()
    for entry in data.get("entries", []) or []:
        if isinstance(entry, dict) and entry.get("key"):
            keys.add(str(entry["key"]))
        elif isinstance(entry, str):
            keys.add(entry)
    return keys


def _load_o3_baseline() -> Dict[str, int]:
    """[P438 O3] 状态读取边界基线：{relpath: getattr 跨对象私有访问计数}"""
    try:
        if os.path.exists(O3_BASELINE):
            with open(O3_BASELINE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            entries = (data.get("entries", data)
                       if isinstance(data, dict) else {})
            return {str(k): int(v) for k, v in entries.items()
                    if k not in ("version", "generated_at")}
    except Exception as e:
        _logger.debug("_load_o3_baseline 操作失败: %s", e)
    return {}


def _save_o3_baseline(entries: Dict[str, int]) -> str:
    """[P438 O3] 保存状态读取边界基线（存量入库，仅新增文件告警）"""
    os.makedirs(os.path.dirname(O3_BASELINE), exist_ok=True)
    data = {
        "version": 1,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "entries": entries,
    }
    with open(O3_BASELINE, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return O3_BASELINE


def _save_dup_baseline(entries: List[Dict[str, str]]) -> str:
    """重建重复实现基线文件（治理存量后调用）"""
    import yaml
    os.makedirs(os.path.dirname(DUP_BASELINE_PATH), exist_ok=True)
    header = (
        "# 重复实现基线（P326）— 由 architecture_audit.py 自动生成，请勿手工编辑\n"
        "# 重新生成：python scripts/architecture_audit.py --update-dup-baseline\n"
        "# 语义：基线内=历史存量(WARNING)；基线外=新增重复(ERROR，阻断)\n"
    )
    data = {
        "version": 1,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "entries": entries,
    }
    with open(DUP_BASELINE_PATH, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return DUP_BASELINE_PATH


@dataclass
class AuditIssue:
    """审查问题"""
    rule_id: str
    severity: str  # CRITICAL / WARNING / INFO
    category: str  # 独立模块 / 训练孤岛 / 脚本泛滥 / 注册缺失
    file: str
    line: int
    message: str
    suggestion: str


@dataclass
class AuditReport:
    """审查报告"""
    issues: List[AuditIssue] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)

    def add(self, issue: AuditIssue):
        self.issues.append(issue)

    def get_by_severity(self, severity: str) -> List[AuditIssue]:
        return [i for i in self.issues if i.severity == severity]

    def get_by_category(self, category: str) -> List[AuditIssue]:
        return [i for i in self.issues if i.category == category]

    def summary(self) -> str:
        critical = len(self.get_by_severity("CRITICAL"))
        error = len(self.get_by_severity("ERROR"))
        warning = len(self.get_by_severity("WARNING"))
        info = len(self.get_by_severity("INFO"))

        lines = [
            "=" * 70,
            "  P145 架构审查报告",
            "=" * 70,
            "",
            f"  总问题数: {len(self.issues)}",
            f"  CRITICAL: {critical}",
            f"  ERROR:    {error}",
            f"  WARNING:  {warning}",
            f"  INFO:     {info}",
            "",
        ]

        # 按类别统计
        categories = {}
        for issue in self.issues:
            categories[issue.category] = categories.get(issue.category, 0) + 1
        lines.append("  按类别:")
        for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
            lines.append(f"    {cat}: {count}")
        lines.append("")

        # CRITICAL问题
        critical_issues = self.get_by_severity("CRITICAL")
        if critical_issues:
            lines.append("  CRITICAL问题:")
            for issue in critical_issues[:20]:
                rel_path = os.path.relpath(issue.file, PROJECT_ROOT)
                lines.append(f"    [{issue.rule_id}] {rel_path}:{issue.line}")
                lines.append(f"      {issue.message}")
                lines.append(f"      建议: {issue.suggestion}")
            if len(critical_issues) > 20:
                lines.append(f"    ... 还有 {len(critical_issues) - 20} 个CRITICAL问题")
            lines.append("")

        # ERROR问题（与验收口径绑定：存在 ERROR 即失败）
        error_issues = self.get_by_severity("ERROR")
        if error_issues:
            lines.append("  ERROR问题:")
            for issue in error_issues[:20]:
                rel_path = os.path.relpath(issue.file, PROJECT_ROOT)
                lines.append(f"    [{issue.rule_id}] {rel_path}:{issue.line}")
                lines.append(f"      {issue.message}")
                lines.append(f"      建议: {issue.suggestion}")
            if len(error_issues) > 20:
                lines.append(f"    ... 还有 {len(error_issues) - 20} 个ERROR问题")
            lines.append("")

        # WARNING问题
        warning_issues = self.get_by_severity("WARNING")
        if warning_issues:
            lines.append("  WARNING问题:")
            for issue in warning_issues[:15]:
                rel_path = os.path.relpath(issue.file, PROJECT_ROOT)
                lines.append(f"    [{issue.rule_id}] {rel_path}:{issue.line} - {issue.message}")
            if len(warning_issues) > 15:
                lines.append(f"    ... 还有 {len(warning_issues) - 15} 个WARNING问题")
            lines.append("")

        lines.append("=" * 70)
        return "\n".join(lines)


class ArchitectureAuditor:
    """架构审查器"""

    def __init__(self, sink: Any = None, gate_config: Optional[Dict[str, Any]] = None):
        self.report = AuditReport()
        self._registered_modules: Set[str] = set()
        self._python_files: List[str] = []
        # [P326] 重复实现基线：已登记存量（WARNING）与本次发现的全部重复对（用于重建）
        self._dup_baseline: Set[str] = _load_dup_baseline()
        self._dup_found_entries: List[Dict[str, str]] = []
        # [P438 O3] 状态读取边界基线（getattr 跨对象私有访问，按文件计数）
        self._o3_baseline: Dict[str, int] = _load_o3_baseline()
        # [GATE] 上线前清理闸门：可选注入 sink（测试捕获）与覆盖配置（测试隔离）
        self._gate_sink = sink
        self._gate_cfg_override = gate_config
        self._gate_cfg: Dict[str, Any] = {}
        self._gate_call_methods: Set[str] = set()
        # [GATE] 运行期路由证据（url_map 快照 / 可选 live import），三分类对账依据
        self._gate_runtime: Dict[str, Any] = {"status": "missing"}
        # 自包含 Flask app（文件内自建 Flask 实例，独立端口/进程）的生产者文件集合
        self._gate_self_app: Set[str] = set()
        # 各独立 app 自身的 url_map 证据表：键=生产者绝对路径（归一化），值=该 app 快照证据
        self._gate_app_runtime: Dict[str, Dict[str, Any]] = {}

    def _check_root_directory_whitelist(self):
        """[P360] 根目录白名单检查"""
        # 白名单目录（来自 .trae/rules/directory-naming.md）
        allowed_dirs = {
            "src", "configs", "data", "docs", "scripts", "tests",
            "logs", "tmp", "build", "backups", "examples", "deployments",
            "client", "services", "requirements", "resources", "tools",
            "storage", "feature_slices", "parameters",
        }
        # 扫描根目录
        for entry in os.listdir(PROJECT_ROOT):
            full_path = os.path.join(PROJECT_ROOT, entry)
            if not os.path.isdir(full_path):
                continue
            # 跳过隐藏目录
            if entry.startswith("."):
                continue
            # 跳过 __pycache__
            if entry == "__pycache__":
                continue

            if entry not in allowed_dirs:
                # 检查是否是空目录
                is_empty = len(os.listdir(full_path)) == 0
                severity = "WARNING" if is_empty else "INFO"
                self.report.issues.append(AuditIssue(
                    rule_id="P360-DIR",
                    severity=severity,
                    category="目录合规",
                    file=entry,
                    line=0,
                    message=f"根目录存在非白名单目录: {entry}/" + (" (空目录)" if is_empty else ""),
                    suggestion="参考 .trae/rules/directory-naming.md，移到合规目录或删除",
                ))

    # [P438 O3] 状态读取边界隔离校验：getattr 跨对象私有访问检测
    _GETATTR_PRIV = re.compile(r'getattr\s*\(\s*([^,]+),\s*"(_[a-zA-Z]\w*)"')

    def _check_state_read_boundary(self):
        """[P438 O3] 组件状态读取边界隔离校验。

        检测 getattr(<非self/cls对象>, "_私有名") 的跨对象反向状态访问
        （P303 视觉组件孤岛事故模式；P0-2 规范：状态读取须经标准接口
        get_state() 返回 detach 张量，禁止跨组件反向访问/共享有计算图张量）。
        基线机制：存量入库（INFO 汇总，不告警），新增文件才 WARNING（防复发）。
        """
        hits: Dict[str, int] = {}
        for path in self._python_files:
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    content = fh.read()
            except OSError:
                continue
            count = 0
            for m in self._GETATTR_PRIV.finditer(content):
                obj = m.group(1).strip()
                if obj in ("self", "cls") or obj.startswith("_"):
                    continue
                count += 1
            if count > 0:
                rel = os.path.relpath(path, PROJECT_ROOT).replace("\\", "/")
                hits[rel] = count

        if not self._o3_baseline:
            # 首次落地：建基线 + INFO 汇总（不告警存量）
            path = _save_o3_baseline(hits)
            total = sum(hits.values())
            self.report.issues.append(AuditIssue(
                rule_id="O3-BASELINE",
                severity="INFO",
                category="状态边界",
                file=os.path.relpath(O3_BASELINE, PROJECT_ROOT),
                line=0,
                message=(f"[P438 O3] 状态读取边界首次基线建立：{total} 处跨对象私有访问"
                         f"（getattr），{len(hits)} 个文件（基线 {path}）"),
                suggestion="后续新增文件若出现跨对象私有访问将 WARNING 告警（防 P303 类孤岛事故复发）",
            ))
            return

        # 后续运行：基线外新增文件 → WARNING（防新增反向状态访问）
        baseline = set(self._o3_baseline.keys())
        new_files = set(hits.keys()) - baseline
        for rel in sorted(new_files):
            self.report.issues.append(AuditIssue(
                rule_id="O3-NEW",
                severity="WARNING",
                category="状态边界",
                file=rel,
                line=0,
                message=(f"[P438 O3] 新增跨对象私有访问 {hits[rel]} 处"
                         f"（getattr 读他人内部状态）"),
                suggestion="改为标准状态接口（get_state() 返回 detach 张量）单向读取，勿跨组件反向访问",
            ))
        # 重建基线（含本次新增，避免重复告警同一文件）
        merged = dict(self._o3_baseline)
        merged.update(hits)
        _save_o3_baseline(merged)

    def _check_infrastructure_assembly(self):
        """[P488] 基础结构装配校验闸门（规则 P：enabled 存在 ≠ 真实装配）
        检查 infrastructure 基础结构是否有真实装配调用点（非仅定义/空壳/声明）。
        缺装配调用点 → 报 WARNING（"器官在、功能废"的半废启动拦截）。"""
        import re as _re
        _src_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        # (基础结构名, 装配证据文件路径模式, 装配符号, 说明)
        _checks = [
            ("brain_api", "orchestrators/system_orchestrator.py", r"register_brain_routes",
             "/api/brain/think 推理入口（本能「输出」的反射弧）"),
            ("config_hot_reload", "hot/reload", r"HotReloadBridge|HotUpdateAPIService",
             "配置/模块热更新服务（本能「配置变更传导」的通路）"),
            ("weight_hot_switch", "serve_train_coordinator.py", r"ServeTrainCoordinator",
             "训练结果热切换载体（本能「学习→新权重」的代谢）"),
            ("assembly_cache", "whole_brain_standard_lang_mixin.py", r"lang_layer_assembly",
             "装配缓存分片（架构变更感知，秒级就绪）"),
            ("training_data_pipeline", "cognitive/realtime_training_data.py",
             r'load_yaml_config\("realtime_training_data"\)',
             "训练数据源配置走路由（真实语料接入训练的通路，P489）"),
        ]
        for _name, _pat, _symbol, _desc in _checks:
            _hit = False
            for _root, _dirs, _files in os.walk(_src_root):
                _dirs[:] = [d for d in _dirs if d != "__pycache__"]
                for _f in _files:
                    if not _f.endswith(".py"):
                        continue
                    _rel = os.path.relpath(os.path.join(_root, _f), _src_root).replace("\\", "/")
                    if _pat not in _rel:
                        continue
                    try:
                        _txt = open(os.path.join(_root, _f), encoding="utf-8", errors="ignore").read()
                    except Exception:
                        continue
                    if _re.search(_symbol, _txt):
                        _hit = True
                        break
                if _hit:
                    break
            if not _hit:
                self.report.add(AuditIssue(
                    rule_id="INFRA-ASM",
                    severity="WARNING",
                    category="基础结构装配",
                    file="[P488] infrastructure",
                    line=0,
                    message=f"基础结构「{_name}」({_desc}) 未找到真实装配调用点——enabled 存在≠真实装配（规则 P），本能将半废",
                    suggestion=f"为 {_name} 提供真实装配证据（调用点/注册/端点可访问），否则启动即拦截，禁止半废启动",
                ))
        _n = len(self.report.get_by_category("基础结构装配"))
        print(f"[P488/P489] 基础结构装配校验: {_n}/5 个基础结构缺真实装配调用点")

    # [P 装配闸门扩展 a] call_specs 运行时别名表（从 module_registry.py 源码 AST 提取，
    # 单一真源不复制粘贴，避免与运行时 _register_runtime_aliases 漂移）
    @staticmethod
    def _extract_runtime_aliases() -> Dict[str, str]:
        """从 L2 module_registry.py 源码提取 runtime_aliases 字典（纯静态解析，不导入不启动）。

        运行时 resolve() 对 call_specs 概念名先查此别名表（如 consciousness_bridge_hilbert
        指向 H、brain_fluid 指向 brain_fluid_orchestrator），静态证据链必须对齐该表，
        否则会把「经别名真实装配」的组件误判为幽灵。
        """
        path = os.path.join(
            SRC_DIR, "common", "L2_0_tools", "connectors", "module_registry.py"
        )
        aliases: Dict[str, str] = {}
        try:
            src = open(path, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            return aliases
        m = re.search(r"runtime_aliases\s*=\s*\{", src)
        if not m:
            return aliases
        # 截取 { 到配对 } 的子串，ast.literal_eval 还原字典
        depth = 0
        i = src.index("{", m.start())
        start = i
        for j in range(i, len(src)):
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0:
                    blob = src[start:j + 1]
                    break
        else:
            return aliases
        try:
            parsed = ast.literal_eval(blob)
            if isinstance(parsed, dict):
                aliases = {str(k): str(v) for k, v in parsed.items()}
        except Exception as e:
            _logger.debug("_extract_runtime_aliases 操作失败: %s", e)
        return aliases

    def _check_call_specs_resolvable(self):
        """[P 装配闸门扩展 a] call_specs active 条目静态可调用性预检（B 子任务建议①）。

        背景：call_specs.yaml 的 865-1234 行是批量自动生成块，历史上从未校验目标组件
        真实可调用性，产生 19 个幽灵/占位模块（已置 status: disabled 闭环）。本闸门
        在静态期（不导入组件、不启动系统，规则 O）对每个 active 条目做「实现依据」断言：
        目标 module_key 是否能在 src/ 找到真实实现（类/文件/装配挂载点）。

        证据链（任一命中即视为有实现依据，对齐运行时 resolve 的解析路径）：
          1. module_registry 元数据 module_id 精确命中，且 python_path 指向已存在 .py（非 deprecated/pending）；
          2. brain_regions/<key>.yaml 的 component.python_path 指向已存在 .py；
          3. src 下存在与 key 同名的 .py 文件；
          4. CamelCase(key) 是 src 中已定义的类；
          5. key 作为带引号字符串出现在任一 src .py（构造点/注册点）；
          6. key 作为属性挂载点（self./orch./system./model. 点引）出现在任一 src .py；
          7. key 命中 runtime_aliases 别名表，且其规范目标经上述任一证据命中（递归防环）；
          8. 去后缀（_network/_system/_engine 等）后的根 token 被任一 src 类名包含（对齐运行时模糊解析）。

        判定：active 条目八路证据全空，视为「幽灵模块」（enabled 存在但无任何实现依据，
        运行时必然激活失败），报 WARNING（与既有 INFRA-ASM 同档，半废启动拦截）。
        缺 yaml / 读取异常时静默降级跳过（L8）。
        """
        try:
            import yaml
        except Exception:
            print("[P-ASM] 未安装 yaml，跳过 call_specs 静态可调用性预检（L8 降级）")
            return

        cs_path = os.path.join(CONFIGS_DIR, "model", "wiring", "call_specs.yaml")
        if not os.path.exists(cs_path):
            print("[P-ASM] 未找到 call_specs.yaml，跳过 call_specs 静态可调用性预检")
            return
        try:
            with open(cs_path, "r", encoding="utf-8") as fh:
                spec = yaml.safe_load(fh) or {}
        except Exception as e:
            print(f"[P-ASM] call_specs.yaml 读取异常，跳过预检: {e}")
            return
        if not isinstance(spec, dict):
            return

        # ── 建静态证据索引 ──
        # 1) module_registry module_id -> (python_path, status)
        reg_map: Dict[str, tuple] = {}
        reg_dir = os.path.join(CONFIGS_DIR, "model", "module_registry")
        for yf in glob.glob(os.path.join(reg_dir, "**", "*.yaml"), recursive=True):
            try:
                with open(yf, "r", encoding="utf-8") as fh:
                    d = yaml.safe_load(fh) or {}
            except Exception:
                continue
            for mod in (d.get("modules") or []):
                mid = mod.get("module_id")
                if mid and mid not in reg_map:
                    reg_map[mid] = (
                        mod.get("python_path", "") or "",
                        str(mod.get("status", "") or ""),
                        bool(mod.get("deprecated")),
                    )

        # 2) brain_regions -> python_path
        br_map: Dict[str, str] = {}
        for bf in glob.glob(os.path.join(CONFIGS_DIR, "model", "brain_regions", "*.yaml")):
            region = os.path.splitext(os.path.basename(bf))[0]
            try:
                with open(bf, "r", encoding="utf-8") as fh:
                    bd = yaml.safe_load(fh) or {}
            except Exception:
                continue
            pp = (bd.get("component", {}) or {}).get("python_path", "") or ""
            br_map[region] = pp

        # 3)+4)+5)+6) src 文本索引：文件名 stem、类名、全文
        stem_set: Dict[str, str] = {}
        class_names: Set[str] = set()
        src_texts: Dict[str, str] = {}
        for fp in self._python_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                    t = fh.read()
            except OSError:
                continue
            src_texts[fp] = t
            stem_set.setdefault(os.path.splitext(os.path.basename(fp))[0], fp)
            try:
                tree = ast.parse(t)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    class_names.add(node.name)

        runtime_aliases = self._extract_runtime_aliases()
        # 类名归一化小写集合（用于第 8 路模糊根 token 命中）
        norm_classes = {
            re.sub(r"[^a-z0-9]", "", c.lower()) for c in class_names
        }

        def _pp_exists(pp: str) -> bool:
            if not pp or pp.startswith("_UNAVAILABLE_"):
                return False
            return os.path.exists(os.path.join(SRC_DIR, pp.replace(".", os.sep) + ".py"))

        def _evidence(key: str, seen: frozenset) -> bool:
            if not key or key in seen:
                return False
            seen = seen | {key}
            # 1 registry 精确
            if key in reg_map:
                pp, st, dep = reg_map[key]
                if not dep and st != "pending_implementation" and _pp_exists(pp):
                    return True
            # 2 brain_region 精确
            if key in br_map and _pp_exists(br_map[key]):
                return True
            # 3 同名 .py
            if key in stem_set:
                return True
            # 4 CamelCase 类
            camel = "".join(
                p.capitalize() for p in key.replace("-", "_").split("_") if p
            )
            if camel in class_names:
                return True
            # 5 带引号字符串引用 / 6 属性挂载点
            qpat = re.compile(r'["\']%s["\']' % re.escape(key))
            apat = re.compile(r"(?:self|orch|system|model)\.%s\b" % re.escape(key))
            for t in src_texts.values():
                if qpat.search(t) or apat.search(t):
                    return True
            # 7 运行时别名（递归）
            if key in runtime_aliases:
                if _evidence(runtime_aliases[key], seen):
                    return True
            # 8 去后缀根 token 模糊命中类名（对齐运行时模糊解析）
            root = re.sub(r"(_network|_system|_engine|_model|_processor|_controller|_orchestrator)$", "", key)
            root_norm = re.sub(r"[^a-z0-9]", "", root.lower())
            if len(root_norm) >= 3:
                for nc in norm_classes:
                    if root_norm in nc:
                        return True
            return False

        # ── 遍历 active 条目，收集幽灵 ──
        ghosts = []
        active_count = 0
        disabled_count = 0
        for key, entries in spec.items():
            lst = entries if isinstance(entries, list) else [entries]
            actives = [
                e for e in lst
                if isinstance(e, dict) and e.get("status", "active") == "active"
            ]
            if actives:
                active_count += 1
            else:
                disabled_count += 1
            if not actives:
                continue
            if not _evidence(str(key), frozenset()):
                ghosts.append(str(key))

        for g in ghosts:
            self.report.add(AuditIssue(
                rule_id="CALLSPEC-GHOST",
                severity="WARNING",
                category="基础结构装配",
                file=os.path.relpath(cs_path, PROJECT_ROOT),
                line=self._find_token_line(cs_path, g),
                message=(
                    f"call_specs active 条目「{g}」无实现依据：registry/brain_region/同名文件/"
                    f"类名/代码引用/属性挂载/运行时别名八路静态证据全空，运行时必然激活失败"
                ),
                suggestion=(
                    "核对目标组件是否真实实现并装配：有实现则补注册/别名/挂载；"
                    "确为占位则加 status: disabled（对齐 B 子任务闭环口径）"
                ),
            ))

        print(
            f"[P-ASM] call_specs 静态可调用性预检: {active_count} active / "
            f"{disabled_count} disabled，{len(ghosts)} 个无实现依据（幽灵）"
        )
        if ghosts:
            print(f"[P-ASM]   幽灵条目: {', '.join(ghosts)}")

    def _check_preload_assembly_evidence(self):
        """[P 装配闸门扩展 b] 预加载装配证据残留扫描（A 子任务闭环防回归）。

        背景：16 个需活依赖组件（workflow_step_* 等）已从「requires_injection 待脑侧注入」
        重分类为「external_declaration 外部引擎声明」——脑装配器从不注入，由各自专属引擎构造。
        本闸门静态扫描组件注册表真实现 component_registry.py 源码（P499 下沉后），
        防两种残留：
          1. 旧标签 requires_injection 重新作为返回状态泄漏（=又把外部组件当成待注入，
             制造「装配器承诺注入但实际不注入」的静默缺陷）；
          2. external_declaration 白名单分支或聚合 INFO 行被改没（闭环代码回退）。
        纯读源码，不导入注册表、不预加载、不启动系统（规则 O）。
        """
        # P499：外部引擎声明机制已下沉到 common/L4_0_engines/system/component_registry.py，
        # whole_brain/assembler/registry.py 仅为 re-export 壳，故扫描真实现文件。
        reg_py = os.path.join(
            SRC_DIR, "common", "L4_0_engines", "system", "component_registry.py"
        )
        if not os.path.exists(reg_py):
            print("[P-ASM] 未找到 component_registry.py，跳过预加载证据残留扫描")
            return
        try:
            lines = open(reg_py, "r", encoding="utf-8", errors="ignore").read().splitlines()
        except OSError:
            return

        # 去掉整行注释后再找旧标签，避免把历史说明注释误判为泄漏
        code_lines = [ln for ln in lines if not ln.lstrip().startswith("#")]
        code = "\n".join(code_lines)

        # 1) 旧状态标签 requires_injection 残留在代码（非注释）中即告警
        residual = re.search(r"[\"']requires_injection[\"']", code)
        if residual:
            self.report.add(AuditIssue(
                rule_id="PRELOAD-RESIDUE",
                severity="WARNING",
                category="基础结构装配",
                file=os.path.relpath(reg_py, PROJECT_ROOT),
                line=1,
                message=(
                    "预加载状态残留旧标签 requires_injection：又把外部引擎声明组件当成"
                    "「待脑侧注入」，将重现「装配器承诺注入但实际不注入」的静默缺陷（A 子事故）"
                ),
                suggestion=(
                    "恢复 external_declaration 重分类：TypeError 需活依赖分支返回 "
                    "external_declaration: 前缀并聚合 INFO，禁止 requires_injection 作为返回状态"
                ),
            ))

        # 2) external_declaration 闭环结构必须存在
        if "external_declaration:" not in code or "external_decls" not in code:
            self.report.add(AuditIssue(
                rule_id="PRELOAD-STRUCT",
                severity="WARNING",
                category="基础结构装配",
                file=os.path.relpath(reg_py, PROJECT_ROOT),
                line=1,
                message=(
                    "预加载 external_declaration 闭环结构缺失：未找到 external_declaration 前缀"
                    "或 external_decls 聚合行，A 子任务的「外部引擎声明」重分类疑似回退"
                ),
                suggestion=(
                    "恢复 _preload_single 的 TypeError 外部声明分支与 preload_all 末尾聚合 INFO"
                ),
            ))

        bad = len(self.report.get_by_category("基础结构装配")) and \
            len([i for i in self.report.get_by_category("基础结构装配")
                 if i.rule_id in ("PRELOAD-RESIDUE", "PRELOAD-STRUCT")])
        print(f"[P-ASM] 预加载装配证据残留扫描: {bad} 个问题（0=外部声明闭环完好）")

    def audit(self) -> AuditReport:
        """执行完整审查"""
        print("[P145] 开始架构审查...")

        # 1. 加载已注册模块
        self._load_registered_modules()

        # 2. 扫描所有Python文件
        self._scan_python_files()

        # 3. 执行各项检测
        self._check_unregistered_modules()
        self._check_training_islands()
        self._check_standalone_scripts()
        self._check_patch_scripts()
        self._check_backup_training_classes()
        self._check_new_module_directories()
        self._check_output_consumers()  # [P228] 接线消费方校验（制度性根因）
        self._check_code_length()  # [新增] 代码长度检查（规则G）
        self._check_duplicate_class_names()  # [P326] 类名相似度（重复实现）
        self._check_same_dir_same_type_files()  # [P326] 同目录同类型文件（孤岛/冗余）
        self._check_root_directory_whitelist()  # [P360] 根目录白名单检查
        self._check_state_read_boundary()  # [P438 O3] 状态读取边界隔离校验
        self._check_infrastructure_assembly()  # [P488] 基础结构装配校验闸门（规则P）
        self._check_call_specs_resolvable()  # [P] 扩展a：call_specs active 条目静态可调用性预检
        self._check_preload_assembly_evidence()  # [P] 扩展b：预加载 external_declaration 残留扫描
        self._run_gate_checks()  # [GATE] 上线前清理闸门：后门/孤儿入口/静态/字体 + verdict/上报

        print(f"[P145] 审查完成，发现 {len(self.report.issues)} 个问题")
        return self.report

    def _load_registered_modules(self):
        """加载已注册的模块列表"""
        # 扫描module_registry配置目录（P327对齐：权威位置 configs/model/module_registry/）
        registry_dir = os.path.join(CONFIGS_DIR, "model", "module_registry")
        if os.path.exists(registry_dir):
            for root, dirs, files in os.walk(registry_dir):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for f in files:
                    if f.endswith(".yaml") or f.endswith(".yml"):
                        filepath = os.path.join(root, f)
                        try:
                            with open(filepath, "r", encoding="utf-8") as fh:
                                content = fh.read()
                                # 提取模块路径：分片文件用 python_path:，兼容旧 path:
                                # 值为 common.xxx 模块路径，与源码 relpath 转换结果一致
                                paths = re.findall(
                                    r'(?:python_path|path):\s*["\']?([a-zA-Z0-9_.]+)',
                                    content,
                                )
                                self._registered_modules.update(paths)

                                # 同时提取 auto_generated 的 file: 字段
                                # 格式: file: src/common/xxx/yyy.py → common.xxx.yyy
                                file_paths = re.findall(
                                    r'file:\s*["\']?(?:src/)?([a-zA-Z0-9_/]+\.py)["\']?',
                                    content,
                                )
                                for fp in file_paths:
                                    mod = fp.replace("/", ".").replace(".py", "")
                                    self._registered_modules.add(mod)
                        except Exception as e:
                            _logger.debug("_load_registered_modules 操作失败: %s", e)

        print(f"[P145] 已注册模块: {len(self._registered_modules)} 个")

    def _scan_python_files(self):
        """扫描所有Python文件"""
        for root, dirs, files in os.walk(SRC_DIR):
            # 跳过__pycache__和备份目录
            dirs[:] = [d for d in dirs if d != "__pycache__" and "_backup" not in d]
            for f in files:
                if f.endswith(".py"):
                    self._python_files.append(os.path.join(root, f))

        print(f"[P145] Python文件: {len(self._python_files)} 个")

    def _check_unregistered_modules(self):
        """检测未注册的模块"""
        # 检测包含class定义的文件，检查是否注册
        for filepath in self._python_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()

                # 检测是否有主要类定义
                if re.search(r'^class\s+\w+', content, re.MULTILINE):
                    # 转换为模块路径
                    rel_path = os.path.relpath(filepath, SRC_DIR)
                    module_path = rel_path.replace(os.sep, ".").replace(".py", "")

                    # 检查是否注册（模糊匹配）
                    is_registered = any(
                        module_path.endswith(reg) or reg.endswith(module_path)
                        for reg in self._registered_modules
                    )

                    if not is_registered and "test" not in module_path.lower():
                        # 只报告L3以上层级的模块
                        if module_path.count(".") >= 2:
                            # L0/L1/L2/L3 为基础设施层（外部适配/类型定义/工具函数/框架基类），
                            # 通过 import 使用、不经 ComponentRegistry 实例化，不报注册缺失
                            _seg = module_path.split(".")
                            _layer = _seg[1] if len(_seg) > 1 else ""
                            if not _layer.startswith(("L0_0_", "L1_0_", "L2_0_", "L3_0_")):
                                # 非组件文件：Mixin/类型定义/上下文/指标/补丁/检查工具，
                                # 这些文件里的 class 被继承或作为数据结构使用，不是独立组件
                                _last = _seg[-1]
                                if _last.endswith(NON_COMPONENT_FILE_SUFFIXES):
                                    continue
                                # __init__ 包入口、下划线开头的工具文件，不是独立组件
                                if _last == "__init__" or _last.startswith("_"):
                                    continue
                                # 顶层目录（whole_brain/systems）是主系统层，不经 ComponentRegistry
                                if not module_path.startswith("common."):
                                    continue
                                # 类名级别过滤：文件里所有 class 都是数据类/配置类/Mixin/私有类，
                                # 则不是独立业务组件，不报注册缺失
                                if not _extract_real_classes(content):
                                    continue
                                # 服务/客户端/工具类（worker 客户端/设备桥/向量库/互操作桥等），
                                # 经直接 import 单例消费、不经 ComponentRegistry，不报注册缺失
                                if _is_service_utility(content):
                                    continue
                                self.report.add(AuditIssue(
                                    rule_id="REG-001",
                                    severity="ERROR",
                                    category="注册缺失",
                                    file=filepath,
                                    line=1,
                                    message=f"模块未注册到module_registry: {module_path}",
                                    suggestion="在configs/model/module_registry/中注册，并同步更新 quick_reference.yaml",
                                ))
            except Exception as e:
                _logger.debug("_check_unregistered_modules 操作失败: %s", e)

    def _check_training_islands(self):
        """检测训练孤岛（自带trainer的组件）"""
        training_classes = []
        for filepath in self._python_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()

                # 检测Trainer/TrainingEngine类
                matches = re.finditer(r'^class\s+(\w*(?:Trainer|TrainingEngine|Train)\w*)', content, re.MULTILINE)
                for match in matches:
                    class_name = match.group(1)
                    line_no = content[:match.start()].count("\n") + 1

                    # 排除误报：类型/结果/指标/配置/Mixin基类，只留真训练器
                    if self._is_false_positive_trainer(class_name):
                        continue

                    # [P346] 排除已接入 TrainableComponent 的类
                    if self._implements_trainable_interface(content):
                        continue

                    # 排除核心训练引擎
                    rel_path = os.path.relpath(filepath, PROJECT_ROOT).replace("\\", "/")
                    is_core = any(core in rel_path for core in [
                        "whole_brain/training_engine.py",
                        "L3_0_base/base/trainer",
                        "L2_0_tools/training/train_system",
                    ])

                    # L2 工具层 / L3 基类层的 Trainer 是训练工具/基类，不是业务孤岛
                    is_l2l3 = any(seg in rel_path for seg in [
                        "/L2_0_tools/", "/L3_0_base/",
                    ])

                    if not is_core and not is_l2l3:
                        training_classes.append((filepath, line_no, class_name))
                        self.report.add(AuditIssue(
                            rule_id="TRAIN-001",
                            severity="WARNING",
                            category="训练孤岛",
                            file=filepath,
                            line=line_no,
                            message=f"独立训练类: {class_name}（未接入WholeBrainTrainingEngine）",
                            suggestion="将训练逻辑迁移到WholeBrainTrainingEngine，组件只实现TrainableComponent接口",
                        ))
            except Exception as e:
                _logger.debug("_check_training_islands 操作失败: %s", e)

        self.report.stats["training_classes"] = len(training_classes)
        print(f"[P145] 训练孤岛检测: {len(training_classes)} 个独立训练类")

    @staticmethod
    def _is_false_positive_trainer(class_name: str) -> bool:
        """训练孤岛误报过滤：剥离类型/结果/指标/配置/Mixin基类。

        真训练器 = 类名以 Trainer / TrainingEngine 结尾，且不是数据类/接口/Mixin。
        """
        # 只认类名以 Trainer 或 TrainingEngine 结尾的（真正的训练器）
        if not (class_name.endswith("Trainer") or class_name.endswith("TrainingEngine")):
            return True
        # 已知接口/基类/数据类（非训练器）
        known_base = {
            "TrainableComponent", "TrainableModule",
        }
        if class_name in known_base:
            return True
        return False

    @staticmethod
    def _implements_trainable_interface(content: str) -> bool:
        """[P346] 检查文件是否实现了 TrainableComponent 接口"""
        # 只要有 train_step 方法定义，就算接入了统一训练接口
        # get_trainable_params 通常从基类继承，静态检测看不到
        return bool(re.search(r'def\s+train_step\s*\(', content))

    def _check_standalone_scripts(self):
        """检测独立验证脚本"""
        if os.path.exists(SCRIPTS_DIR):
            for f in os.listdir(SCRIPTS_DIR):
                if re.match(r'P\d+_verify.*\.py', f):
                    filepath = os.path.join(SCRIPTS_DIR, f)
                    self.report.add(AuditIssue(
                        rule_id="SCRIPT-001",
                        severity="INFO",
                        category="脚本泛滥",
                        file=filepath,
                        line=1,
                        message=f"独立验证脚本: {f}",
                        suggestion="将验证逻辑集成到核心测试框架，删除独立脚本",
                    ))

    def _check_patch_scripts(self):
        """检测补丁脚本"""
        if os.path.exists(SCRIPTS_DIR):
            for f in os.listdir(SCRIPTS_DIR):
                if re.match(r'P\d+_patch.*\.py', f):
                    filepath = os.path.join(SCRIPTS_DIR, f)
                    self.report.add(AuditIssue(
                        rule_id="SCRIPT-002",
                        severity="WARNING",
                        category="脚本泛滥",
                        file=filepath,
                        line=1,
                        message=f"补丁脚本: {f}（应使用Edit工具直接修改）",
                        suggestion="补丁执行后应立即删除，核心代码修改必须通过Edit工具",
                    ))

    def _check_backup_training_classes(self):
        """检测备份目录中的训练类"""
        for filepath in self._python_files:
            if "_backup" in filepath or "_archive" in filepath:
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()
                    if re.search(r'class\s+\w*(?:Trainer|TrainingEngine)', content):
                        self.report.add(AuditIssue(
                            rule_id="BACKUP-001",
                            severity="INFO",
                            category="训练孤岛",
                            file=filepath,
                            line=1,
                            message="备份目录中存在训练类",
                            suggestion="清理备份目录，或确认这些代码已迁移到核心系统",
                        ))
                except Exception as e:
                    _logger.debug("_check_backup_training_classes 操作失败: %s", e)

    def _check_new_module_directories(self):
        """检测新增模块目录"""
        l3_base = os.path.join(SRC_DIR, "common", "L3_0_base")
        if os.path.exists(l3_base):
            # 核心模块目录（白名单）
            # 与 PROJECT_RULES.md §3.1 扩展点表 / §九关键路径、quick_reference.yaml 对齐
            core_dirs = {
                "base", "closed", "cognitive", "compute", "config",
                "feedback", "hardware", "immutable", "inference",
                "inter_system_communication", "loop", "mixins",
                "models_base", "models_cognitive", "models_multimodal",
                "models_neural", "models_snn", "models_transformer",
                "model_mgmt", "omni", "os_abstraction", "perception",
                "quant", "render", "runtime",
                "stc", "train", "unified", "validator", "vision_core",
            }
            for d in os.listdir(l3_base):
                dirpath = os.path.join(l3_base, d)
                if os.path.isdir(dirpath) and d not in core_dirs and not d.startswith("__"):
                    self.report.add(AuditIssue(
                        rule_id="MODULE-001",
                        severity="WARNING",
                        category="独立模块",
                        file=dirpath,
                        line=1,
                        message=f"新增模块目录: {d}（需确认是否已注册和集成）",
                        suggestion="确认该模块已注册到module_registry并集成到核心系统",
                    ))

    def _check_output_consumers(self):
        """[P228] 检测 wiring.output_targets 声明是否有消费方（WIRE-001）

        制度性根因：config 的 output_targets 只是声明，声明了却无人消费
        也不会报错、不崩溃，属于只能靠人工审计发现的静默缺陷
        （P227 的 vocal_params 事故即因此长期静默）。

        数据流事实（复用既有机制，不重造）：
          - brain_region_loader._bind_shared_latent：以 region_name + output_targets
            作为 SharedLatentSpace 的写入 key；
          - 消费方即「其他脑区 wiring.input_sources 中声明了该 target」，
            或「生产者文件之外的代码以带引号字符串直接引用该 target」。

        判定：某脑区声明的 output_target 若同时满足
          (1) 未出现在任何脑区的 wiring.input_sources；
          (2) 在生产者文件之外无任何 .py 带引号引用；
        则视为「无消费方的声明」，报 CRITICAL（阻断，暴露接线欠债，
        基线清零后升级为硬门禁以防回归——呼应 P228 §六 item 2 / P229 §六 item 3）。

        L8：任意步骤失败（缺 yaml / 缺配置目录 / 读取异常）静默降级，跳过本项。
        """
        try:
            import yaml
        except Exception:
            print("[P228] 未安装 yaml，跳过接线消费方检查（L8 降级）")
            return

        regions_dir = os.path.join(CONFIGS_DIR, "model", "brain_regions")
        if not os.path.isdir(regions_dir):
            print("[P228] 未找到 configs/model/brain_regions，跳过接线消费方检查")
            return

        # 1. 解析所有脑区配置，收集 input_sources 与 output_targets
        declared_inputs: Set[str] = set()
        region_outputs = []  # (region, cfg_file, output_token, producer_file)
        for cfg_file in sorted(glob.glob(os.path.join(regions_dir, "*.yaml"))):
            try:
                with open(cfg_file, "r", encoding="utf-8") as fh:
                    cfg = yaml.safe_load(fh) or {}
            except Exception:
                continue
            region = os.path.splitext(os.path.basename(cfg_file))[0]
            wiring = cfg.get("wiring", {}) or {}
            component = cfg.get("component", {}) or {}
            pypath = component.get("python_path", "") or ""
            producer_file = os.path.abspath(
                os.path.join(SRC_DIR, pypath.replace(".", os.sep) + ".py")
            ) if pypath else ""

            for source in (wiring.get("input_sources") or []):
                if isinstance(source, str):
                    declared_inputs.add(source)
            for target in (wiring.get("output_targets") or []):
                if isinstance(target, str):
                    region_outputs.append((region, cfg_file, target, producer_file))

        if not region_outputs:
            print("[P228] 未发现 output_targets 声明，跳过接线消费方检查")
            return

        # 2. 建立源码索引（用于「生产者文件外引用」判定）
        src_text: Dict[str, str] = {}
        for filepath in self._python_files:
            try:
                with open(filepath, "r", encoding="utf-8") as fh:
                    src_text[os.path.abspath(filepath)] = fh.read()
            except Exception as e:
                _logger.debug("_check_output_consumers 操作失败: %s", e)

        def has_external_ref(token: str, producer_file: str) -> bool:
            """生产者文件之外是否有 .py 以带引号字符串引用该 token"""
            pattern = re.compile(r'["\']%s["\']' % re.escape(token))
            for abs_path, text in src_text.items():
                if producer_file and abs_path == producer_file:
                    continue
                if pattern.search(text):
                    return True
            return False

        # 3. 判定无消费方的产出声明
        orphans = []
        for region, cfg_file, target, producer_file in region_outputs:
            if target in declared_inputs:
                continue
            if has_external_ref(target, producer_file):
                continue
            orphans.append((region, cfg_file, target))

        # 4. 逐条报告（CRITICAL，阻断）
        for region, cfg_file, target in orphans:
            self.report.add(AuditIssue(
                rule_id="WIRE-001",
                severity="CRITICAL",
                category="接线声明",
                file=cfg_file,
                line=self._find_token_line(cfg_file, target),
                message=(
                    f"脑区 {region} 的 output_target '{target}' 无消费方"
                    f"（未出现在任何 input_sources，且生产者文件外无代码引用）"
                ),
                suggestion=(
                    "在消费侧补齐 wiring.input_sources 或代码引用；"
                    "若确为终态产出则从 output_targets 移除（呼应 P227 制度性根因）"
                ),
            ))

        self.report.stats["orphan_output_targets"] = len(orphans)
        print(
            f"[P228] 接线消费方检查: {len(orphans)}/{len(region_outputs)} 个产出声明无消费方"
        )
        for region, cfg_file, target in orphans:
            rel = os.path.relpath(cfg_file, PROJECT_ROOT)
            print(f"[P228]   [{region}] {target}  ({rel})")

    @staticmethod
    def _find_token_line(filepath: str, token: str) -> int:
        """在配置文件中定位 token 出现的行号（失败回落为 1）"""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                for i, line in enumerate(f, 1):
                    if token in line:
                        return i
        except Exception as e:
            _logger.debug("_find_token_line 操作失败: %s", e)
        return 1

    # ════════════════════════════════════════════════════════════════════
    # [GATE] 上线前清理闸门（AI 编程上线前清理，可自动执行的硬闸门）
    #
    # 四类规则（独立 GATE- rule_id）：
    #   GATE-DEBUG-BACKDOOR   CRITICAL 生产路径上的 test/mock/debug 可调用入口
    #   GATE-BACKEND-ORPHAN   三分类：url_map 在册→剔除；在册但流量确认零命中→WARNING
    #                          冗余；url_map 无且静态无引用→CRITICAL 真孤儿；证据缺失→
    #                          WARNING 静态待确认（不阻断、不误判）
    #   GATE-ORPHAN-STATIC    WARNING  前端/移动 assets 中未被引用的静态资源（待确认隔离）
    #   GATE-FONT-LICENSE     WARNING  字体缺授权登记或未被引用（待确认，不自动删）
    # 判定：任一 GATE CRITICAL → verdict=fail；上报复用 AuxReportSink，sink 异常不阻断。
    # ════════════════════════════════════════════════════════════════════

    _GATE_DEBUG_TOKENS = ("test", "mock", "debug")
    _GATE_DEFAULT_EXCLUDE = [
        "tests", "backups", "services/third_party", "node_modules", "dist",
        "build", ".dart_tool", "vendor", ".idea", "example", "flutter",
        "__pycache__", "_backup", "_legacy", "_archive",
    ]
    _GATE_ROUTE_RE = re.compile(
        r'@(\w+(?:\.\w+)?)\.route\(\s*["\']([^"\']+)["\']'
        r'|@(\w+(?:\.\w+)?)\.(?:get|post|put|delete|websocket|ws)\(\s*["\']([^"\']+)["\']'
    )
    _GATE_DEF_RE = re.compile(r'^def\s+(\w+)\s*\(')
    # 文件内自建 Flask 实例（独立 app，非挂载到主壳的蓝图/路由模块）
    _GATE_SELF_FLASK_RE = re.compile(r"^\s*\w+\s*=\s*Flask\(")

    # ── 配置加载 ──────────────────────────────────────────────────────

    def _gate_load_config(self) -> Dict[str, Any]:
        """加载 launch_gate 配置（路由加载优先，异常回落内置默认；测试可直接覆盖）。"""
        if self._gate_cfg:
            return self._gate_cfg
        cfg: Dict[str, Any] = {}
        if isinstance(self._gate_cfg_override, dict):
            cfg = dict(self._gate_cfg_override)
        else:
            try:
                if SRC_DIR not in sys.path:
                    sys.path.insert(0, SRC_DIR)
                from common.L3_0_base.config.config_router import load_yaml_config
                raw = load_yaml_config("launch_gate", required=False) or {}
                nested = raw.get("gate") if isinstance(raw, dict) else None
                cfg = dict(nested) if isinstance(nested, dict) else (
                    dict(raw) if isinstance(raw, dict) else {})
            except Exception as exc:  # noqa: BLE001 — 配置缺失/路由异常走默认，不阻断审计
                _logger.debug("[GATE] launch_gate 配置加载失败，使用内置默认: %s", exc)
                cfg = {}
        cfg.setdefault("exclude_dirs", list(self._GATE_DEFAULT_EXCLUDE))
        cfg.setdefault("backend", {})
        cfg.setdefault("static", {})
        cfg.setdefault("fonts", {})
        self._gate_cfg = cfg
        return cfg

    @staticmethod
    def _gate_excluded(rel_path: str, exclude_dirs: List[str]) -> bool:
        """相对路径命中任一排除目录片段即排除。"""
        parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
        for ex in exclude_dirs:
            seg = str(ex).replace("\\", "/").strip("/")
            if seg and seg in parts:
                return True
        return False

    def _gate_load_call_methods(self) -> Set[str]:
        """从 call_specs.yaml 收集已登记的 call_method 集合（孤儿入口判定依据之一）。"""
        if self._gate_call_methods:
            return self._gate_call_methods
        methods: Set[str] = set()
        cs_path = os.path.join(CONFIGS_DIR, "model", "wiring", "call_specs.yaml")
        try:
            import yaml
            with open(cs_path, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            for _key, entries in data.items():
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict) and entry.get("call_method"):
                            methods.add(str(entry["call_method"]))
        except Exception as exc:  # noqa: BLE001
            _logger.debug("[GATE] call_specs 读取失败: %s", exc)
        self._gate_call_methods = methods
        return methods

    # ── 运行期路由证据（url_map 快照 / 可选 live import）──────────────────

    @staticmethod
    def _gate_missing_evidence() -> Dict[str, Any]:
        return {"status": "missing", "rules": set(), "endpoints": set(),
                "hits": None, "source": "none", "rule_count": 0}

    def _gate_load_runtime_evidence(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """加载运行期路由权威表。

        优先读配置指向的启动后 url_map 快照；快照缺失/不可解析 → evidence=missing，
        结论降级为「仅静态待确认」，禁止用空表冒充「无路由」而误判 CRITICAL。
        live_import 默认关闭（导入 app 模块可能触发前端自动构建/线程等副作用）。
        """
        be = cfg.get("backend", {}) or {}
        rt = be.get("runtime_evidence", {}) or {}
        if not rt.get("enabled", True):
            missing = self._gate_missing_evidence()
            missing["source"] = "disabled"
            self._gate_runtime = missing
            return missing

        evidence: Optional[Dict[str, Any]] = None
        snap_rel = rt.get("url_map_snapshot")
        if snap_rel:
            snap_path = self._gate_resolve_root(str(snap_rel))
            try:
                from common.L2_0_tools.connectors.url_map_snapshot import load_snapshot
                evidence = load_snapshot(snap_path)
            except Exception as exc:  # noqa: BLE001 — 连接器不可用 → 降级
                _logger.debug("[GATE] url_map 快照连接器加载失败: %s", exc)
                evidence = None

        apps = rt.get("apps") or []
        if (evidence is None or evidence.get("status") != "available") \
                and rt.get("live_import") and apps:
            evidence = self._gate_live_import_apps(apps)

        self._gate_runtime = evidence or self._gate_missing_evidence()
        return self._gate_runtime

    def _gate_load_app_evidence(self, cfg: Dict[str, Any]) -> None:
        """加载各独立 Flask app 自身的 url_map 快照证据（配置驱动，逐 app 容错）。

        与主壳 ``url_map_snapshot`` 平行：``backend.runtime_evidence.app_snapshots``
        声明哪些自建 app 走自身快照对账；未声明的生产者维持现状安全跳过。
        单 app 快照缺失/不可解析 → 证据表记为 missing，不阻断其余；runtime 证据
        整体关闭时跳过。
        """
        self._gate_app_runtime = {}
        be = cfg.get("backend", {}) or {}
        rt = be.get("runtime_evidence", {}) or {}
        if not rt.get("enabled", True):
            return
        entries = rt.get("app_snapshots")
        if not isinstance(entries, list) or not entries:
            return
        try:
            from common.L2_0_tools.connectors.url_map_snapshot import load_snapshot
        except Exception as exc:  # noqa: BLE001 — 连接器不可用 → 全部按缺失降级
            _logger.debug("[GATE] app 快照连接器加载失败: %s", exc)
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            producer_rel = str(entry.get("producer") or "")
            snap_rel = str(entry.get("snapshot") or "")
            if not producer_rel or not snap_rel:
                continue
            try:
                producer_abs = os.path.normpath(os.path.abspath(
                    self._gate_resolve_root(producer_rel)))
                snap_path = self._gate_resolve_root(snap_rel)
                self._gate_app_runtime[producer_abs] = load_snapshot(snap_path)
            except Exception as exc:  # noqa: BLE001 — 单 app 失败不阻断其余
                _logger.debug("[GATE] app 快照加载失败 %s: %s", producer_rel, exc)

    def _gate_live_import_apps(self, apps: List[Dict[str, str]]) -> Dict[str, Any]:
        """可选：直接导入配置声明的 app 模块读取 url_map（默认关闭，逐 app 容错）。"""
        rules: Set[str] = set()
        endpoints: Set[str] = set()
        loaded = 0
        try:
            from common.L2_0_tools.connectors.url_map_snapshot import (
                iter_app_rules, normalize_rule)
            import importlib
            for spec in apps:
                if not isinstance(spec, dict):
                    continue
                mod_name = str(spec.get("module", ""))
                attr = str(spec.get("attribute", "app"))
                if not mod_name:
                    continue
                try:
                    if SRC_DIR not in sys.path:
                        sys.path.insert(0, SRC_DIR)
                    module = importlib.import_module(mod_name)
                    app = getattr(module, attr, None)
                    if app is None:
                        continue
                    for entry in iter_app_rules(app):
                        if entry["rule"]:
                            rules.add(normalize_rule(entry["rule"]))
                        if entry["endpoint"]:
                            endpoints.add(entry["endpoint"])
                    loaded += 1
                except Exception as exc:  # noqa: BLE001 — 单 app 失败不阻断其余
                    _logger.debug("[GATE] live import %s 失败: %s", mod_name, exc)
        except Exception as exc:  # noqa: BLE001
            _logger.debug("[GATE] live import 不可用: %s", exc)
        if not rules:
            return self._gate_missing_evidence()
        return {"status": "available", "rules": rules, "endpoints": endpoints,
                "hits": None, "source": "live_import", "rule_count": len(rules)}

    def _gate_runtime_match(self, route: Dict[str, Any], rt: Dict[str, Any]) -> bool:
        """静态路由是否出现在运行期 url_map（归一化路径或 endpoint/handler 后缀匹配）。"""
        if rt.get("status") != "available":
            return False
        try:
            from common.L2_0_tools.connectors.url_map_snapshot import normalize_rule
        except Exception:  # noqa: BLE001
            normalize_rule = lambda s: s  # type: ignore[assignment]
        norm = normalize_rule(route["path"])
        if norm in rt.get("rules", set()):
            return True
        handler = route.get("handler") or ""
        endpoints = rt.get("endpoints", set())
        if handler:
            if handler in endpoints:
                return True
            if any(ep.split(".")[-1] == handler for ep in endpoints):
                return True
        return False

    def _gate_traffic_confirmed_zero(self, route: Dict[str, Any],
                                     rt: Dict[str, Any]) -> bool:
        """流量证据源在场且该端点确认为零命中才返回 True。

        计数表缺失/无该端点记录 → 返回 False（无数据 ≠ 零流量，禁止据此造冗余 WARNING）。
        """
        hits = rt.get("hits")
        if not isinstance(hits, dict):
            return False
        handler = route.get("handler") or ""
        path = route["path"]
        try:
            from common.L2_0_tools.connectors.url_map_snapshot import normalize_rule
            norm = normalize_rule(path)
        except Exception:  # noqa: BLE001
            norm = path
        for key in (handler, path, norm):
            if key and key in hits:
                try:
                    return int(hits[key]) == 0
                except (TypeError, ValueError):
                    return False
        if handler:
            for ep, count in hits.items():
                if str(ep).split(".")[-1] == handler:
                    try:
                        return int(count) == 0
                    except (TypeError, ValueError):
                        return False
        return False

    # ── 后端入口提取 ───────────────────────────────────────────────────

    def _gate_extract_routes(self, py_files: List[str]) -> List[Dict[str, Any]]:
        """扫描 .py 中的路由装饰器，紧随其后的 def 作为 handler；记录蓝图对象名。

        同时标记文件内自建 Flask 实例的生产者：其路由注册在独立 app 上，
        主壳 url_map 快照不覆盖它，不参与主快照的双证据孤儿判定。
        """
        routes: List[Dict[str, Any]] = []
        self._gate_self_app = set()
        for filepath in py_files:
            try:
                with open(filepath, "r", encoding="utf-8") as fh:
                    lines = fh.readlines()
            except Exception:
                continue
            if any(self._GATE_SELF_FLASK_RE.match(ln) for ln in lines):
                self._gate_self_app.add(os.path.abspath(filepath))
            pending: Optional[Dict[str, str]] = None
            for i, line in enumerate(lines, 1):
                m = self._GATE_ROUTE_RE.search(line)
                if m:
                    bp = m.group(1) or m.group(3) or ""
                    path = m.group(2) or m.group(4) or ""
                    pending = {"file": filepath, "line": i, "path": path,
                               "handler": "", "blueprint": bp}
                    continue
                if pending is not None:
                    stripped = line.strip()
                    d = self._GATE_DEF_RE.match(stripped)
                    if d:
                        pending["handler"] = d.group(1)
                        routes.append(pending)
                        pending = None
                    elif stripped and not stripped.startswith("#"):
                        pending = None
        return routes

    @classmethod
    def _gate_has_debug_token(cls, path: str, handler: str) -> bool:
        """按路径/命名分段匹配 test/mock/debug 标记（避免 latest 这类子串误命中）。"""
        def _segments(text: str) -> List[str]:
            return [s for s in re.split(r"[/_\-.\s]+", text.lower()) if s]
        segs = set(_segments(path)) | set(_segments(handler))
        return any(t in segs for t in cls._GATE_DEBUG_TOKENS)

    def _gate_build_corpus(self, cfg: Dict[str, Any]) -> List[tuple]:
        """下游消费引用语料：其余 .py 源码 + client 前端/移动工程 + 配置接线声明。

        覆盖 web JS/HTML、mobile dart、Electron 客户端与 configs UI/接线 yaml；
        排除依赖/构建/备份目录。返回 (绝对路径, 文本) 列表。
        """
        corpus: List[tuple] = []
        exclude = cfg.get("exclude_dirs", [])
        ref_ext = set(cfg.get("static", {}).get(
            "reference_extensions", [".html", ".js", ".css", ".dart", ".json", ".yaml", ".yml"]))

        def _add_file(fp: str) -> None:
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                    corpus.append((os.path.abspath(fp), fh.read()))
            except Exception:
                return

        # 1) 其余 Python 源码
        for fp in self._python_files:
            _add_file(fp)

        # 2) client/ 下前端/移动/Electron 源文本
        client_root = os.path.join(PROJECT_ROOT, "client")
        if os.path.isdir(client_root):
            for root, dirs, files in os.walk(client_root):
                dirs[:] = [d for d in dirs if not self._gate_excluded(
                    os.path.relpath(os.path.join(root, d), PROJECT_ROOT), exclude)]
                for f in files:
                    if os.path.splitext(f)[1].lower() in ref_ext:
                        _add_file(os.path.join(root, f))

        # 3) configs/ 接线与 UI 组件声明（路由路径可能在 yaml 中登记消费方）
        if os.path.isdir(CONFIGS_DIR):
            for root, dirs, files in os.walk(CONFIGS_DIR):
                dirs[:] = [d for d in dirs if not self._gate_excluded(
                    os.path.relpath(os.path.join(root, d), PROJECT_ROOT), exclude)]
                for f in files:
                    if os.path.splitext(f)[1].lower() in (".yaml", ".yml"):
                        _add_file(os.path.join(root, f))
        return corpus

    def _gate_is_orphan_entry(self, route: Dict[str, Any],
                              call_methods: Set[str], corpus: List[tuple]) -> bool:
        """入口是否零消费：未登记注册表/call_specs，且生产者文件外无路径或 handler 引用。

        蓝图（Blueprint）路由若在其他文件经 ``register_blueprint`` 装配，视为已接线。
        """
        path = route["path"]
        handler = route["handler"]
        if handler and handler in call_methods:
            return False
        rel_mod = os.path.relpath(route["file"], SRC_DIR).replace(os.sep, ".")[:-3]
        if any(rel_mod.endswith(reg) or reg.endswith(rel_mod)
               for reg in self._registered_modules):
            return False
        producer = os.path.abspath(route["file"])
        bp_name = (route.get("blueprint", "") or "").split(".")[-1]
        if bp_name and bp_name not in ("app", "router", "self", "request"):
            register_pat = "register_blueprint(%s" % bp_name
            for abs_path, text in corpus:
                if abs_path == producer:
                    continue
                if register_pat in text:
                    return False
        static_prefix = "/".join(
            seg for seg in path.split("/")
            if not (seg.startswith("<") and seg.endswith(">"))
        )
        dyn_patterns = self._gate_path_ref_patterns(path)
        for abs_path, text in corpus:
            if abs_path == producer:
                continue
            if handler and re.search(r"\b%s\b" % re.escape(handler), text):
                return False
            if path and path in text:
                return False
            if static_prefix and static_prefix != path and static_prefix in text:
                return False
            for pat in dyn_patterns:
                if pat.search(text):
                    return False
        return True

    @staticmethod
    def _gate_path_ref_patterns(path: str) -> List["re.Pattern[str]"]:
        """动态参数路由的引用正则：``<param>`` 段容忍模板拼装写法。

        静态字面比对只能命中 ``/api/models/<model_id>/manifest`` 原样出现，
        而前端/客户端普遍用字符串插值拼 URL（Dart ``'$host/api/models/$id/manifest'``、
        JS ``'/api/models/' + id + '/manifest'``）。参数段因此放宽为「任意不含
        分隔符的片段」，含 ``$``/``{}`` 的模板变量一并命中，避免合格消费方被判孤儿。
        仅对含 ``<param>`` 的路由生成，静态路由仍走精确字面比对。
        """
        segs = [s for s in path.split("/") if s]
        if not any(s.startswith("<") and s.endswith(">") for s in segs):
            return []
        body = "/".join(
            r"[^/\"'`\s]+" if (s.startswith("<") and s.endswith(">")) else re.escape(s)
            for s in segs)
        return [re.compile("/" + body)]

    def _check_gate_backend(self, routes: List[Dict[str, Any]],
                            corpus: List[tuple], cfg: Dict[str, Any]) -> None:
        """后端入口闸门：调试/测试后门（CRITICAL）+ 孤儿入口（CRITICAL/待确认 WARNING）。"""
        backend = cfg.get("backend", {}) or {}
        route_wl = {w.get("path") for w in backend.get("route_whitelist", [])
                    if isinstance(w, dict) and w.get("path")}
        handler_wl = set(backend.get("handler_whitelist", []) or [])
        markers = [str(m).lower() for m in backend.get("degraded_markers", []) or []]
        kind_prefixes = tuple(str(p).lower() for p in backend.get(
            "degraded_kind_prefixes", []) or [])
        exclude = cfg.get("exclude_dirs", [])
        call_methods = self._gate_load_call_methods()

        for route in routes:
            rel = os.path.relpath(route["file"], PROJECT_ROOT)
            if self._gate_excluded(rel, exclude):
                continue
            path = route["path"]
            handler = route["handler"]
            low_path = path.lower()
            low_handler = handler.lower()

            # R 组降级桩 / 显式白名单豁免（Offline/Degraded 正常离线机制不误杀）
            if path in route_wl or handler in handler_wl:
                continue
            if any(m in low_path or m in low_handler for m in markers):
                continue
            if kind_prefixes and low_handler.startswith(kind_prefixes):
                continue

            if self._gate_has_debug_token(path, handler):
                self.report.add(AuditIssue(
                    rule_id="GATE-DEBUG-BACKDOOR",
                    severity="CRITICAL",
                    category="上线闸门-后端入口",
                    file=route["file"],
                    line=route["line"],
                    message=f"生产路径入口命中调试/测试后门标记: {path} (handler={handler})",
                    suggestion=("确认是否为上线残留的 test/mock/debug 入口；若为 R 组降级桩"
                                "请登记到 backend.route_whitelist/degraded_markers，否则移除或收口到 tests/"),
                ))
                continue

            # 非 /api/ 路径为页面/静态资源入口（HTML 页面、静态回退），不作为 API 孤儿判定
            if not path.startswith("/api/"):
                continue

            # 独立 Flask app（文件内自建实例，独立端口/进程）：其路由注册在自身 app 上。
            # 已在 app_snapshots 配置自身快照的生产者 → 用该 app 证据走同一套三分类；
            # 未配置 → 维持现状安全跳过（主壳快照不覆盖，不得据此判孤儿）。
            if os.path.abspath(route["file"]) in self._gate_self_app:
                producer_abs = os.path.normpath(os.path.abspath(route["file"]))
                app_rt = self._gate_app_runtime.get(producer_abs)
                if app_rt is None:
                    continue
                if not self._gate_is_orphan_entry(route, call_methods, corpus):
                    continue
                self._gate_report_orphan_evidence(route, app_rt)
                continue

            if not self._gate_is_orphan_entry(route, call_methods, corpus):
                continue

            # ── 运行期证据三分类对账（主壳证据表）─────────────────────────
            self._gate_report_orphan_evidence(route, self._gate_runtime)

    def _gate_report_orphan_evidence(self, route: Dict[str, Any],
                                     rt: Dict[str, Any]) -> None:
        """运行期证据三分类对账（主壳 / 独立 app 共用同一套语义）。

        类1：url_map 在册真注册 → 剔除；在册且流量确认零命中 → 冗余 WARNING。
        类2：url_map 无登记 + 静态无引用 → 双证据闭合真孤儿 CRITICAL。
        证据缺失：仅静态待确认 WARNING，禁止用空表误判 CRITICAL。
        """
        path = route["path"]
        handler = route["handler"]
        dynamic = "<" in path and ">" in path
        dyn_tag = "动态参数，" if dynamic else ""
        in_map = self._gate_runtime_match(route, rt)

        if rt.get("status") == "available":
            if in_map:
                # 类1：url_map 在册真注册 → 剔除不报错；仅当流量证据在场且确认零命中，
                # 才按类3「注册但无流量」冗余 WARNING 提示（非安全洞，不阻断）。
                if self._gate_traffic_confirmed_zero(route, rt):
                    self.report.add(AuditIssue(
                        rule_id="GATE-BACKEND-ORPHAN",
                        severity="WARNING",
                        category="上线闸门-后端入口",
                        file=route["file"],
                        line=route["line"],
                        message=(f"后端入口 {path} 已在 url_map 注册但流量证据确认零命中"
                                 f"（冗余，非安全洞，不阻断）: handler={handler}"),
                        suggestion=("确认是否为遗留未用端点；无业务流量可安排下线，"
                                    "仍被内部调用则保留；勿按安全漏洞处置"),
                    ))
                # 真注册且有流量/流量源缺失 → 不报错
                return
            # 类2：url_map 无登记 + 静态无任何引用 → 双证据闭合真孤儿，CRITICAL 阻断
            self.report.add(AuditIssue(
                rule_id="GATE-BACKEND-ORPHAN",
                severity="CRITICAL",
                category="上线闸门-后端入口",
                file=route["file"],
                line=route["line"],
                message=(f"后端入口 {path} 运行期 url_map 未注册且静态无下游引用"
                         f"（双证据闭合真孤儿，{dyn_tag}阻断）: handler={handler}"),
                suggestion=("补齐注册/下游调用，或确认为残留入口后移除；"
                            "若为动态注册请在运行期补齐 url_map 证据"),
            ))
            return

        # 证据缺失降级：现场无法取得 url_map，结论仅静态待确认，禁止用空表误判 CRITICAL。
        self.report.add(AuditIssue(
            rule_id="GATE-BACKEND-ORPHAN",
            severity="WARNING",
            category="上线闸门-后端入口",
            file=route["file"],
            line=route["line"],
            message=(f"后端入口 {path} 静态未见登记/引用，运行期证据缺失"
                     f"（仅静态待确认，未判孤儿）: handler={handler}"),
            suggestion=("启动应用后生成 url_map 快照再对账；证据补齐前不阻断、不自动删除"),
        ))

    # ── 静态资源 / 字体 ─────────────────────────────────────────────────

    @staticmethod
    def _gate_resolve_root(rel_or_abs: str) -> str:
        """配置根路径：绝对路径原样返回，相对路径经 canonicalize 规范化后拼到项目根（P382）。"""
        p = str(rel_or_abs).replace("/", os.sep)
        if os.path.isabs(p):
            return p
        try:
            if SRC_DIR not in sys.path:
                sys.path.insert(0, SRC_DIR)
            from common.L5_0_core.path_canon import path_canon
            p = path_canon.canonicalize(p)
        except Exception:  # noqa: BLE001 — 规范桥不可用时退回朴素拼接，不阻断审计
            pass
        return os.path.join(PROJECT_ROOT, p)

    def _gate_static_corpus(self, cfg: Dict[str, Any], ref_ext: Set[str],
                            bases: Optional[List[str]] = None) -> str:
        """汇总前端与移动工程中的引用语料（HTML/JS/CSS/dart/yaml）。"""
        chunks: List[str] = []
        exclude = (cfg.get("static", {}).get("exclude_dirs", []) or []) + \
            cfg.get("exclude_dirs", [])
        if bases is None:
            bases = [os.path.join(PROJECT_ROOT, "client", "web"),
                     os.path.join(PROJECT_ROOT, "client", "mobile")]
        for base in bases:
            if not os.path.isdir(base):
                continue
            for root, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if not self._gate_excluded(
                    os.path.relpath(os.path.join(root, d), PROJECT_ROOT), exclude)]
                for f in files:
                    ext = os.path.splitext(f)[1].lower()
                    if ext in ref_ext or f == "pubspec.yaml":
                        fp = os.path.join(root, f)
                        try:
                            with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                                chunks.append(fh.read())
                        except Exception:
                            continue
        return "\n".join(chunks)

    def _gate_pubspec_asset_dirs(self, pub_path: Optional[str] = None) -> Set[str]:
        """pubspec.yaml 中目录级 assets 声明（整目录被引用，目录下文件不算孤儿）。"""
        dirs: Set[str] = set()
        pub = pub_path or os.path.join(PROJECT_ROOT, "client", "mobile", "pubspec.yaml")
        if not os.path.isfile(pub):
            return dirs
        try:
            import yaml
            with open(pub, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            flutter = data.get("flutter", {}) or {}
            for asset in flutter.get("assets", []) or []:
                if isinstance(asset, str):
                    dirs.add("client/mobile/" + asset.rstrip("/"))
        except Exception as exc:  # noqa: BLE001
            _logger.debug("[GATE] pubspec 解析失败: %s", exc)
        return dirs

    def _check_gate_static(self, cfg: Dict[str, Any]) -> None:
        """未引用静态资源闸门（WARNING，待确认隔离，不自动删除）。"""
        static_cfg = cfg.get("static", {}) or {}
        roots = static_cfg.get("roots", []) or []
        exclude = (static_cfg.get("exclude_dirs", []) or []) + cfg.get("exclude_dirs", [])
        ref_ext = set(static_cfg.get("reference_extensions", []) or [])
        static_ext = set(static_cfg.get("static_extensions", []) or [])
        corpus_bases = static_cfg.get("corpus_bases") or None
        pub_path = static_cfg.get("pubspec_path") or None

        static_files: List[str] = []
        for rel_root in roots:
            root = self._gate_resolve_root(rel_root)
            if not os.path.isdir(root):
                continue
            for root_dir, dirs, files in os.walk(root):
                dirs[:] = [d for d in dirs if not self._gate_excluded(
                    os.path.relpath(os.path.join(root_dir, d), PROJECT_ROOT), exclude)]
                for f in files:
                    fp = os.path.join(root_dir, f)
                    rel = os.path.relpath(fp, PROJECT_ROOT)
                    if self._gate_excluded(rel, exclude):
                        continue
                    if os.path.splitext(f)[1].lower() in static_ext:
                        static_files.append(fp)

        if not static_files:
            return
        corpus = self._gate_static_corpus(cfg, ref_ext, bases=corpus_bases)
        referenced_dirs = self._gate_pubspec_asset_dirs(pub_path)

        for fp in static_files:
            rel = os.path.relpath(fp, PROJECT_ROOT).replace("\\", "/")
            name = os.path.basename(fp)
            if any(rel.startswith(d + "/") or rel == d for d in referenced_dirs):
                continue
            if name in corpus or rel in corpus:
                continue
            self.report.add(AuditIssue(
                rule_id="GATE-ORPHAN-STATIC",
                severity="WARNING",
                category="上线闸门-静态资源",
                file=fp,
                line=1,
                message=f"静态资源未被 HTML/JS/CSS/pubspec 引用（待确认隔离，不自动删除）: {rel}",
                suggestion=("确认是否为遗留构建产物/废弃素材；确认零消费后再清理，保留双轨可回退；"
                            "仍被动态拼装引用则补登记"),
            ))

    def _check_gate_fonts(self, cfg: Dict[str, Any]) -> None:
        """字体授权闸门：已引用未登记→待确认；未引用未登记→不进生产包；空目录不报错。"""
        font_cfg = cfg.get("fonts", {}) or {}
        roots = font_cfg.get("roots", []) or []
        exts = set(font_cfg.get("extensions", []) or [".ttf", ".otf", ".woff", ".woff2"])
        registry = font_cfg.get("registry", {}) or {}
        reg_keys = {str(k).replace("\\", "/") for k in registry.keys()}

        corpus = self._gate_static_corpus(
            cfg, {".yaml", ".yml", ".css", ".html", ".js"},
            bases=font_cfg.get("corpus_bases") or None)

        for rel_root in roots:
            root = self._gate_resolve_root(rel_root)
            if not os.path.isdir(root):
                continue
            for root_dir, _dirs, files in os.walk(root):
                for f in files:
                    if os.path.splitext(f)[1].lower() not in exts:
                        continue
                    fp = os.path.join(root_dir, f)
                    rel = os.path.relpath(fp, PROJECT_ROOT).replace("\\", "/")
                    referenced = (f in corpus) or (rel in corpus) or \
                        any(f == k.split("/")[-1] for k in reg_keys)
                    if rel in reg_keys:
                        continue
                    if referenced:
                        self.report.add(AuditIssue(
                            rule_id="GATE-FONT-LICENSE",
                            severity="WARNING",
                            category="上线闸门-字体授权",
                            file=fp,
                            line=1,
                            message=f"字体已被引用但未在 font_registry 登记授权来源（待确认）: {rel}",
                            suggestion=("在 launch_gate.yaml fonts.registry 补登记 "
                                        "license/source/notice；授权未澄清前不进生产包"),
                        ))
                    else:
                        self.report.add(AuditIssue(
                            rule_id="GATE-FONT-LICENSE",
                            severity="WARNING",
                            category="上线闸门-字体授权",
                            file=fp,
                            line=1,
                            message=f"字体未被引用且缺授权登记，不应进入生产包: {rel}",
                            suggestion="确认是否为遗留字体；确认零引用后移出生产资源，补充授权登记或删除",
                        ))

    # ── verdict / 上报 ──────────────────────────────────────────────────

    def _gate_resolve_sink(self):
        if self._gate_sink is not None:
            return self._gate_sink
        try:
            if SRC_DIR not in sys.path:
                sys.path.insert(0, SRC_DIR)
            from common.L2_0_tools.connectors.aux_report_sink import AuxReportSink
            # 静态审计闸门默认不落训练指标 JSONL，仅内存/monitor/日志消费，避免污染指标流
            self._gate_sink = AuxReportSink(jsonl=False)
        except Exception as exc:  # noqa: BLE001 — 无 sink 不阻断审计
            _logger.warning("[GATE] sink 构造失败，跳过上报: %s", exc)
            self._gate_sink = None
        return self._gate_sink

    def _gate_verdict_and_emit(self) -> None:
        """聚合 GATE 结果写 verdict，并经 AuxReportSink 上报 urgent 阻断项 + 一条 summary。"""
        gate_issues = [i for i in self.report.issues if i.rule_id.startswith("GATE-")]
        critical = [i for i in gate_issues if i.severity == "CRITICAL"]
        warning = [i for i in gate_issues if i.severity == "WARNING"]
        rules: Dict[str, int] = {}
        for i in gate_issues:
            rules[i.rule_id] = rules.get(i.rule_id, 0) + 1
        verdict = "fail" if critical else "pass"
        rt = self._gate_runtime or self._gate_missing_evidence()
        evidence_info = {
            "status": rt.get("status", "missing"),
            "source": rt.get("source", "none"),
            "rule_count": int(rt.get("rule_count", 0)),
        }
        self.report.stats["gate_verdict"] = {
            "verdict": verdict,
            "critical": len(critical),
            "warning": len(warning),
            "pending": len(warning),
            "rules": rules,
            "runtime_evidence": evidence_info,
        }

        sink = self._gate_resolve_sink()
        if sink is not None:
            for issue in critical:
                payload = {
                    "urgency": "urgent",
                    "rule_id": issue.rule_id,
                    "file": os.path.relpath(issue.file, PROJECT_ROOT),
                    "line": issue.line,
                    "message": issue.message,
                    "suggestion": issue.suggestion,
                    "evidence_status": evidence_info["status"],
                }
                try:
                    sink.emit(stage="gate", module=issue.rule_id, method="blocked",
                              step=0, value=payload)
                except Exception as exc:  # noqa: BLE001 — sink 异常不阻断闸门
                    _logger.warning("[GATE] urgent 上报失败: %s", exc)
            summary = {
                "urgency": "summary",
                "verdict": verdict,
                "critical": len(critical),
                "warning": len(warning),
                "rules": rules,
                "runtime_evidence": evidence_info,
            }
            try:
                sink.emit(stage="gate", module="gate", method="verdict",
                          step=0, value=summary)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("[GATE] summary 上报失败: %s", exc)

        print(f"[GATE] 闸门 verdict={verdict} critical={len(critical)} "
              f"warning={len(warning)} rules={rules}")

    def _run_gate_checks(self) -> None:
        cfg = self._gate_load_config()
        if not cfg.get("enabled", True):
            print("[GATE] 闸门已在配置中关闭，跳过")
            return
        print("[GATE] 上线前清理闸门检查...")
        self._gate_load_runtime_evidence(cfg)
        self._gate_load_app_evidence(cfg)
        routes = self._gate_extract_routes(self._python_files)
        corpus = self._gate_build_corpus(cfg)
        self._check_gate_backend(routes, corpus, cfg)
        self._check_gate_static(cfg)
        self._check_gate_fonts(cfg)
        self._gate_verdict_and_emit()

    def _check_code_length(self):
        """检测代码长度违规（规则G：单文件≤1000行，每行≤100字符）"""
        print("[P145] 检查代码长度...")

        max_lines = 1000  # 单文件最大行数
        max_chars = 100   # 每行最大字符数

        for filepath in self._python_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    lines = f.readlines()

                # 检查文件行数
                if len(lines) > max_lines:
                    rel_path = os.path.relpath(filepath, PROJECT_ROOT)
                    self.report.add(AuditIssue(
                        rule_id="CODE-LEN-001",
                        severity="WARNING",
                        category="代码长度",
                        file=filepath,
                        line=1,
                        message=f"文件行数超过限制: {len(lines)}行 > {max_lines}行",
                        suggestion="拆分文件，使用Mixin模式或提取工具函数",
                    ))

                # 检查超长行（只报告前10个超长行，避免输出过多）
                long_line_count = 0
                for i, line in enumerate(lines, 1):
                    # 跳过注释和空行
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    if len(line.rstrip("\n")) > max_chars:
                        long_line_count += 1
                        if long_line_count <= 3:  # 每个文件最多报告3个超长行
                            self.report.add(AuditIssue(
                                rule_id="CODE-LEN-002",
                                severity="INFO",
                                category="代码长度",
                                file=filepath,
                                line=i,
                                message=f"行长度超过限制: {len(line.rstrip())}字符 > {max_chars}字符",
                                suggestion="换行或提取变量",
                            ))

                if long_line_count > 0:
                    pass  # 已在上面报告

            except Exception as e:
                _logger.debug("_check_code_length 操作失败: %s", e)

        # 统计代码长度问题
        code_len_issues = self.report.get_by_category("代码长度")
        print(f"[P145] 代码长度问题: {len(code_len_issues)} 个")

    @staticmethod
    def _is_infra_layer(rel_module_path: str) -> bool:
        """L0/L1/L2/L3 基础设施层：通过 import 使用，不参与重复实现检测"""
        seg = rel_module_path.split(".")
        layer = seg[1] if len(seg) > 1 else ""
        return layer.startswith(("L0_0_", "L1_0_", "L2_0_", "L3_0_"))

    def _check_duplicate_class_names(self):
        """[P326] 检测类名高度相似的组件（可能重复实现）

        阈值取 0.9（高于文档 0.8 下限）：类名普遍共享通用前缀/后缀词
        （如 Action*、*Interface、*Orchestrator），0.8 会产生大量误报
        （实测 195 对），0.9 收敛为高信号候选（实测 19 对）。
        候选对按「前缀4字符」分桶，避免仅后缀相同的跨域误报。
        """
        print("[P145] 检查重复实现（类名相似度）...")

        similarity_threshold = 0.9

        # 收集「真实组件类」→ 所属文件（仅业务层 L4/L5）
        class_map: Dict[str, List[str]] = {}
        class_body_map: Dict[str, str] = {}
        for filepath in self._python_files:
            rel_path = os.path.relpath(filepath, SRC_DIR)
            module_path = rel_path.replace(os.sep, ".").replace(".py", "")
            if self._is_infra_layer(module_path):
                continue
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception:
                continue
            # 桥接/适配层（shim/stub/deprecated 占位）不参与重复实现检测
            if _is_shim_or_stub(content):
                continue
            bodies = _extract_class_bodies(content)
            for cls in _extract_real_classes(content):
                class_map.setdefault(cls, []).append(filepath)
                if cls not in class_body_map and cls in bodies:
                    class_body_map[cls] = bodies[cls]

        # 候选对：按「前缀4字符」分桶，仅同桶内比较，控制比较规模并抑制误报
        buckets: Dict[str, Set[str]] = {}
        for name in class_map:
            buckets.setdefault(name.lower()[:4], set()).add(name)

        candidate_pairs: Set[tuple] = set()
        for names in buckets.values():
            if len(names) < 2:
                continue
            ordered = sorted(names)
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    candidate_pairs.add((ordered[i], ordered[j]))

        for a, b in sorted(candidate_pairs):
            len_a, len_b = len(a), len(b)
            # 长度预过滤：相似度上限 = 2*min/(min+max)
            if 2 * min(len_a, len_b) / (len_a + len_b) < similarity_threshold:
                continue
            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            if ratio < similarity_threshold:
                continue
            # 内容级复核：名称相似但正文实质不同 → 名称噪声，非重复实现
            body_a = class_body_map.get(a, "")
            body_b = class_body_map.get(b, "")
            if body_a and body_b:
                content_ratio = difflib.SequenceMatcher(None, body_a, body_b).ratio()
                if content_ratio < CONTENT_SIMILARITY_THRESHOLD:
                    continue
            files_a = sorted(set(class_map[a]))
            files_b = sorted(set(class_map[b]))
            # 同一批文件内的两个类视为协作关系，不算重复
            if set(files_a) == set(files_b):
                continue
            rel_a = os.path.relpath(files_a[0], PROJECT_ROOT).replace(os.sep, "/")
            rel_b = os.path.relpath(files_b[0], PROJECT_ROOT).replace(os.sep, "/")
            key = f"class|{a}|{b}"
            in_baseline = key in self._dup_baseline
            self._dup_found_entries.append({
                "key": key,
                "rule_id": "DUP-CLASS-001",
                "detail": f"{a} <-> {b}",
                "file": rel_a,
            })
            tag = "存量" if in_baseline else "新增"
            self.report.add(AuditIssue(
                rule_id="DUP-CLASS-001",
                severity="WARNING" if in_baseline else "ERROR",
                category="重复实现",
                file=files_a[0],
                line=1,
                message=f"【{tag}】类名高度相似（{ratio:.0%}）: {a} 与 {b}，可能重复实现",
                suggestion=f"核对 {a}({rel_a}) 与 {b}({rel_b}) 是否功能重复；若重复请合并为单一实现",
            ))

        dup_class_issues = [
            i for i in self.report.get_by_category("重复实现")
            if i.rule_id == "DUP-CLASS-001"
        ]
        print(f"[P145] 类名相似问题: {len(dup_class_issues)} 个")

    def _check_same_dir_same_type_files(self):
        """[P326] 检测同目录下多个高度相似的文件（可能孤岛/冗余拆分）"""
        print("[P145] 检查同目录同类型文件...")

        similarity_threshold = 0.8

        # 按目录聚合业务层的 .py 文件
        dir_files: Dict[str, List[str]] = {}
        file_content: Dict[str, str] = {}
        for filepath in self._python_files:
            rel_path = os.path.relpath(filepath, SRC_DIR)
            module_path = rel_path.replace(os.sep, ".").replace(".py", "")
            if self._is_infra_layer(module_path):
                continue
            stem = os.path.splitext(os.path.basename(filepath))[0]
            if stem == "__init__" or stem.startswith("_"):
                continue
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    raw = f.read()
            except Exception:
                continue
            # 桥接/适配层（shim/stub/deprecated 占位）不参与重复实现检测
            if _is_shim_or_stub(raw):
                continue
            dir_files.setdefault(os.path.dirname(filepath), []).append(filepath)
            file_content[filepath] = _norm_source(raw)

        for files in dir_files.values():
            if len(files) < 2:
                continue
            stems = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
            ordered = sorted(stems)
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    a, b = ordered[i], ordered[j]
                    len_a, len_b = len(a), len(b)
                    if 2 * min(len_a, len_b) / (len_a + len_b) < similarity_threshold:
                        continue
                    ratio = difflib.SequenceMatcher(None, a, b).ratio()
                    if ratio < similarity_threshold:
                        continue
                    # 内容级复核：文件名相似但正文实质不同 → 名称噪声，非重复实现
                    content_a = file_content.get(stems[a], "")
                    content_b = file_content.get(stems[b], "")
                    if content_a and content_b:
                        content_ratio = difflib.SequenceMatcher(
                            None, content_a, content_b
                        ).ratio()
                        if content_ratio < CONTENT_SIMILARITY_THRESHOLD:
                            continue
                    rel_a = os.path.relpath(stems[a], PROJECT_ROOT).replace(os.sep, "/")
                    rel_b = os.path.relpath(stems[b], PROJECT_ROOT).replace(os.sep, "/")
                    rel_dir = os.path.relpath(
                        os.path.dirname(stems[a]), PROJECT_ROOT
                    ).replace(os.sep, "/")
                    key = f"file|{rel_dir}|{a}|{b}"
                    in_baseline = key in self._dup_baseline
                    self._dup_found_entries.append({
                        "key": key,
                        "rule_id": "DUP-FILE-001",
                        "detail": f"{rel_a} <-> {rel_b}",
                        "file": rel_a,
                    })
                    tag = "存量" if in_baseline else "新增"
                    self.report.add(AuditIssue(
                        rule_id="DUP-FILE-001",
                        severity="WARNING" if in_baseline else "ERROR",
                        category="重复实现",
                        file=stems[b],
                        line=1,
                        message=(
                            f"【{tag}】同目录存在高度相似文件（{ratio:.0%}）: "
                            f"{a}.py 与 {b}.py，可能重复/孤岛"
                        ),
                        suggestion=(
                            f"核对 {rel_a} 与 {rel_b} 是否可合并；"
                            "若为独立模块请确保已注册并被引用"
                        ),
                    ))

        dup_file_issues = [
            i for i in self.report.get_by_category("重复实现")
            if i.rule_id == "DUP-FILE-001"
        ]
        print(f"[P145] 同目录同类型问题: {len(dup_file_issues)} 个")


def main():
    update_baseline = "--update-dup-baseline" in sys.argv[1:]

    auditor = ArchitectureAuditor()
    report = auditor.audit()
    print(report.summary())

    if update_baseline:
        # 治理存量重复后重建基线：把本次发现的全部重复对登记为「存量」
        path = _save_dup_baseline(auditor._dup_found_entries)
        print(f"[P326] 重复实现基线已重建: {path}")
        print(
            f"[P326] 收录 {len(auditor._dup_found_entries)} 条存量重复"
            "（后续新增重复将判为 ERROR 并阻断）"
        )
        return 0

    # 返回非零退出码如果有 CRITICAL 或 ERROR 问题
    critical = len(report.get_by_severity("CRITICAL"))
    error = len(report.get_by_severity("ERROR"))
    return 1 if (critical > 0 or error > 0) else 0



if __name__ == "__main__":
    sys.exit(main())


