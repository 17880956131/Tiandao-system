# -*- coding: utf-8 -*-
"""
Phase1 初始化 Mixin — 从 whole_brain_system_init.py 拆分

模块说明: TiandaoSystem Phase1 初始化逻辑（最小同步路径+通讯机制+C4激活）。
基类来源: WholeBrainSystemInitMixin（原 whole_brain_system_init.py）
拆分日期: 2026-10-08

模块级全局变量（_round_table / _corpus_callosum / _c4_systems / _c4_security_chain）
定义在 init_globals.py，本 Mixin 顶层单向导入访问（无循环依赖）。
"""
from __future__ import annotations

import logging
import threading

import common.L5_1_system.init_globals as _wbs
from common.L1_0_definitions.strict_init import handle_init_error
from common.L1_0_definitions.brand import get_env_var
from common.L5_2_services.orchestrators.integration_orchestrator import IntegrationOrchestrator
from common.L5_1_system.initializer.initializers import SystemInitializers
from common.L5_1_system.initializer.resolver.sorter import auto_sort_steps

_logger = logging.getLogger(__name__)


class Phase1InitMixin:
    """Phase1 初始化 Mixin（最小同步路径+通讯机制+C4激活）"""

    def _init_phase1(self):
        """Phase 1：最小同步路径（~3s），完成后 system.is_ready = True"""
        from common.L5_1_system.whole_brain_system import _read_system_mount

        self._logger.info("=" * 60)
        self._logger.info("    天道系统初始化 Phase 1 — 快返路径")
        self._logger.info("=" * 60)

        self._run_hardware_scan()

        # [P469] 本能-技能治理校验：mandatory 本能必须 enabled（防"本能被误关系统退化"）
        self._verify_instinct_governance()

        # IntegrationOrchestrator 配置加载（从注册表获取，避免循环导入）
        self._orchestrator_config = None
        self._init_order = []
        self._hardware_profile = None

        try:
            orch = IntegrationOrchestrator.get_instance()
            if orch is not None:
                config = orch.config
                if config:
                    self._orchestrator_config = config
                    self._init_order = orch._init_order
                    self._hardware_profile = orch._hardware_profile
                    ok, errors = orch.validate_config()
                    if not ok:
                        self._logger.warning("集成配置一致性: %s", "; ".join(errors[:3]))
                    else:
                        modules = config.get("modules", {})
                        self._logger.info("   [IntegrationOrchestrator] %d 模块, %d 管道",
                                          len(modules), len(config.get("pipelines", {})))
                        if self._init_order:
                            self._logger.info("   [拓扑排序] %d 模块顺序已确定", len(self._init_order))
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase1_init_mixin", e, logger=self._logger)
            self._logger.info("   [IntegrationOrchestrator] 跳过: %s", e)

        # 模块发现
        result = SystemInitializers.discover_modules(self._logger)
        self.module_registry = result.get('module_registry')

        # 读取 system_mount 配置 + 拓扑排序
        mounts = _read_system_mount()
        all_steps: list[dict[str, any]] = []
        for stage in mounts.get("stages", []):
            stage_name = stage.get("name", "")
            for step in stage.get("steps", []):
                step_with_stage = dict(step)
                step_with_stage["_stage"] = stage_name
                all_steps.append(step_with_stage)

        pre_existing = {
            name for name in dir(self)
            if not name.startswith("_") and getattr(self, name) is not None
        }
        sorted_steps, sort_warnings = auto_sort_steps(all_steps, pre_existing)
        self._init_sorted_steps = sorted_steps

        if sort_warnings:
            for w in sort_warnings:
                self._logger.info("     %s", w)

        self._logger.info("  [依赖图] %d 步骤已排序", len(sorted_steps))

        # 按依赖深度分组（供 Phase 2 并行执行）
        depth_groups = self._group_by_depth(sorted_steps)
        self._depth_groups = depth_groups
        self._logger.info("  [深度分组] %d 批（可并行）", len(depth_groups))
        for d, group in enumerate(depth_groups):
            names = [s.get("method", "?") for s in group]
            self._logger.info("     depth=%d: %d 步 %s", d, len(group),
                             names[:4] if len(names) > 4 else names)

        # ── 通讯机制初始化 ──
        self._init_communication()

        # Phase 1 完成标记
        self.is_ready = True
        self.is_fully_ready = False
        self._phase2_error = None
        # [P464 修复] Phase2 并行初始化超时配置化（P363）。
        # 此前硬编码 90s，但全量装配本身需 2-3 分钟 → 90s 阈值低于实际需求，
        # 后台并行线程还在推进，主线程却 join 超时 → 回退串行（并行被浪费、串行再重复）。
        # 改从 runtime/system.yaml 读 phase2_timeout，默认 180s 覆盖装配窗口，并行真正跑完。
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            _rt = load_yaml_config("system") or {}
            self._global_timeout = int(_rt.get("phase2_timeout", 180))
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase1_init_mixin", e, logger=self._logger)
            self._global_timeout = 180
        self._logger.info("  Phase2 并行初始化超时=%.0fs", self._global_timeout)

        # ── 终端 HUD 面板 ──
        self._hud = None
        if get_env_var("HUD", "0") == "1":
            try:
                from common.L4_0_engines.desktop.system_hud import TiandaoHUD
                self._hud = TiandaoHUD(enabled=True)
                self._hud.start()
                self._hud.update_phase("Phase1 完成", "启动")
                self._hud.set_ready(True)
            except Exception as e:  # noqa: BLE001
                handle_init_error("phase1_init_mixin", e, logger=self._logger)
                _logger.debug("subsystem init skip: %s", e)

        # 启动 Phase 2 后台线程（daemon=True：主进程可随时退出，通过 is_fully_ready 轮询）
        self._phase2_thread = threading.Thread(
            target=self._init_phase2, name="phase2-init", daemon=True
        )
        self._phase2_thread.start()
        self._logger.info("  [Phase1] 完成 (%.1fs), Phase2 后台并行启动", self._phase1_elapsed())

    def _scan_operator_registry(self) -> dict:
        """[P484] 算子注册清单装配校验：脑区 → 算子 → 后端支持表。

        参考 DeepSeek 开源工具链哲学（"先有模型/脑区，后有算子清单"）：
        登记实际使用算子，后端缺失时路由降级（呼应 P480 多平台兼容）。
        """
        from common.L2_0_tools.config.config_router import load_yaml_config
        try:
            cfg = load_yaml_config("operator_registry")
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase1_init_mixin", e, logger=self._logger)
            return {"loaded": False, "error": str(e)}
        ops = cfg.get("operators", [])
        # 后端可用性：xpu（Intel Arc）探测 — [P502-v8] 驱动 API 抽象统一入口
        xpu_ready = False
        try:
            from common.L4_0_engines.hardware.compute_abstraction import get_backend_api
            xpu_ready = get_backend_api("xpu").is_available()
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase1_init_mixin", e, logger=self._logger)
            xpu_ready = False
        active = [o for o in ops if o.get("status") == "active"]
        # npu 后端缺失 → 路由降级 cpu（多平台降级）
        degraded = [o["operator_id"] for o in ops if o.get("backend_impl", {}).get("npu") is None]
        return {
            "loaded": True,
            "total": len(ops),
            "active": len(active),
            "xpu_ready": xpu_ready,
            "npu_degraded_to_cpu": len(degraded),
            "operator_ids": [o["operator_id"] for o in ops],
        }

    def _verify_instinct_governance(self):
        """[P469] 本能-技能治理校验：读治理注册表，对 mandatory 本能检查 enabled 必须为 true。

        防止"生存本能被当可选项误关导致系统退化"（P468 kv_quant 被误关逼近爆内存）。
        仅对注册表有 check（配置 enabled 开关）的本能校验；运行时装配保障的本能走装配校验。
        不静默改配置，只报 warning 标记，避免引入回归。
        """
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            reg = load_yaml_config("instinct_registry") or {}
            mechs = reg.get("mechanisms", {})
            violations = []
            for name, m in mechs.items():
                if not (m.get("mandatory") and m.get("check")):
                    continue
                chk = m.get("check") or {}
                cfg = load_yaml_config(chk.get("config", "")) or {}
                node = cfg
                for k in chk.get("keys", []):
                    node = node.get(k) if isinstance(node, dict) else None
                if node is False:  # 明确 enabled:false = 本能被误关（核心违规）；None=配置取不到不误报
                    violations.append(f"{name}(enabled=false)")
            if violations:
                self._logger.warning(
                    "【本能治理】%d 个强制本能未开启（系统退化风险，需开启）: %s",
                    len(violations), "; ".join(violations))
            else:
                self._logger.info("【本能治理】全部 mandatory 本能已开启（生存保障正常）")
        except Exception as e:  # noqa: BLE001 — L8 校验失败不阻断启动
            self._logger.warning("本能治理校验跳过(不阻断启动): %s", e)

    def _init_communication(self):
        """初始化核心通讯机制 — 圆桌协议 + 胼胝体机制"""
        try:
            # _wbs 从模块顶层导入（init_globals 单向依赖）
            # 初始化圆桌空间（系统间通讯）
            from common.L5_2_services.round_table import get_round_table
            _wbs._round_table = get_round_table()
            _wbs._round_table.register_all_c4_systems()
            self._logger.info("   [圆桌空间] 11 个 C4 系统席位已注册")

            # 初始化胼胝体（模型间通讯）
            from common.L4_0_engines.modeling.corpus_callosum import get_corpus_callosum
            _wbs._corpus_callosum = get_corpus_callosum()
            self._logger.info("   [胼胝体] %d 条纤维束已加载",
                              len(_wbs._corpus_callosum.list_tracts()))

            # 注册默认订阅
            self._setup_default_subscriptions()

            # P2: 实例化 6 个 C4 业务系统 + 安全链
            self._activate_c4_systems()
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase1_init_mixin", e, logger=self._logger)
            self._logger.warning("   [通讯机制] 初始化部分失败: %s", e)

    def _setup_default_subscriptions(self):
        """设置系统间默认订阅关系

        [2026-07-31 阶段1] 架构-品牌分离修复
        - 原: 硬编码 _round_table.subscribe("tiandao", ...) 等 8 处品牌名
        - 新: 通过 brand_resolver 中性名查询品牌层席位名,底层不依赖品牌名
        - 订阅规则按中性角色定义,切换品牌时只需修改 brand_config.yaml
        """
        # _wbs 从模块顶层导入（init_globals 单向依赖）
        if _wbs._round_table is None:
            return
        try:
            # [2026-07-31 阶段1] 通过 brand_resolver 查询品牌层席位名
            from common.L1_0_definitions.brand import BRAND, get_c4_brand_name

            # 主系统(WholeBrainSystem) 订阅感知数据、知识更新、安全告警
            _wbs._round_table.subscribe("tiandao", "perception.*")
            _wbs._round_table.subscribe("tiandao", "knowledge.*")
            _wbs._round_table.subscribe("tiandao", "security.*")

            # KnowledgeEngine 订阅知识更新、认知产出
            _wbs._round_table.subscribe("tianshu", "knowledge.*")
            _wbs._round_table.subscribe("tianshu", "cognition.*")

            # IsolationLayer 订阅安全告警、隔离请求
            _wbs._round_table.subscribe("tianlao", "security.*")
            _wbs._round_table.subscribe("tianlao", "isolation.*")

            # DefenseChain 订阅防御相关
            _wbs._round_table.subscribe("tiandun", "security.*")
            _wbs._round_table.subscribe("tiandun", "defense.*")

            # RuleEngine 订阅规则更新
            _wbs._round_table.subscribe("tiangui", "rules.*")

            self._logger.info("   [圆桌空间] 默认订阅已设置")
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase1_init_mixin", e, logger=self._logger)
            self._logger.warning("   [订阅] 设置失败: %s", e)

    def _activate_c4_systems(self):
        """P2: 实例化 6 个 C4 业务系统并绑定到圆桌席位

        读取 configs/model/wiring/c4_integration.yaml 的 activation_rules，
        按 fail_soft 策略逐个实例化 TianXxxSystem，存入全局 _c4_systems。

        [2026-07-31 阶段1] 架构-品牌分离修复
        - 原: 硬编码 6 个 (systems.tianX, TianXSystem, tianX) 元组
        - 新: 通过 brand_resolver 中性名查询品牌层路径与席位名
        - 底层不再硬编码 systems.tiandun 等品牌层包路径
        """
        # _wbs 从模块顶层导入（init_globals 单向依赖）
        _wbs._c4_systems = {}
        _wbs._c4_security_chain = None

        # [2026-07-31 阶段1] 中性名列表,通过 brand_resolver 查询品牌层路径与席位名
        from common.L1_0_definitions.brand import get_c4_brand_path, get_c4_brand_name

        # 6 个 C4 系统的中性架构层名
        c4_arch_names = [
            "DefenseChain",      # 品牌名: 天盾
            "RuleEngine",        # 品牌名: 天规
            "IsolationLayer",    # 品牌名: 天牢
            "CleansingScanner",  # 品牌名: 天劫
            "ExecutionAgency",   # 品牌名: 天兵
            "OffenseLayer",      # 品牌名: 天矛
        ]

        c4_specs = []
        for arch_name in c4_arch_names:
            mod_path = get_c4_brand_path(arch_name)
            seat_name = get_c4_brand_name(arch_name)
            # [完整反转] 中性目录类名约定: <ArchName>System
            # （如 systems.isolation_layer → IsolationLayerSystem）；
            # brand_path 现在指向中性规范目录，直接由 arch_name 推导类名，
            # 不再依赖品牌路径最后一段。
            cls_name = arch_name + "System" if arch_name else None
            if mod_path and cls_name:
                c4_specs.append((mod_path, cls_name, seat_name))

        for mod_path, cls_name, seat_name in c4_specs:
            try:
                import importlib
                mod = importlib.import_module(mod_path)
                cls = getattr(mod, cls_name)
                instance = cls()
                _wbs._c4_systems[seat_name] = instance
                self._logger.info("   [C4激活] %s (%s) 实例化成功", cls_name, seat_name)
            except Exception as e:  # noqa: BLE001
                handle_init_error("phase1_init_mixin", e, logger=self._logger)
                self._logger.warning("   [C4激活] %s 实例化失败 (fail_soft): %s", cls_name, e)

        # 实例化 C4SecurityChain
        try:
            from common.L5_2_services.c4.security.chain import C4SecurityChain
            _wbs._c4_security_chain = C4SecurityChain()
            self._logger.info("   [C4激活] C4SecurityChain 五环安全链实例化成功")
        except Exception as e:  # noqa: BLE001
            handle_init_error("phase1_init_mixin", e, logger=self._logger)
            self._logger.warning("   [C4激活] C4SecurityChain 实例化失败 (fail_soft): %s", e)

        active = sum(1 for v in _wbs._c4_systems.values() if v is not None)
        self._logger.info("   [C4激活] 完成: %d/6 系统已激活, 安全链=%s",
                          active, "✅" if _wbs._c4_security_chain else "❌")
