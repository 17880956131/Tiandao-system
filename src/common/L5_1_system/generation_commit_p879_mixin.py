# -*- coding: utf-8 -*-
"""[P1038/P168] P879-13 真实训练路径世代提交 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- 模块级 `_P879_13_GEN_COMMIT_LOCK`：世代提交临界区锁，包住读最大号→快照落盘→
  push→编号修正→persist 全过程；
- `_commit_real_path_generation`：unified_train_step 真实推进路径的真实世代提交，
  配置闸门/有限性校验/逐组件分片落盘/CognitiveWeightStack.push/WeightRegistry
  登记与编号修正/磁盘回收（P908）。

依赖：
- 模块级锁随本片迁入本模块（全仓核实仅本方法消费）；
- 所有第三方/标准库均方法内局部 import；配置走 config_router，日志沿用 self._logger；
- 单组件级增量落盘（P866），不持有常驻权重、不构成独立训练器/优化器、无独立 backward。

创建时间：2026-11-19（P1038 规则 G 超长治理 P0 第九片抽取；纯结构搬迁，未改逻辑/签名/常量）。
"""

import threading

# [P879-13 续作] 真实训练路径世代提交锁：WeightRegistry 单例（weight_registry.py:39-43）
# 全文件无 Lock，push_generation 改内存 _config 后 _persist_config() 全量 yaml.dump 覆写；
# 协调器链（若重启复活）与本挂载链可能并发写，锁包住 读最大号→快照落盘→push→编号修正
# →persist 全过程。本锁与 serve_train_coordinator_orchestrator_mixin.py 侧不共享（协调器
# 侧 P879-13 现无锁，停滞期无并发；本线不加协调器侧锁避免扩面，残余风险见续作文档）。
_P879_13_GEN_COMMIT_LOCK = threading.Lock()


import logging
_logger = logging.getLogger(__name__)
class GenerationCommitP879Mixin:
    """[P879-13 续] 真实训练路径世代提交（P145 合规：无独立 optimizer/backward）。"""

    def _commit_real_path_generation(self, engine, global_step: int,
                                     total_loss, trained_count: int,
                                     component_losses: dict) -> None:
        """[P879-13 续作] unified_train_step 真实推进路径 → 真实世代提交。

        背景实锤：18:22:12 P484 僵尸守护误判父进程退出 → _graceful_shutdown(exit_after=True)
        → stc.stop() 停掉协调器 tick 线程；sys.exit(0) 在 daemon 守护线程内只杀该线程不杀
        主线程，进程半停机孤儿，代码无停机后重启协调器路径。挂点决策：不修协调器 tick
        （线程死无重启路径，root cause 属 start.py 停机逻辑另一专项），把世代提交接到真实
        推进路径 unified_train_step（_p614_autonomous_loop:start.py:1027 → autonomous_tick
        :train_inference_loop_engine.py:283 → unified_train_step :本文件:222）。

        与 P879-13 `_register_orchestrator_generation`
        （serve_train_coordinator_orchestrator_mixin.py:187-361）同构复用：配置闸门 /
        finite 校验 / 逐组件分片落盘 / CognitiveWeightStack.push / WeightRegistry.push_generation
        + 调用侧权威编号修正。差异：
          ① 权重源 = engine._trainable_components（dict: name→nn.Module，被
             whole_brain_component_mixin.py:930 optimizer.step() 真更新），禁止拷贝
             orch.registry（协调器世界，12.97GB/个，对象不在此层）；
          ② metadata.source_world="engine_trainable" 区分协调器世界权重
             （orchestrator_real）；
          ③ 步号语义 = global_step+1（与本文件 :1902 _step_1 一致，提交步=训练完成步）；
          ④ 本方法自带模块级提交锁（协调器侧无锁，见模块顶 _P879_13_GEN_COMMIT_LOCK 注释）。

        P866：循环内单组件 state_dict → detach().cpu().clone() → torch.save → 释放，
        不整体拷贝大快照；L8：全程 try/except，单组件失败跳过，warning 不拖全局训练步。
        """
        try:
            import math
            import os
            from datetime import datetime, timezone

            # ── [P363] 提交间隔/保留代数走配置路由（training_generation 段，只读复用，
            #    本线零配置改动；commit_interval_steps=100 已由 P879-13 加入）──
            commit_interval = 100
            max_gens = 5
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _gcfg = load_yaml_config("training_generation", required=False) or {}
                _tg = _gcfg.get("training_generation", {}) or {}
                commit_interval = int(_tg.get("commit_interval_steps", 100))
                max_gens = int(_tg.get("max_generations", 5))
            except Exception as e:
                self._logger.warning(
                    "[P879-13续] training_generation 配置读取失败，用缺省 interval=%d: %s",
                    commit_interval, e)

            # ── 提交闸门：本步有组件真训练 且 (global_step+1) 命中提交间隔 ──
            _step_1 = global_step + 1
            if trained_count <= 0 or _step_1 <= 0 or _step_1 % commit_interval != 0:
                return

            # ── loss 取值 + 有限性校验（NaN/Inf/负/失控大值 → 跳过提交，照搬 P879-13 :247-250）──
            try:
                _loss = float(total_loss)
            except Exception:
                self._logger.warning(
                    "[P879-13续] total_loss 无法转 float（%r），跳过本次世代提交", total_loss)
                return
            if not math.isfinite(_loss) or _loss < 0.0 or _loss > 1e6:
                self._logger.warning(
                    "[P879-13续] step=%d loss=%s 未通过有限性校验，跳过本次世代提交"
                    "（不压栈/不落盘/不登记）", _step_1, _loss)
                return

            _comps = getattr(engine, "_trainable_components", {}) or {}
            if not _comps:
                self._logger.warning(
                    "[P879-13续] engine._trainable_components 为空，跳过世代提交（禁假：不压空 dict）")
                return

            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            reg = WeightRegistry()
            # 防御：单例可能未 load（_config={}），直接 push 后 _persist_config 会全量
            # dump 空配置覆盖 YAML——未加载则先加载（L8 失败仅 warning，不阻断）。
            if not getattr(reg, "_loaded", False):
                try:
                    reg.load()
                except Exception as e:
                    self._logger.warning("[P879-13续] WeightRegistry 预加载失败: %s", e)

            MODEL_KEY = "orchestrator_unified"

            # ── 临界区（模块级提交锁）：读最大号 → 快照落盘 → push → 编号修正 → persist ──
            with _P879_13_GEN_COMMIT_LOCK:
                # 调用侧权威编号：现存最大 generation +1（修 len(gens)+1 冻结缺陷，同 P879-13 :264-266）
                existing = reg.list_generations(MODEL_KEY) or []
                prev_max = max((int(g.get("generation", 0) or 0) for g in existing), default=0)
                commit_gen = prev_max + 1

                # ── [P1050] 真实权重快照：逐组件 state_dict 聚合为一个扁平 state_dict ──
                # 不再逐组件 torch.save 到 gen_dir（废弃 part/组件 .pt 直写），统一在
                # 循环后经唯一保存入口落 .nshard。
                flat = {}
                component_names = []
                for comp_name, comp in _comps.items():
                    try:
                        comp_sd = comp.state_dict() or {}
                    except Exception as e:
                        self._logger.warning(
                            "[P879-13续] 组件 %s state_dict() 失败（跳过该组件）: %s",
                            comp_name, str(e)[:100])
                        continue
                    shard = {}
                    for k, v in comp_sd.items():
                        if hasattr(v, "detach"):
                            shard[f"{comp_name}/{k}"] = v.detach().cpu().clone()
                        elif hasattr(v, "cpu"):
                            shard[f"{comp_name}/{k}"] = v.cpu()
                    if not shard:
                        continue
                    component_names.append(comp_name)
                    flat.update(shard)

                if not flat:
                    self._logger.warning(
                        "[P879-13续] 权重快照为空，跳过世代提交（不压栈/不登记）")
                    return

                # ── ① 唯一保存入口：state_dict → .nshard（data/weights/shards）+ 登记 ──
                from common.L4_0_engines.infra.storage.weight_save_contract import (
                    save_contract_state_dict,
                )
                save_contract_state_dict(
                    MODEL_KEY,
                    flat,
                    step=_step_1,
                    loss=_loss,
                    extra_meta={
                        "source_world": "engine_trainable",
                        "commit_gen": commit_gen,
                        "components": component_names,
                    },
                )

                # ── ② 压 CognitiveWeightStack（懒加载，max_generations 取配置；weights=flat 同 P879-13 :311-322）──
                stack = getattr(self, "_p879_13_engine_gen_stack", None)
                if stack is None:
                    from common.L2_0_tools.modeling.weights.cognitive_stack import CognitiveWeightStack
                    stack = CognitiveWeightStack(max_generations=max_gens)
                    self._p879_13_engine_gen_stack = stack
                # 相位：引擎 _current_phase（training_engine.py:309，默认 core_language），
                # 回退 stage 属性（:502-505）/ "engine_train"。
                phase = str(getattr(engine, "_current_phase", None)
                            or getattr(engine, "stage", None) or "engine_train")
                stack.push(
                    weights=flat,
                    phase=phase,
                    loss=_loss,
                    metadata={
                        "source_world": "engine_trainable",
                        "source_mode": "engine_trainable",
                        "total_step": _step_1,
                        "commit_gen": commit_gen,
                        "committed_at": datetime.now(timezone.utc).isoformat(),
                        "components": component_names,
                        "component_losses": {
                            k: round(float(v), 4) for k, v in
                            list((component_losses or {}).items())[:50]
                            if isinstance(v, (int, float)) and math.isfinite(float(v))
                        },
                    },
                )

                # ── ③ [P1050] 旧世代目录 manifest 已删除：审计/恢复索引统一为
                # WeightSharder 的 data/weights/shards/<key>/manifest.json（上面契约调用已写）。

                # ── ④ WeightRegistry 登记 + 调用侧编号修正（同 P879-13 :343-356）──
                # filename 指向 .nshard 唯一产物的相对 manifest（不再是 gen_XX_full/manifest.json）。
                rel_filename = f"shards/{MODEL_KEY}/manifest.json"
                reg.push_generation(
                    model_key=MODEL_KEY,
                    phase=phase,
                    loss=_loss,
                    filename=rel_filename,
                )
                gens = reg.list_generations(MODEL_KEY) or []
                if gens:
                    gens[-1]["generation"] = commit_gen
                    try:
                        reg._persist_config()
                    except Exception as e:
                        self._logger.warning("[P879-13续] 编号修正持久化失败: %s", e)

                self._logger.info(
                    "[P879-13续] 真实训练路径世代提交 g%d（step=%d, phase=%s, loss=%.4f, 组件=%d）",
                    commit_gen, _step_1, phase, _loss, len(component_names))

            # ── [P908] 登记段紧随其后：磁盘侧世代保留上限回收 ──
            # 与 orchestration 侧 _register_orchestrator_generation
            # （serve_train_coordinator_orchestrator_mixin.py:626）同构：两条写入路径
            # （协调器侧 + 引擎训练侧）写同一 generations/orchestrator_unified 目录，
            # 必须都挂回收。本路径此前从未调用 _prune_disk_generations（P908 缺陷：
            # 日志串 "P908: 世代磁盘清理完成" 全量运行命中 0 次），导致磁盘目录
            # 无限累积。此处补挂。
            # 位置：登记已 persist（:1015）+ info 日志已打之后、with 块锁外执行，
            # 回收异常不丢失已完成的登记。失败语义：ERROR 级日志，不 raise、不阻断
            # 训练步；下次提交时自然重试。
            try:
                _prune_on = True
                try:
                    _prune_on = bool(_tg.get("prune_on_commit", True))
                except Exception as e:
                    _logger.debug("_commit_real_path_generation 操作失败: %s", e)  # 配置读取失败时 _tg 未定义，用缺省 True
                if _prune_on:
                    from systems.whole_brain_system.L5_1_system.serve_train_coordinator_checkpoint_prune_mixin import (
                        _prune_disk_generations_impl,
                    )
                    _gen_root = reg.resolve_generation_dir(MODEL_KEY)
                    _prune_disk_generations_impl(_gen_root, max_gens)
            except Exception as _e908:
                self._logger.error(
                    "[P908] 世代磁盘清理调用异常（不阻断训练步，下次提交重试）: %s",
                    _e908)
        except Exception as e:
            self._logger.warning("[P879-13续] 世代提交失败（不阻断训练步）: %s", str(e)[:150])
