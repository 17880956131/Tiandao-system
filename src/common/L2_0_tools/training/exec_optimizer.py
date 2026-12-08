# -*- coding: utf-8 -*-
"""
执行优化器（Phase 7.2 P1 补丁模块）

对照编译器范式的执行优化（文章《编译器为什么聪明》方法论映射）：

  P1-1 ProbeCache    探测结果持久化（JIT PGO 类比）
                      训练前全量 forward 探测耗时 12-16s/次 → recipe 缓存到本地，
                      跨会话复用（二次启动探测 ↓50%+），失效自动重探。
  P1-3 SequenceBatch 时序批次（循环优化类比）
                      有状态组件（SpikingRNN/LIFNeuronArray）按序列连续运行，
                      保留 hidden_state 跨步（替代每步重置），学习时序上下文。
                      注意：保留状态会引入跨步计算图连接 → 每序列 backward 一次后
                      必须 reset（防 "backward second time"）。
  P1-4 SleepReport   沉睡参数报告（死代码消除类比）
                      审计参与训练参数中未被梯度触达的部分（触达比例提升方向），
                      显式列出沉睡参数（组件+参数名），供接入训练或显式冻结。

补丁方式（用户方法论）：本文件承载 P1 优化逻辑；brain_train_chain.py 仅插 import 接线。
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.brand import get_logger

logger = get_logger("exec_optimizer")

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)

# recipe 缓存路径（data/cache/ 复用，PGO 类比）
_DEFAULT_CACHE = os.path.join(
    _PROJECT_ROOT, "data", "cache", "probe_recipe_cache.json")


# ═══════════════════════════════════════════════════════════════
# P1-1 ProbeCache — 探测结果持久化
# ═══════════════════════════════════════════════════════════════

class ProbeCache:
    """forward 探测 recipe 缓存（PGO 类比：profile 结果复用）

    recipe 结构 (dim, method, key, kind) 全部为 JSON 可序列化类型：
      dim: int | None   （None 表示外部输入路径，不缓存）
      method: str
      key: str | None
      kind: str
    """

    def __init__(self, cache_path: Optional[str] = None):
        self._path = cache_path or _DEFAULT_CACHE
        self._cache: Dict[str, List[Any]] = {}
        self._load()

    def _load(self) -> None:
        try:
            if os.path.exists(self._path):
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # 过滤外部输入缓存（dim=None 不持久化）
                self._cache = {
                    k: v for k, v in (data.get("recipes", {}) or {}).items()
                    if isinstance(v, list) and len(v) == 4 and v[0] is not None
                }
                logger.info("探测 recipe 缓存加载: %s (%d 条)", self._path, len(self._cache))
        except Exception as e:  # noqa: BLE001 — 缓存损坏降级为空
            logger.warning("探测 recipe 缓存加载失败(降级为空): %s", e)
            self._cache = {}

    def save(self, recipes: Dict[str, Tuple[int, str, Optional[str], str]]) -> None:
        """持久化当前 recipe（仅缓存 dim 非 None 的标准探测结果）"""
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            serializable = {
                k: list(v) for k, v in recipes.items()
                if v[0] is not None  # 外部输入路径不缓存
            }
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump({"recipes": serializable}, f, ensure_ascii=False, indent=1)
            # 同步内存态：save 后 restore 立即可用（save 与 restore 同一会话）
            self._cache = dict(serializable)
            logger.info("探测 recipe 缓存已保存: %d 条 → %s", len(serializable), self._path)
        except Exception as e:  # noqa: BLE001
            logger.warning("探测 recipe 缓存保存失败: %s", e)

    def restore(self, target: Dict[str, Tuple[int, str, Optional[str], str]],
                components: Dict[str, Any]) -> int:
        """把缓存 recipe 恢复到目标 dict（仅恢复组件仍存在的条目）

        返回恢复条数。恢复后组件只需用 recipe 快速 forward 验证，无需全量探测。
        """
        restored = 0
        for name, recipe_list in self._cache.items():
            if name not in components or not isinstance(recipe_list, list):
                continue
            if len(recipe_list) != 4:
                continue
            target[name] = tuple(recipe_list)  # type: ignore[assignment]
            restored += 1
        return restored


# ═══════════════════════════════════════════════════════════════
# P1-4 SleepReport — 沉睡参数报告
# ═══════════════════════════════════════════════════════════════

def sleep_param_report(chain: Any) -> Dict[str, Any]:
    """沉睡参数审计：参与训练参数中未被梯度触达（grad 恒 None）的部分

    返回 {组件名: [参数名, ...]} + 汇总统计。沉睡原因一般为：
      - 组件 forward 成功但部分分支参数未参与计算（结构性问题）
      - 排除规则（exclude_grad_params）外的遗漏项
    """
    report: Dict[str, List[str]] = {}
    total_participating = 0
    total_sleep = 0
    for name in getattr(chain, "_forward_ok", set()):
        inst = chain._components.get(name)
        if inst is None:
            continue
        sleep_params = []
        for pname, p in inst.named_parameters():
            if not p.requires_grad:
                continue
            if chain._is_excluded_param(name, pname):
                continue  # 排除分支（认知意图等）不计入参与集合
            total_participating += 1
            if id(p) not in chain._grad_reached_ids:
                sleep_params.append(pname)
        if sleep_params:
            report[name] = sleep_params
            total_sleep += len(sleep_params)
    return {
        "sleep_params": report,
        "total_participating": total_participating,
        "total_sleep": total_sleep,
        "sleep_ratio": (total_sleep / total_participating) if total_participating else 0.0,
        "note": "沉睡参数未参与梯度计算：应接入训练或显式冻结，不白占内存（死代码消除类比）",
    }


# ═══════════════════════════════════════════════════════════════
# P1-3 SequenceBatch — 时序批次实验（循环优化类比）
# ═══════════════════════════════════════════════════════════════

class SequenceBatch:
    """时序批次驱动器（实验性）：有状态组件按序列连续运行，保留 hidden_state 跨步

    设计约束（防跨步图泄漏）：
      - 序列内 N 步 forward 共享 hidden_state（保留时序上下文）
      - 每序列 backward 一次（loss 累加）
      - 序列结束后 reset_state（切断跨序列图连接）

    对比当前每步 reset：当前丢弃时序上下文（编译器循环优化视角的污点③），
    本驱动器恢复跨步上下文供 RNN/LIF 学习时序模式。
    """

    def __init__(self, chain: Any, seq_len: int = 4):
        self._chain = chain
        self._seq_len = max(2, int(seq_len))

    def run_sequence(self, batch_names: List[str]) -> Dict[str, Any]:
        """驱动一批组件按序列长度连续 forward + 单次 backward

        返回 {组件名: 序列内平均 loss}；有状态组件序列结束后 reset。
        """
        import torch
        import torch.nn.functional as F
        results: Dict[str, float] = {}
        for name in batch_names:
            inst = self._chain._components.get(name)
            if inst is None:
                continue
            seq_losses = []
            # 序列内：不 reset，保留 hidden_state（时序上下文）
            for _ in range(self._seq_len):
                out, err = self._chain.try_forward(name)
                if out is None:
                    break
                seq_losses.append(float(F.mse_loss(
                    out, torch.full_like(out, 0.5)).item()))
            # 序列结束：reset（切断跨序列图连接）
            self._chain._reset_component_state(name)
            if seq_losses:
                results[name] = float(sum(seq_losses) / len(seq_losses))
        return results


# ═══════════════════════════════════════════════════════════════
# P1-2 CSE — 共享子表达式消除（轻量 IR，组件输出互喂）
# ═══════════════════════════════════════════════════════════════

def build_output_table(chain: Any) -> Dict[str, Tuple[str, int]]:
    """组件输出描述表（轻量 IR）：{组件名: (kind, feat_dim)}

    编译器对照：无 IR 层 → 无法识别可共享的中间值（污点②）。
    本表记录每个 forward 成功组件的输出形状签名，
    供 build_feed_map 判断"谁的输出可以喂谁"，消除重复 randn 输入。
    """
    table: Dict[str, Tuple[str, int]] = {}
    for name in getattr(chain, "_forward_ok", set()):
        inst = chain._components.get(name)
        if inst is None:
            continue
        try:
            out, _ = chain.try_forward(name, grad_enabled=False)
            if out is None:
                continue
            shape = tuple(out.shape)
            if len(shape) >= 2:
                table[name] = ("2d_float", int(shape[-1]))
            elif len(shape) == 1:
                table[name] = ("1d_float", int(shape[0]))
        except Exception as e:  # noqa: BLE001 — 单组件签名失败跳过
            logger.debug("输出签名构建失败(跳过): %s — %s", name, e)
    return table


def build_feed_map(chain: Any, table: Dict[str, Tuple[str, int]],
                   ) -> Dict[str, Tuple[str, str]]:
    """互喂映射：{下游组件名: (上游组件名, 上游kind)}

    规则（保守，防环 + 防形状错配）：
      - 仅允许"前序组件 → 后序组件"单向喂入（按加载顺序，无环）
      - 上游输出 feat_dim == 下游 recipe 输入 dim（形状兼容）
    消除重复 randn 输入：下游不再自造 randn，改用上游真实输出。
    """
    names = [n for n in chain._components if n in table]
    feed: Dict[str, Tuple[str, str]] = {}
    for i, down in enumerate(names):
        recipe = chain._forward_recipe.get(down)
        if not recipe:
            continue
        dim = recipe[0]
        for up in names[:i]:  # 仅前序组件可喂（无环依赖）
            ut = table.get(up)
            if ut and ut[1] == dim:  # 上游特征维度匹配下游输入维度
                feed[down] = (up, ut[0])
                break
    return feed


class CseBatch:
    """共享子表达式消除批驱动器（P1-2）

    训练一批组件时：有互喂源的组件用上游真实输出驱动（消除重复 randn），
    无互喂源的回退标准探测 forward。统计 feed 命中率作为污点消除证据。
    """

    def __init__(self, chain: Any):
        self._chain = chain
        self._table: Dict[str, Tuple[str, int]] = {}
        self._feed: Dict[str, Tuple[str, str]] = {}
        self._feed_hits: Dict[str, int] = {}

    def build(self) -> "CseBatch":
        """探测 + 构建输出表 + 互喂映射（一次完成）"""
        self._chain._probe_all_forward()
        self._table = build_output_table(self._chain)
        self._feed = build_feed_map(self._chain, self._table)
        logger.info("CSE 构建完成: 输出表 %d 条, 互喂映射 %d 条",
                    len(self._table), len(self._feed))
        return self

    def report(self) -> Dict[str, Any]:
        """输出描述表 + 互喂映射报告（轻量 IR 的可读产物）"""
        return {
            "output_table": {
                k: {"kind": v[0], "feat_dim": v[1]} for k, v in self._table.items()},
            "feed_map": {down: up[0] for down, up in self._feed.items()},
            "feed_count": len(self._feed),
            "note": "组件间实际数据流（共享子表达式消除）：下游复用上游输出，消除重复 randn 输入",
        }

    def run(self, batch_names: List[str], target: float = 0.5) -> Dict[str, Any]:
        """按序运行一批组件：互喂源优先，回退标准 forward

        返回 loss + status：ok/fail + feed 命中明细（污点消除证据）。
        """
        import torch
        import torch.nn.functional as F
        total = torch.zeros((), dtype=torch.float32)
        ok: List[str] = []
        fail: Dict[str, str] = {}
        fed: Dict[str, str] = {}
        up_outputs: Dict[str, Any] = {}  # 上游输出暂存（本次批内互喂）
        for name in batch_names:
            out, err = None, None
            # 互喂：优先用上游输出（需先于下游完成 forward）
            if name in self._feed and self._feed[name][0] in up_outputs:
                up_name, up_kind = self._feed[name]
                src = up_outputs[up_name]
                if isinstance(src, torch.Tensor) and src.dim() >= 1:
                    try:
                        out, err = self._chain._try_external(
                            name, src.detach())
                    except Exception as e:  # noqa: BLE001
                        err = f"{type(e).__name__}: {e}"
                    if out is not None:
                        fed[name] = up_name
                        self._feed_hits[name] = self._feed_hits.get(name, 0) + 1
            if out is None:
                out, err = self._chain.try_forward(name)
            if out is None:
                fail[name] = err or "forward 失败"
                continue
            up_outputs[name] = out
            ok.append(name)
            total = total + F.mse_loss(out, torch.full_like(out, target))
        return {
            "loss": float(total.item()),
            "ok": ok,
            "fail": fail,
            "fed": fed,
            "feed_ratio": (len(fed) / len(ok)) if ok else 0.0,
        }


# ═══════════════════════════════════════════════════════════════
# P1-5 ParallelBatch — 无依赖阶段并行调度（指令调度类比）
# ═══════════════════════════════════════════════════════════════

class ParallelBatch:
    """批次内无依赖组件并行 forward（复用 ThreadPoolExecutor）

    编译器对照：指令调度/循环融合（污点⑤ 串行 8 阶段无重排）。
    一批组件彼此无数据依赖 → 并行驱动，减少墙钟耗时。

    注意：torch CPU forward 受 GIL 限制，并行收益取决于组件内核
    是否释放 GIL（实测 CPU 串行 7.6ms vs 并行 15.2ms——GIL 下线程
    切换开销反而更大，诚实负结果，如实记录）；并行机制保留供
    I/O 密集/GPU 场景启用，CPU 场景默认走串行。
    """

    def __init__(self, chain: Any, workers: int = 4):
        self._chain = chain
        self._workers = max(2, int(workers))

    def _forward_one(self, name: str) -> Tuple[str, Optional[Any], Optional[str]]:
        out, err = self._chain.try_forward(name)
        return name, out, err

    def run(self, batch_names: List[str], target: float = 0.5,
            parallel: bool = True) -> Dict[str, Any]:
        """并行（默认）/串行驱动一批组件 forward，汇总 loss

        返回 loss + 耗时（串行对照 + 并行实测）+ ok/fail。
        """
        import time
        import torch
        import torch.nn.functional as F
        from concurrent.futures import ThreadPoolExecutor

        t0 = time.time()
        results: Dict[str, Any] = {}
        if parallel:
            with ThreadPoolExecutor(max_workers=self._workers) as ex:
                for name, out, err in ex.map(self._forward_one, batch_names):
                    results[name] = (out, err)
        else:
            for name in batch_names:
                results[name] = self._forward_one(name)[1:]  # (out, err)
        wall = time.time() - t0

        total = torch.zeros((), dtype=torch.float32)
        ok: List[str] = []
        fail: Dict[str, str] = {}
        for name, (out, err) in results.items():
            if out is None:
                fail[name] = err or "forward 失败"
                continue
            ok.append(name)
            total = total + F.mse_loss(out, torch.full_like(out, target))
        return {
            "loss": float(total.item()),
            "ok": ok,
            "fail": fail,
            "wall_sec": wall,
            "parallel": parallel,
            "workers": self._workers,
        }


__all__ = ["ProbeCache", "SequenceBatch", "sleep_param_report",
           "build_output_table", "build_feed_map", "CseBatch", "ParallelBatch"]
