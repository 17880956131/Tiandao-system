# -*- coding: utf-8 -*-
"""
语言权重持久化与推理加载 — Phase 10-补丁6 P0-1

审计实锤（Phase 10-补丁5）：词表统一后（训练/推理均 2048），但推理 core 仍
新建随机实例——8ep×600 训练产物（四头/矩阵/全局意识态）未持久化加载 → 生成乱码。
本模块：训练产物 checkpoint 落盘 + 推理加载，闭合"训练→落盘→推理加载→语言表达"。

分工（复用不重造）：
  - TrainingGenerationStack：薄世代快照 = 演化度量（可审计轨迹）
  - 本模块 LanguageCheckpoint：完整可加载权重 = 推理加载（core/bridge/gs 直接消费）

L8：checkpoint 缺失/损坏 → load 返回 False，推理回退随机实例不 crash。
L13：get_activation_report 报告路径/vocab_size/加载状态。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
from typing import Any, Dict, Optional, Tuple

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("LanguageCheckpoint")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "cognitive", "language_checkpoint.yaml",
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("language_checkpoint", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("language_checkpoint 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("language_checkpoint", {}) or {})
    except Exception as e:
        logger.warning("语言权重持久化配置加载失败（用缺省）: %s", e)
    return {}


def _shape_route(ref_sd: Dict[str, Any],
                 candidate: Dict[str, Any],
                 ) -> Tuple[Dict[str, Any], Dict[str, Tuple[Any, int]], int]:
    """按 shape 把候选键分三类：可直接 load / 可沿增长维前缀拷贝 / 必须丢弃。

    `load_state_dict(strict=False)` 只放过 missing / unexpected 键，**size mismatch 一律
    抛 RuntimeError**，且抛错会连累整块（整个 core 或整片）被放弃。词表扩展后
    checkpoint 的 embedding / lm_head 等 vocab 相关层尺寸落后于模型（实测 2048 vs 2085），
    一片里 9 个失配键就会连累其余数百个正常键。

    "可前缀拷贝"判据收得很紧：维数相同、**恰好一维不等**、且 ckpt 该维**更小**。
    该判据成立的前提是新词追加在末位——见 `VocabGrowth._extend_decoder`
    （`new.data[:n] = old`、`new.data[n:] = kv`），前 n 行与 checkpoint 严格一一对应。

    返回 (matched, grown, dropped)；grown 的值为 (张量, 增长维下标)。
    """
    matched: Dict[str, Any] = {}
    grown: Dict[str, Tuple[Any, int]] = {}
    dropped = 0
    for k, v in candidate.items():
        ref = ref_sd.get(k)
        if ref is None:
            matched[k] = v          # 模型无此键 → 交给 strict=False 判 unexpected
            continue
        if tuple(ref.shape) == tuple(v.shape):
            matched[k] = v
            continue
        d = None
        if v.dim() == ref.dim():
            diffs = [i for i, (a, b) in enumerate(zip(v.shape, ref.shape)) if a != b]
            if len(diffs) == 1 and v.shape[diffs[0]] < ref.shape[diffs[0]]:
                d = diffs[0]
        if d is None:
            dropped += 1
        else:
            grown[k] = (v, d)
    return matched, grown, dropped


def _apply_grown(ref_sd: Dict[str, Any],
                 grown: Dict[str, Tuple[Any, int]]) -> Tuple[int, bool]:
    """沿增长维把 ckpt 张量做前缀拷贝回模型参数，新词位置保留模型初始化值。

    `ref_sd` 取自 `state_dict()`，是 detached 的**存储引用**（不是克隆），
    因此 `narrow(...).copy_()` 直接落到真实参数上。
    返回 (成功键数, 写回校验是否通过)；校验对首个键抽样 `torch.equal`，
    避免"计数增加了但实际没写进去"的静默假成功。
    """
    import torch as _torch
    ok, checked, verified = 0, False, False
    for k, (v, d) in grown.items():
        try:
            ref = ref_sd[k]
            src = v.to(ref.dtype)
            with _torch.no_grad():
                ref.narrow(d, 0, v.shape[d]).copy_(src)
            ok += 1
            if not checked:
                checked = True
                n = min(8, int(v.shape[d]))
                with _torch.no_grad():
                    verified = bool(_torch.equal(
                        ref.narrow(d, 0, n).detach().to("cpu").contiguous(),
                        src.narrow(d, 0, n).detach().to("cpu").contiguous()))
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("前缀拷贝失败 %s: %s", k, e)
    return ok, (verified if checked else True)


def _collect_arch_signature(bridge: Any, core: Any) -> Dict[str, int]:
    """[P48-R4] 采集当前架构签名（四头/矩阵维度），用于 checkpoint 匹配校验。

    半加载崩溃根因（R23 实证）：旧 checkpoint（维度/层数不同）被 strict=False
    静默半加载 → 四头/core 混合状态 → forward 崩溃。签名校验使异配置整体拒绝。
    L8：任一来源缺失 → 该键跳过（不 crash）。
    """
    sig: Dict[str, int] = {}
    try:
        if bridge is not None:
            sig["d_model"] = int(getattr(bridge, "d_model", 0) or 0)
            sig["d_k"] = int(getattr(bridge, "d_k", 0) or 0)
            sig["num_heads"] = int(getattr(bridge, "num_heads", 0) or 0)
            fh = getattr(bridge, "_four_head", None)
            sig["num_layers"] = int(getattr(fh, "num_layers", 1) or 1)
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("语言权重签名采集: bridge 跳过: %s", e)
    try:
        if core is not None:
            sig["entity_dim"] = int(getattr(core, "entity_dim", 0) or 0)
            sig["relation_dim"] = int(getattr(core, "relation_dim", 0) or 0)
            sig["state_dim"] = int(getattr(core, "state_dim", 0) or 0)
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("语言权重签名采集: core 跳过: %s", e)
    return {k: v for k, v in sig.items() if v > 0}


class LanguageCheckpoint(BaseSingleton):
    """训练产物持久化/加载（单例）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        ckpt_path = cfg.get("checkpoint_path", "data/checkpoints/language_bridge.pt")
        self.checkpoint_path = ckpt_path if os.path.isabs(ckpt_path) \
            else os.path.join(_PROJECT_ROOT, ckpt_path)
        self.auto_load = bool(cfg.get("auto_load", True))
        if not self.enabled:
            self.failed_reason = "language_checkpoint.enabled=false（L8 降级）"
            logger.warning("语言权重持久化未启用（配置关闭）")
            return
        self._call_stats: Dict[str, int] = {
            "save": 0, "load": 0, "load_fail": 0,
        }
        self.ok = True
        logger.info("语言权重持久化激活: path=%s auto_load=%s",
                    self.checkpoint_path, self.auto_load)

    # ── 分片持久化（WeightSharder 归位接入 [2026-10-10]） ──
    # 此前 save_language_weights 直接 torch.save 单文件（3.2GB language_bridge.pt），
    # 绕过已存在的 WeightSharder（infra/refine/shard.py，≤500MB 分片+manifest）——
    # "声明≠消费"又一实例。此处归位：分片优先，失败 L8 回退单文件；加载分片优先，
    # 无分片回退旧单文件（兼容存量）。

    def _save_sharded(self, payload: Dict[str, Any]) -> bool:
        """payload → WeightSharder 分片（data/weights/shards/language/，≤500MB/片）。

        _meta（arch_signature/vocab_size/loss 等非张量）单独存 meta.json。
        返回 True=分片落盘成功；False=失败（调用方回退 torch.save 单文件）。
        """
        try:
            import json
            import numpy as np
            from common.L4_0_engines.infra.refine import WeightSharder
            meta = payload.get("_meta")
            np_w: Dict[str, Any] = {}
            for k, v in payload.items():
                if k == "_meta":
                    continue
                if hasattr(v, "detach"):
                    v = v.detach().cpu().numpy()
                np_w[k] = np.asarray(v)
            sharder = WeightSharder(max_chunk_mb=500)
            _main_dir = sharder._dir / "language"
            _main_manifest = _main_dir / "manifest.json"
            _before_mtime = (_main_manifest.stat().st_mtime_ns
                             if _main_manifest.exists() else 0)
            idx = sharder.shard("language", np_w)
            # [P879-15] 主仓库写入校验：WeightSharder.shard() 在"新键数 < 旧键数 80%"
            # 时会静默把落点改指 .partial/ 且照常返回 ShardIndex，调用方无从得知。
            # 若无条件写 meta，就会出现"meta 说 vocab=2085 / 主分片仍是 2048"的撕裂
            # ——2026-11-12 实测事故：14:24:45 落了 1 片 106MB 进 .partial/，meta 却
            # 写进主目录，直接导致重启后前缀拷贝兜底。此处以主 manifest 是否被本次
            # 更新为判据，未更新则拒绝写 meta 并交调用方回退单文件。
            _after_mtime = (_main_manifest.stat().st_mtime_ns
                            if _main_manifest.exists() else 0)
            if meta is not None:
                if _after_mtime == _before_mtime:
                    logger.warning(
                        "语言权重分片未落主仓库(疑似规模衰减→.partial)，"
                        "跳过 meta 写入以防 meta 与分片撕裂")
                    return False
                meta_path = _main_dir / "meta.json"
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False)
            logger.info("语言权重分片落盘: %d chunks %.1f MB",
                        idx.total_chunks, idx.total_size_mb)
            return True
        except Exception as e:  # noqa: BLE001 — L8 回退单文件
            logger.warning("语言权重分片失败(回退单文件): %s", e)
            return False

    def _load_sharded(self) -> Optional[Dict[str, Any]]:
        """从分片重建完整 payload（np→torch CPU 张量 + _meta）。

        分片不存在/损坏 → None（调用方回退旧单文件 torch.load）。
        """
        try:
            import json
            import numpy as np
            import torch as _torch
            from common.L4_0_engines.infra.refine import WeightSharder
            sharder = WeightSharder(max_chunk_mb=500)
            mod_dir = sharder._dir / "language"
            manifest = mod_dir / "manifest.json"
            if not manifest.exists():
                return None
            idx = json.loads(manifest.read_text(encoding="utf-8"))
            total = int(idx.get("total_chunks", 0))
            payload: Dict[str, Any] = {}
            for cid in range(total):
                chunk = sharder.load_chunk("language", cid)
                for k, arr in chunk.items():
                    payload[k] = _torch.from_numpy(np.asarray(arr))
            meta_path = mod_dir / "meta.json"
            if meta_path.exists():
                payload["_meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
            logger.info("语言权重从分片重建: %d chunks %d 键",
                        total, len(payload))
            return payload
        except Exception as e:  # noqa: BLE001 — L8 回退
            logger.warning("语言权重分片重建失败(回退单文件): %s", e)
            return None

    def _load_sharded_streaming(self, bridge: Any, core: Any,
                                gs: Any) -> Optional[int]:
        """逐分片加载并立即分发到目标实例，不累积全量 payload。

        返回 None = 分片不可用（调用方回退全量/单文件路径）；
        返回 -1 = 架构签名不匹配（整体拒绝）；
        返回 >=0 = 已分发键数。

        内存动机（[2026-11-12] 实测 tmp/p_lc_mem_probe.py）：
          - data/weights/shards/language/ 共 10 片 3054 键 = 5044 MB，
            键前缀全部落在 core./four_head./gs./jepa.（0 键多余）；
          - 全量路径把 5044 MB 全部读进 payload 再统一 load_state_dict，
            装配期 core 参数本体已在内存 → 两份并存，峰值 10 GB 量级；
          - 逐片分发后单分片峰值 ≤ 854 MB×2，payload 不残留。
        等价性：load_state_dict(assign=False) 对同一模块可多次调用，
        每个键恰好 copy_ 一次，最终参数与全量路径逐位相同。
        """
        try:
            import json
            import numpy as np
            import torch as _torch
            from common.L4_0_engines.infra.refine import WeightSharder
        except Exception as e:  # noqa: BLE001 — L8 回退全量
            logger.debug("_load_sharded_streaming 执行失败: %s", e)
            return None
        try:
            sharder = WeightSharder(max_chunk_mb=500)
            mod_dir = sharder._dir / "language"
            manifest = mod_dir / "manifest.json"
            if not manifest.exists():
                return None
            meta: Dict[str, Any] = {}
            meta_path = mod_dir / "meta.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    logger.warning("_load_sharded_streaming 执行失败: %s", e)
                    meta = {}
            # [P1035-词表断层] 缺口先行告警：checkpoint 若比当前词表少词，
            # 缺的行在加载后必然是「模型初始化值」而非训练值，必须让这件事被看见，
            # 否则生成异常会被误判为"模型没训好"而不是"词根本没存下来"。
            _gap = int((meta or {}).get("vocab_gap", 0) or 0)
            if _gap > 0:
                logger.warning(
                    "语言权重流式: checkpoint 缺 %d 词（声明 %s / 实际 %s）→ "
                    "缺口行加载后为模型初始化值（非训练值）",
                    _gap, (meta or {}).get("vocab_size_declared"),
                    (meta or {}).get("vocab_size"))
            # 架构签名先行校验：不匹配则不加载任何张量直接拒绝
            ckpt_sig = (meta or {}).get("arch_signature") or {}
            cur_sig = _collect_arch_signature(bridge, core)
            if ckpt_sig:
                mismatch = [k for k in set(ckpt_sig) & set(cur_sig)
                            if ckpt_sig.get(k) not in (None, 0)
                            and ckpt_sig[k] != cur_sig[k]]
                if mismatch:
                    logger.warning("语言权重加载: 架构签名不匹配 %s（checkpoint %s vs 当前 %s）→ "
                                   "整体拒绝加载，回退随机实例", mismatch, ckpt_sig, cur_sig)
                    return -1
            idx = json.loads(manifest.read_text(encoding="utf-8"))
            total = int(idx.get("total_chunks", 0))
            loaded = 0
            jepa_model = None
            # state_dict() 只取一次：其张量是 detached 存储引用，前缀拷贝可直接写回真实参数。
            ref_core: Dict[str, Any] = core.state_dict() if core is not None else {}
            for cid in range(total):
                chunk = sharder.load_chunk("language", cid)
                if not chunk:
                    continue
                groups: Dict[str, Dict[str, Any]] = {
                    "core.": {}, "four_head.": {}, "gs.": {}, "jepa.": {},
                }
                for k, arr in chunk.items():
                    for pfx in groups:
                        if k.startswith(pfx):
                            groups[pfx][k[len(pfx):]] = _torch.from_numpy(
                                np.asarray(arr))
                            break
                if core is not None and groups["core."]:
                    try:
                        sd, grown, dropped = _shape_route(ref_core, groups["core."])
                        n_g, verified = _apply_grown(ref_core, grown) if grown else (0, True)
                        if grown and not verified:
                            logger.warning(
                                "语言权重流式: core 分片%d 前缀拷贝写回校验失败，键数可能虚增", cid)
                        if dropped:
                            logger.warning(
                                "语言权重流式: core 分片%d 形状不匹配 %d 键(剔除，其余照常加载)",
                                cid, dropped)
                        if n_g:
                            logger.info(
                                "语言权重流式: core 分片%d 沿增长维前缀拷贝 %d 键"
                                "（末位新词保留初始化）", cid, n_g)
                        missing, unexpected = core.load_state_dict(sd, strict=False)
                        loaded += len(sd) - len(unexpected) + n_g
                    except Exception as e:  # noqa: BLE001 — L8
                        logger.warning("语言权重流式: core 分片%d 失败(跳过): %s", cid, e)
                if bridge is not None and groups["four_head."] \
                        and hasattr(bridge, "_four_head"):
                    try:
                        missing, unexpected = bridge._four_head.load_state_dict(
                            groups["four_head."], strict=False)
                        loaded += len(groups["four_head."]) - len(unexpected)
                    except Exception as e:  # noqa: BLE001 — L8
                        logger.warning("语言权重流式: 四头分片%d 失败(跳过): %s", cid, e)
                g = groups["gs."]
                if gs is not None and g:
                    try:
                        if "state_vec" in g and hasattr(gs, "_state_vec_param"):
                            gs._state_vec_param.data.copy_(g["state_vec"])
                        if "hamiltonian" in g and hasattr(gs, "_hamiltonian_param"):
                            gs._hamiltonian_param.data.copy_(g["hamiltonian"])
                        ip = getattr(gs, "_input_proj", None)
                        if ip is not None:
                            if "input_proj.weight" in g:
                                ip.weight.data.copy_(g["input_proj.weight"])
                            if "input_proj.bias" in g:
                                ip.bias.data.copy_(g["input_proj.bias"])
                        loaded += 1
                    except Exception as e:  # noqa: BLE001 — L8
                        logger.warning("语言权重流式: 全局态分片%d 失败(跳过): %s", cid, e)
                if groups["jepa."]:
                    try:
                        if jepa_model is None:
                            from common.L4_0_engines.cognitive.world_model_train import (
                                WorldModelTrainHook,
                            )
                            _wmh = WorldModelTrainHook.get_instance()
                            jepa_model = _wmh._ensure_model() if _wmh else None
                        if jepa_model is not None:
                            missing, unexpected = jepa_model.load_state_dict(
                                groups["jepa."], strict=False)
                            loaded += len(groups["jepa."]) - len(unexpected)
                    except Exception as e:  # noqa: BLE001 — L8
                        logger.warning("语言权重流式: JEPA 分片%d 失败(跳过): %s", cid, e)
                del chunk, groups
            logger.info("语言权重流式加载完成: %d 分片 %d 键 (vocab=%s, loss=%s)",
                        total, loaded, meta.get("vocab_size"), meta.get("loss"))
            return loaded
        except Exception as e:  # noqa: BLE001 — L8 回退全量
            logger.warning("语言权重流式加载异常(回退全量): %s", e)
            return None

    # ── 保存（训练产物 → checkpoint） ──

    def save_language_weights(self, path: Optional[str] = None,
                              bridge: Any = None, core: Any = None,
                              gs: Any = None, loss: float = 0.0) -> bool:
        """落盘 四头 + core 全量 + 全局意识态 + 元数据（vocab_size/loss）"""
        if not self.ok:
            return False
        target = path or self.checkpoint_path
        import torch
        payload: Dict[str, Any] = {}
        vocab_size = 0
        # [P1035-词表断层] 双口径：声明容量（属性）与实际行数（张量）必须分开落盘，
        # 否则"2085 vs 2048"的缺口只活在日志里，下次加载无从判断缺了哪些词。
        vocab_declared = 0
        vocab_gap = 0
        try:
            if core is not None:
                for k, v in core.state_dict().items():
                    payload[f"core.{k}"] = v
                # [P879-15] meta 的 vocab_size 必须等于 embedding 实际行数，不能取
                # concept_decoder.vocab_size 这个"声称容量"——词表扩容(VocabGrowth)
                # 只改 embedding/lm_head 行数，属性可能已被 get_vocab_capacity() 的
                # tokenizer 对齐护栏抬到新值，两者可长期不一致。2026-11-12 实测：
                # 属性 2085 / 权重 2048，meta 写 2085 使加载侧误判 checkpoint 版本。
                _cd = getattr(core, "concept_decoder", None)
                _emb = getattr(_cd, "embedding", None)
                _w = getattr(_emb, "weight", None)
                _declared = int(getattr(_cd, "vocab_size", 0) or 0)
                _actual = 0
                try:
                    _shape = getattr(_w, "shape", None)
                    if _shape is not None and len(_shape) > 0:
                        _actual = int(_shape[0])
                except Exception as e:  # noqa: BLE001 — L8：取不到则退回声明值
                    logger.error("save_language_weights 执行失败: %s", e)
                    _actual = 0
                if _actual:
                    vocab_declared = int(_declared or 0)
                    if _declared and _actual != _declared:
                        # [P1035-词表断层] 不静默：缺口必须记进 meta。原实现只打 warning
                        # 然后"以实际为准"，缺口在落盘后即消失，加载侧永远不知道
                        # 这一代比词表少了多少个词（2026-11-15 实测 2085 vs 2048）。
                        vocab_gap = max(0, int(_declared) - int(_actual))
                        logger.error(
                            "语言权重保存: vocab 声明 %d ≠ embedding 实际 %d"
                            "（缺口 %d 词，将记入 meta）",
                            _declared, _actual, vocab_gap)
                    vocab_size = _actual
                else:
                    vocab_size = _declared
                    vocab_declared = int(_declared or 0)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("语言权重保存: core 提取失败(跳过): %s", e)
        try:
            if bridge is not None and hasattr(bridge, "_four_head"):
                for k, v in bridge._four_head.state_dict().items():
                    payload[f"four_head.{k}"] = v
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("语言权重保存: 四头提取失败(跳过): %s", e)
        try:
            if gs is not None:
                if hasattr(gs, "_state_vec_param"):
                    payload["gs.state_vec"] = gs._state_vec_param.detach().clone()
                if hasattr(gs, "_hamiltonian_param"):
                    payload["gs.hamiltonian"] = gs._hamiltonian_param.detach().clone()
                ip = getattr(gs, "_input_proj", None)
                if ip is not None:
                    payload["gs.input_proj.weight"] = ip.weight
                    payload["gs.input_proj.bias"] = ip.bias
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("语言权重保存: 全局态提取失败(跳过): %s", e)
        # [P0-B2 联动断点修复] JEPA 世界模型权重随 checkpoint 落盘
        # （此前被训练但不落盘 → 每次重启回随机初始化，跨会话知识丢失）
        try:
            from common.L4_0_engines.cognitive.world_model_train import (
                WorldModelTrainHook,
            )
            _wmh = WorldModelTrainHook.get_instance()
            _jepa = getattr(_wmh, "_model", None) if _wmh else None
            if _jepa is not None:
                for k, v in _jepa.state_dict().items():
                    payload[f"jepa.{k}"] = v
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("语言权重保存: JEPA 提取失败(跳过): %s", e)
        if not payload:
            logger.warning("语言权重保存: 无权重可保存")
            return False
        payload["_meta"] = {"vocab_size": vocab_size,
                            # [P1035-词表断层] 双口径留痕：加载侧据此判断"这一代是否
                            # 比当前词表少词"，并对缺口行明确报告其为初始化值。
                            "vocab_size_declared": vocab_declared,
                            "vocab_gap": vocab_gap,
                            "loss": float(loss),
                            "timestamp": __import__("time").strftime(
                                "%Y-%m-%d %H:%M:%S"),
                            "arch_signature": _collect_arch_signature(bridge, core)}
        try:
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            # [2026-10-10] 分片优先（WeightSharder 归位）：大权重按 ≤500MB 分片落盘，
            # 不再写 3.2GB 单文件；分片失败 L8 回退单文件（保底可加载）。
            # [2026-10-10 P585续] path 非 None（意识快照等场景）→ 跳过权威分片目录，
            # 直接单文件写 path——否则服务快照会无视 path 用内存权重覆盖
            # data/weights/shards/language/（权威分片）→ manifest 被污染成服务内存键集。
            if path is None and self._save_sharded(payload):
                self._call_stats["save"] += 1
                logger.info("语言权重分片落盘完成 (vocab=%d, loss=%.4f)",
                            vocab_size, loss)
                return True
            torch.save(payload, target)
            self._call_stats["save"] += 1
            logger.info("语言权重已落盘: %s (%d 键, vocab=%d, loss=%.4f)",
                        target, len(payload), vocab_size, loss)
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("语言权重落盘失败: %s", e)
            return False

    # ── 加载（checkpoint → 推理实例） ──

    def load_language_weights(self, path: Optional[str] = None,
                              bridge: Any = None, core: Any = None,
                              gs: Any = None) -> bool:
        """加载到推理实例（逐模块，L8 跳过失败键不 crash）"""
        if not self.ok:
            return False
        target = path or self.checkpoint_path
        import torch
        # [2026-11-12] 流式优先（主路径，path 未显式指定时）：
        # 装配期 core 参数本体已在内存，全量 payload 5044MB 与之并存 → 峰值 10GB 量级。
        # 逐片分发后峰值降为单分片量级；每键仍恰好 copy_ 一次，结果与全量路径逐位相同。
        if path is None:
            streamed = self._load_sharded_streaming(bridge, core, gs)
            if streamed is not None:
                if streamed < 0:
                    self._call_stats["load_fail"] += 1
                    return False
                self._call_stats["load"] += 1
                return streamed > 0
        # [2026-10-10] 分片优先：data/weights/shards/language/ 存在 → 从分片重建；
        # 无分片 → 回退旧单文件 torch.save（兼容存量 checkpoint）。
        try:
            payload = self._load_sharded()
        except Exception as e:  # noqa: BLE001 — L8 回退
            logger.warning("语言权重分片加载异常(回退单文件): %s", e)
            payload = None
        if payload is None:
            if not os.path.exists(target):
                logger.warning("语言权重加载: 文件缺失 %s（推理回退随机实例）", target)
                self._call_stats["load_fail"] += 1
                return False
            try:
                payload = torch.load(target, map_location="cpu")
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("语言权重加载: 文件损坏 %s: %s", target, e)
                self._call_stats["load_fail"] += 1
                return False
        loaded = 0
        # [P48-R4] 架构签名校验：checkpoint 签名 vs 当前实例，不匹配 → 整体拒绝
        # （杜绝 strict=False 半加载导致的维度/层数/头数错乱崩溃——R23 删文件才能验证的元凶）。
        # 兼容：无签名老 checkpoint（arch_signature 缺失）→ 跳过校验保持旧行为（键级 L8）。
        meta = payload.get("_meta", {})
        # [P1035-词表断层] 同流式路径：缺口必须被看见（见 _load_sharded_streaming 注释）
        _gap = int((meta or {}).get("vocab_gap", 0) or 0)
        if _gap > 0:
            logger.warning(
                "语言权重加载: checkpoint 缺 %d 词（声明 %s / 实际 %s）→ "
                "缺口行加载后为模型初始化值（非训练值）",
                _gap, (meta or {}).get("vocab_size_declared"),
                (meta or {}).get("vocab_size"))
        ckpt_sig = meta.get("arch_signature") or {}
        cur_sig = _collect_arch_signature(bridge, core)
        if ckpt_sig:
            mismatch = [k for k in set(ckpt_sig) & set(cur_sig)
                        if ckpt_sig.get(k) not in (None, 0) and ckpt_sig[k] != cur_sig[k]]
            if mismatch:
                logger.warning("语言权重加载: 架构签名不匹配 %s（checkpoint %s vs 当前 %s）→ "
                               "整体拒绝加载，回退随机实例（不半加载不崩溃）",
                               mismatch, ckpt_sig, cur_sig)
                self._call_stats["load_fail"] += 1
                return False
        # core（矩阵 + 概念流解码器）
        if core is not None:
            try:
                sd = {k[len("core."):]: v for k, v in payload.items()
                      if k.startswith("core.")}
                _ref = core.state_dict()
                sd, _grown, _dropped = _shape_route(_ref, sd)
                _n_g, _ok = _apply_grown(_ref, _grown) if _grown else (0, True)
                if _grown and not _ok:
                    logger.warning("语言权重加载: core 前缀拷贝写回校验失败，键数可能虚增")
                if _dropped:
                    logger.warning("语言权重加载: core 形状不匹配 %d 键(剔除，其余照常加载)",
                                   _dropped)
                if _n_g:
                    logger.info("语言权重加载: core 沿增长维前缀拷贝 %d 键（末位新词保留初始化）",
                                _n_g)
                missing, unexpected = core.load_state_dict(sd, strict=False)
                # [P1035] 原此处连续两行累加（第二行重复），loaded 虚高近一倍；
                # 流式路径只有一行，两条路径统计口径因此不一致 → 计数不可比。
                loaded += len(sd) - len(unexpected) + _n_g
                if missing:
                    logger.warning("语言权重加载: core 缺 %d 键（跳过）", len(missing))
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("语言权重加载: core 失败(跳过): %s", e)
        # 四头
        if bridge is not None and hasattr(bridge, "_four_head"):
            try:
                sd4 = {k[len("four_head."):]: v for k, v in payload.items()
                       if k.startswith("four_head.")}
                bridge._four_head.load_state_dict(sd4, strict=False)
                loaded += len(sd4)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("语言权重加载: 四头失败(跳过): %s", e)
        # 全局意识态
        if gs is not None:
            try:
                if "gs.state_vec" in payload and hasattr(gs, "_state_vec_param"):
                    gs._state_vec_param.data.copy_(payload["gs.state_vec"])
                if "gs.hamiltonian" in payload and hasattr(gs, "_hamiltonian_param"):
                    gs._hamiltonian_param.data.copy_(payload["gs.hamiltonian"])
                ip = getattr(gs, "_input_proj", None)
                if ip is not None:
                    if "gs.input_proj.weight" in payload:
                        ip.weight.data.copy_(payload["gs.input_proj.weight"])
                    if "gs.input_proj.bias" in payload:
                        ip.bias.data.copy_(payload["gs.input_proj.bias"])
                loaded += 1
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("语言权重加载: 全局态失败(跳过): %s", e)
        # [P0-B2 联动断点修复] JEPA 世界模型恢复（恢复后跨会话知识延续）
        jepa_sd = {k[len("jepa."):]: v for k, v in payload.items()
                   if k.startswith("jepa.")}
        if jepa_sd:
            try:
                from common.L4_0_engines.cognitive.world_model_train import (
                    WorldModelTrainHook,
                )
                _wmh = WorldModelTrainHook.get_instance()
                _jepa = _wmh._ensure_model() if _wmh else None
                if _jepa is not None:
                    _jepa.load_state_dict(jepa_sd, strict=False)
                    loaded += len(jepa_sd)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("语言权重加载: JEPA 恢复失败(跳过): %s", e)
        meta = payload.get("_meta", {})
        self._call_stats["load"] += 1
        logger.info("语言权重已加载: %s (%d 键, vocab=%s, loss=%s)",
                    target, loaded, meta.get("vocab_size"), meta.get("loss"))
        return loaded > 0

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "LanguageCheckpoint (Phase 10-补丁6 P0-1)",
            "ok": self.ok,
            "enabled": self.enabled,
            "checkpoint_path": self.checkpoint_path,
            "auto_load": self.auto_load,
            "checkpoint_exists": os.path.exists(self.checkpoint_path),
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
        }


__all__ = ["LanguageCheckpoint"]

