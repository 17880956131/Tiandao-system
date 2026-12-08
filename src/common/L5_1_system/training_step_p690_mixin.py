"""[P168] P690 权重落盘/跨会话合并 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：训练现场可训练参数分片落盘 + 跨会话加载合并（一次性）。
[P690-2 2026-10-13] 单文件 2.8GB → WeightSharder 分片（≤500MB/片）。
[P720 2026-11-09] 落盘粒度修复：写侧由"单目录聚合落盘"改为"按组件分目录落盘"，
    读侧改为"旧单目录 + 组件子目录"双读合并。根因：每步本步子集 ~185 键 <
    0.8*2399 恒触发 shard.py 衰减保护 → 全量挤 .partial，主仓库停在 10-26。
    按组件拆目录后，单组件首次落盘 _prev_keys=0 直接进主仓库。
"""
import os as _os
import shutil as _shutil

_SHARD_MODULE = "trainable_live"


class TrainingStepP690Mixin:
    """P690 权重持久化：分片落盘 + boot 跨会话合并。"""

    def _p690_merge_sidecar(self, trainable_comps):
        """首次训练步前把 sidecar 写回组件参数（一次性；P720 双读合并）。

        [P720 2026-11-09] 读侧双读：
          1) 先读旧单目录 trainable_live/（manifest 存在才读）——向后兼容
             2026-10-26 冻结的 2399 键旧主仓库；
          2) 再枚举 shards/trainable_live/ 下所有含 manifest.json 的子目录
             （跳过 .partial/.orphan/__pycache__/非目录），逐个取键表。
        优先级（写死，勿改）：子目录值覆盖旧单目录同键——子目录是本代按组件
        写入、对单组件完整且更新鲜；旧单目录仅作历史回退底。同层内先到先得
        （保留 _sv_norm 归一化去重语义）。

        [P720-stream 2026-11-09] 读侧由"全量 load_module"改为"先扫键、再按分片
        流入"。实测依据：旧单目录 2399 键全量反量化常驻 4.04GB，而真实参数只
        命中 174 键；该批内存从 14:39:40 起把 free 压到 0.62–1.63GB 触发
        P866-P4 连续跳过 55 次，直到 14:51–14:58 才归还约 4.0GB
        （14:32:18 avail=6.68GB → 14:39:40 free=0.62GB → 14:58:11 free=5.73GB）。
        现流程：
          a. list_keys 只扫 chunk header 建 key→(module, chunk) 索引，零数据解压；
          b. 从 trainable_comps 枚举真实需要的键（原名 + 归一化键）；
          c. 按分片分组，逐分片 load_chunk(only_names=...) 后立即 copy 到参数
             并丢弃该分片，峰值从 4.04GB 降到"单分片反量化"量级（最大约 512MB）。
        键选择语义与原实现逐项等价（不读数据由 _p690_selftest_plan() 离线校验）。
        """
        if getattr(self, "_p690_merged", False):
            return
        self._p690_merged = True
        try:
            import torch as _th
            from common.L5_0_core.path_canon import path_canon as _pc
            from common.L4_0_engines.infra.refine.shard import WeightSharder

            _sharder = WeightSharder()
            # —— 双读：第一层 旧单目录键表（只扫 header，不解数据）——
            _old_map = _sharder.list_keys(_SHARD_MODULE)
            _old_cnt = len(_old_map)
            _key_src = {}
            _seq_keys = []
            for _k, _cid in _old_map.items():
                _key_src[_k] = (_SHARD_MODULE, _cid)
                _seq_keys.append(_k)

            # —— 双读：第二层 组件子目录键表（子目录覆盖同键，子目录间先到先得）——
            _sub_root = _sharder._dir / _SHARD_MODULE
            _skip_names = {".partial", ".orphan", "__pycache__"}
            _sub_seen = set()
            _overridden = 0
            if _sub_root.is_dir():
                for _child in sorted(_sub_root.iterdir()):
                    if not _child.is_dir() or _child.name in _skip_names:
                        continue
                    if not (_child / "manifest.json").exists():
                        continue
                    _mod = "%s/%s" % (_SHARD_MODULE, _child.name)
                    try:
                        _m = _sharder.list_keys(_mod)
                    except Exception:  # noqa: BLE001 — 单子目录坏不拖死整读
                        continue
                    if not _m:
                        continue
                    for _k, _cid in _m.items():
                        if _k in _sub_seen:
                            continue
                        _sub_seen.add(_k)
                        if _k in _old_map:
                            _overridden += 1
                        else:
                            _seq_keys.append(_k)
                        _key_src[_k] = (_mod, _cid)
            _sub_cnt = len(_sub_seen)

            if not _key_src:
                # [历史兼容路径] 旧单文件 .npy 迁移：一次性，仍走全量 dict 匹配。
                _sd = _os.path.join(
                    _pc.canonicalize("data/weights/current"),
                    "trainable_live_state.npy")
                if not _os.path.exists(_sd):
                    return
                import numpy as _np
                _sv = _np.load(_sd, allow_pickle=True).item()
                _sharder.shard(_SHARD_MODULE, _sv)
                _shutil.move(_sd, _sd + ".migrated")
                self._logger.warning(
                    "[P690] 旧单文件已迁移至分片: %s", _sd)
                self._p690_apply_dict(_sv, trainable_comps, False, _old_cnt)
                return

            # [P915 Phase C] shape 漂移投影补齐开关（配置 p690.shape_projection_align，
            # 默认 false=零回归原 skip 行为；true=shape 不符时 numpy 截断/零填充补齐）。
            _p690_align_on = False
            try:
                from common.L3_0_base.config.config_router import (
                    load_yaml_config as _lyc)
                _p690_align_on = bool(
                    (_lyc("unified_training").get("p690", {}) or {})
                    .get("shape_projection_align", False))
            except Exception:  # noqa: BLE001 — L8 降级不补齐
                _p690_align_on = False

            # [P690-3] 归一化索引：剥离容器包装引入的 ".module." 段。只算键名，
            # 不碰数据；顺序严格沿用原 _sv 遍历顺序，先到先得不覆盖。
            _norm_key_of = {}
            for _k in _seq_keys:
                _nk = self._p690_norm_key(_k)
                if _nk not in _norm_key_of:
                    _norm_key_of[_nk] = _k

            # —— 枚举真实需要的键，规划每个参数的唯一来源分片 ——
            _wanted = []
            for _cn, _cp in trainable_comps.items():
                _i2n = {id(p): n for n, p in
                        getattr(_cp, "named_parameters", lambda: [])()}
                for _i, _p in enumerate(getattr(
                    _cp, "get_trainable_params", lambda: [])() or []):
                    _k = "%s.%s" % (_cn, _i2n.get(id(_p), "p%d" % (_i + 1)))
                    _wanted.append((_p, _k, self._p690_norm_key(_k)))

            _plan = []
            _by_chunk = {}
            for _p, _k, _nk in _wanted:
                _src_key = _k if _k in _key_src else _norm_key_of.get(_nk)
                if _src_key is None:
                    _plan.append((_p, None, None))
                    continue
                _loc = _key_src[_src_key]
                _by_chunk.setdefault(_loc, set()).add(_src_key)
                _plan.append((_p, _src_key, _loc))

            # —— 逐分片加载 → copy → 释放，峰值只保留当前分片 ——
            _hit = _skip = _miss = _aligned = 0
            _samples = []
            _locs = {}
            for _i, (_p, _sk, _loc) in enumerate(_plan):
                if _loc is None:
                    _miss += 1
                    if len(_samples) < 10:
                        _samples.append(_wanted[_i][1])
                    continue
                _locs.setdefault(_loc, []).append(_i)

            for _loc, _idxs in _locs.items():
                try:
                    _part = _sharder.load_chunk(
                        _loc[0], _loc[1], only_names=_by_chunk.get(_loc))
                except Exception:  # noqa: BLE001 — 单分片坏：该批计未命中
                    _part = {}
                for _i in _idxs:
                    _p, _sk, _ = _plan[_i]
                    _src = _part.get(_sk)
                    if _src is None:
                        _miss += 1
                        if len(_samples) < 10:
                            _samples.append(_wanted[_i][1])
                        continue
                    if tuple(_src.shape) != tuple(_p.shape):
                        # [P915 Phase C] shape 漂移：开开关则 numpy 截断/零填充补齐
                        _al = None
                        if _p690_align_on:
                            _al = self._p690_numpy_shape_align(
                                _src, tuple(_p.shape))
                        if _al is not None:
                            with _th.no_grad():
                                _p.copy_(_th.as_tensor(
                                    _al, dtype=_p.dtype))
                            _aligned += 1
                        else:
                            _skip += 1
                        continue
                    with _th.no_grad():
                        _p.copy_(_th.as_tensor(_src, dtype=_p.dtype))
                    _hit += 1
                _part = None      # 立即释放本分片反量化结果

            self._logger.warning(
                "[P690] 跨会话加载: shard=双读 stream=1 旧单目录键=%d 子目录键=%d "
                "覆盖同键=%d 命中=%d 形异补齐=%d 跳过形异=%d 未命中=%d/%d "
                "align_on=%s 分片批次=%d",
                _old_cnt, _sub_cnt, _overridden,
                _hit, _aligned, _skip, _miss, len(_key_src),
                _p690_align_on, len(_locs))
            if _samples:
                self._logger.warning(
                    "[P690] 跨会话未命中样例: %s", _samples[:10])
        except Exception as e:  # noqa: BLE001
            self._logger.warning("[P690] 跨会话合并失败(降级): %r", e)

    def _p690_apply_dict(self, _sv, trainable_comps, _align_on, _old_cnt=0):
        """[P720] 全量 dict 匹配：仅供 .npy 历史迁移回退路径使用（非常规路径）。"""
        import torch as _th
        _sv_norm = {}
        for _kk, _vv in _sv.items():
            _nk2 = self._p690_norm_key(_kk)
            if _nk2 not in _sv_norm:
                _sv_norm[_nk2] = _vv
        _hit = _skip = _miss = _aligned = 0
        _samples = []
        for _cn, _cp in trainable_comps.items():
            _i2n = {id(p): n for n, p in
                    getattr(_cp, "named_parameters", lambda: [])()}
            for _i, _p in enumerate(getattr(
                _cp, "get_trainable_params", lambda: [])() or []):
                _k = "%s.%s" % (_cn, _i2n.get(id(_p), "p%d" % (_i + 1)))
                _nk = self._p690_norm_key(_k)
                _src = _sv.get(_k)
                if _src is None:
                    _src = _sv_norm.get(_nk)
                if _src is None:
                    _miss += 1
                    if len(_samples) < 10:
                        _samples.append(_k)
                    continue
                if tuple(_src.shape) != tuple(_p.shape):
                    _al = None
                    if _align_on:
                        _al = self._p690_numpy_shape_align(
                            _src, tuple(_p.shape))
                    if _al is not None:
                        with _th.no_grad():
                            _p.copy_(_th.as_tensor(_al, dtype=_p.dtype))
                        _aligned += 1
                    else:
                        _skip += 1
                    continue
                with _th.no_grad():
                    _p.copy_(_th.as_tensor(_src, dtype=_p.dtype))
                _hit += 1
        self._logger.warning(
            "[P690] 跨会话加载: shard=npy迁移 旧单目录键=%d 命中=%d "
            "形异补齐=%d 跳过形异=%d 未命中=%d/%d align_on=%s",
            _old_cnt, _hit, _aligned, _skip, _miss, len(_sv), _align_on)
        if _samples:
            self._logger.warning(
                "[P690] 跨会话未命中样例: %s", _samples[:10])

    def _p690_save_live(self, trainable_comps, run_id="?"):
        """训练现场分片落盘：按组件分目录落盘（P720 粒度修复）。

        [P720 2026-11-09] 原实现把全部组件参数合并成一个 dict 一次性 shard：
        每步仅本步子集约 185 键 < 0.8*2399 → 恒被 shard.py 衰减保护拒绝覆写
        主仓库，全部挤进 .partial/（8 chunk 残留、manifest 每步覆写），主仓库
        停在 2026-10-26 不再更新。改为逐组件构建 {norm_key: arr} 并立即 shard
        到 trainable_live/<safe(comp)>：
          - 单组件首次落盘无 manifest → 直接进主仓库（0.8 判据 _prev_keys=0 不触发）；
          - 后续步该组件键数稳定（≥80% 前次）即正常更新；
          - 写完立即释放该 dict，峰值内存从"全组件同时驻留"降为"单组件驻留"。
        注意：shard.py 的 0.8 衰减保护语义不动（唯一防残缺覆写防线）。
        """
        try:
            from common.L4_0_engines.infra.refine.shard import WeightSharder

            # [P748 第1档] 落盘 int8 量化门控（默认 false → 原 raw fp32 行为）。
            _q8 = False
            try:
                from common.L3_0_base.config.config_router import \
                    load_yaml_config as _lyc
                _q8 = bool((_lyc("unified_training").get("quantization", {})
                            or {}).get("live_shards_int8", False))
            except Exception:  # noqa: BLE001 — L8 降级不量化
                _q8 = False
            _sharder = WeightSharder(quantize=_q8)

            _gok = 0; _reqg = 0
            _written_comps = 0; _written_keys = 0
            _main_hits = 0; _partial_hits = 0
            _fail_cnt = 0
            _partial_samples = []; _fail_samples = []
            for _cn, _cp in trainable_comps.items():
                _comp_dict = None
                try:
                    _comp_dict = {}
                    _i2n = {id(p): n for n, p in
                            getattr(_cp, "named_parameters", lambda: [])()}
                    for _i, _p in enumerate(getattr(
                        _cp, "get_trainable_params", lambda: [])() or []):
                        if getattr(_p, "requires_grad", False):
                            _reqg += 1
                            # [P711] 诚实口径：grad_ok 只统计实际回传梯度
                            if getattr(_p, "grad", None) is not None:
                                _gok += 1
                            _pn = _i2n.get(id(_p), "p%d" % (_i + 1))
                            # [P690-3] 保存侧同样归一化，使新旧分片键口径一致。
                            _comp_dict[self._p690_norm_key(
                                "%s.%s" % (_cn, _pn))] = \
                                _p.detach().cpu().numpy()
                    if not _comp_dict:
                        continue
                    # 落盘前记录主仓库 manifest 的 mtime(ns)，落盘后比对：
                    # 变了=写进主仓库；没变=被 0.8 判据拒绝改写 .partial。
                    # 用 mtime_ns 而非 created_at（后者秒级分辨率，同秒两步会撞）。
                    _sub = "%s/%s" % (
                        _SHARD_MODULE, self._p690_safe_comp_name(_cn))
                    _main_man = _sharder._dir / _sub / "manifest.json"
                    _before_mt = 0
                    if _main_man.exists():
                        try:
                            _before_mt = _main_man.stat().st_mtime_ns
                        except Exception:  # noqa: BLE001
                            _before_mt = 0
                    _idx = _sharder.shard(_sub, _comp_dict)
                    _after_mt = 0
                    if _main_man.exists():
                        try:
                            _after_mt = _main_man.stat().st_mtime_ns
                        except Exception:  # noqa: BLE001
                            _after_mt = 0
                    _written_comps += 1
                    _written_keys += len(_comp_dict)
                    if _after_mt != _before_mt:
                        _main_hits += 1
                    else:
                        _partial_hits += 1
                        if len(_partial_samples) < 5:
                            _partial_samples.append(_cn)
                except Exception as e:  # noqa: BLE001 — 单组件失败不拖死整批
                    _fail_cnt += 1
                    if len(_fail_samples) < 5:
                        _fail_samples.append("%s:%r" % (_cn, e))
                finally:
                    _comp_dict = None  # 立即释放，不跨组件累积
            # 单条汇总 info（禁止每组件一行淹没日志——生产每步 80+ 组件）
            if _written_comps or _fail_cnt:
                self._logger.info(
                    "[P690] 分片落盘完成(P720按组件): run_id=%s "
                    "components_written=%d keys_written=%d "
                    "grad_ok=%d requires_grad=%d 进主仓库=%d 被拒.partial=%d "
                    "失败=%d partial样例=%s 失败样例=%s",
                    run_id, _written_comps, _written_keys, _gok, _reqg,
                    _main_hits, _partial_hits, _fail_cnt,
                    _partial_samples[:5], _fail_samples[:5])
        except Exception as e:  # noqa: BLE001
            self._logger.warning("[P690] 落盘失败(降级不影响训练): %r", e)

    @staticmethod
    def _p690_norm_key(key):
        """[P690-3 2026-11-07] 参数键归一化：剥离容器包装产生的 ".module" 整段。

        背景：同一逻辑组件在不同装配深度下，named_parameters() 可能给出
        `proj_a.0.weight` 或 `proj_a.module.0.module.weight`。分片按名字精确匹配，
        两层差异即导致全量未命中（实测命中 4/175）。此处按 "." 切段并剔除
        整段等于 "module" 的段（不影响 module_list 等真实层名）。
        """
        try:
            return ".".join(p for p in str(key).split(".")
                            if p != "module")
        except Exception:  # noqa: BLE001 — 归一化失败保留原名
            return key

    @staticmethod
    def _p690_safe_comp_name(comp_name):
        """[P720 2026-11-09] 组件名 → 文件系统安全子目录名（确定性、稳定、≤64）。

        规则：Windows/跨平台非法字符 (\\ / : * ? " < > |) 与控制字符
        (0x00-0x1F, 0x7F) 替换为 "_"；".." 路径段替换为 "_"；点号保留。
        长度 > 64 → 截断 + "_" + sha1 前 12 位后缀保唯一。
        同一组件名每次映射必须稳定（无随机/时间因素），否则跨步目录漂移。
        """
        import hashlib as _hl
        import re as _re
        s = str(comp_name)
        s = _re.sub(r'[\\/:*?"<>|\x00-\x1f\x7f]', "_", s)
        s = s.replace("..", "_")
        if len(s) <= 64:
            return s
        digest = _hl.sha1(s.encode("utf-8", "ignore")).hexdigest()[:12]
        return s[:64 - 1 - len(digest)] + "_" + digest

    @staticmethod
    def _p690_numpy_shape_align(src, target_shape):
        """[P915 Phase C] numpy shape 漂移补齐：维度数相同但某维度大小不同→
        大维截断 / 小维零填充。维度数不同或对齐失败→返回 None（诚实 skip）。

        用途：gen_002 类 shape_diff（如 language_four_head.0: 8x1024 vs 8x896
        双装配维度漂移）——dim0=8 相同、dim1 1024→896 截断取前 896 列。
        vocab 维度差异（词表 151936 vs 32k）不走本方法（走 vocab_policy，
        embedding 不可平均）；本方法仅对齐同维度数的大小漂移。
        """
        import numpy as _np
        try:
            src_shape = tuple(src.shape)
            if len(src_shape) != len(target_shape):
                return None  # 维度数不同，不强行对齐
            slices = []
            pads = []
            for s, t in zip(src_shape, target_shape):
                if s == t:
                    slices.append(slice(None))
                    pads.append((0, 0))
                elif s > t:
                    slices.append(slice(0, t))  # 大→小：截断
                    pads.append((0, 0))
                else:
                    slices.append(slice(None))  # 小→大：零填充
                    pads.append((0, t - s))
            cropped = src[tuple(slices)]
            if any(p != (0, 0) for p in pads):
                return _np.pad(cropped, pads, mode="constant").astype(
                    src.dtype)
            return cropped
        except Exception:  # noqa: BLE001 — 对齐失败诚实 skip
            return None
