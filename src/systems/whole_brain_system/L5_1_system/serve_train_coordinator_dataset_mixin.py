# -*- coding: utf-8 -*-
"""ServeTrainCoordinator 数据集训练 Mixin — [P873] 真实数据集接入训练循环

将 data/datasets 的真实样本（apple 文本/特征等）配置化接入协调器
batch 构造优先级链（感知实时 > 数据集轮换 > 真实语料 > unavailable），
让静态真实数据周期性喂养训练，替代语言区恒定占位 loss。

设计约束：
- 配置驱动（P363）：路径/开关/批量大小/轮换间隔全走 unified_training.yaml
  dataset_train 段；读配置失败 → 默认关闭（零回归）。
- 内存友好（P866）：不缓存全量数据集，每 tick 轮转采样小批（加载即用即弃）；
  文本按确定性哈希编码 token（复用语言区自监督：预测下一 token）。
- 不建独立模块（P145）：作为 Mixin 由主类继承（P168 扩展模式）。
- 禁假红线（L6）：样本来自真实数据集文件，_source="dataset_real"/
  _simulated=False 如实标注；无真实像素帧时 images 显式 None（P0-2 降级语义，
  不硬凑占位）。
"""

from typing import Any, Dict, List, Optional


import logging

_logger = logging.getLogger(__name__)


class ServeTrainCoordinatorDatasetMixin:
    """真实数据集接入训练循环 Mixin。

    依赖主类属性：_call_stats（统计计数）、_total_trained_steps（轮换游标基准）。
    仅新增方法，不重写主类任何方法。
    """

    # ── 数据集配置（惰性读取，L8：配置缺失/关闭零回归）──────────────────
    def _dataset_cfg(self) -> Dict[str, Any]:
        """读取 dataset_train 配置段。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config

            cfg = load_yaml_config("unified_training")
            if isinstance(cfg, dict):
                return cfg.get("dataset_train") or {}
            return {}
        except Exception:
            return {}

    def _dataset_enabled(self) -> bool:
        try:
            return bool(self._dataset_cfg().get("enabled", False))
        except Exception:
            return False

    def _dataset_vision_cfg(self) -> Dict[str, Any]:
        """读取 dataset_train.vision_images 配置段（L8 缺失返回空表）。"""
        try:
            return self._dataset_cfg().get("vision_images") or {}
        except Exception:
            return {}

    def _dataset_image_map(self) -> Dict[str, str]:
        """扫描配置的真实图片目录，返回 image_id(stem) -> 绝对路径（惰性缓存）。

        路径经 path_canon.canonicalize 规范化；目录缺失/开关关闭返回空表（L8 零回归）。
        """
        cached = getattr(self, "_ds_image_map", None)
        if cached is not None:
            return cached
        image_map: Dict[str, str] = {}
        cfg = self._dataset_vision_cfg()
        if cfg.get("enabled", False):
            try:
                import os
                from common.L5_0_core.path_canon import path_canon as _pc

                rel = str(cfg.get("dir", "") or "")
                if rel:
                    img_dir = _pc.canonicalize(rel)
                    if os.path.isdir(img_dir):
                        for fn in sorted(os.listdir(img_dir)):
                            ext = fn.lower().rsplit(".", 1)[-1]
                            if ext in ("png", "jpg", "jpeg"):
                                stem = fn.rsplit(".", 1)[0]
                                image_map[stem] = os.path.join(img_dir, fn)
            except Exception as e:
                _logger.warning("数据集图片目录扫描失败: %s", e)
                image_map = {}
        self._ds_image_map = image_map
        return image_map

    def _load_dataset_image(self, path: str, size: int) -> Optional[Any]:
        """加载真实图片 → (3,H,W) float32 [0,1]（CHW）；失败返回 None（禁假不补零）。"""
        try:
            import numpy as _np
            from PIL import Image

            im = Image.open(path).convert("RGB").resize((size, size))
            arr = _np.asarray(im, dtype=_np.float32) / 255.0
            return _np.transpose(arr, (2, 0, 1))
        except Exception as e:
            _logger.warning("数据集图片读取失败 %s: %s", path, e)
            return None

    # ── 数据集样本发现（多源，惰性缓存文件清单，稳定轮转）──────────────
    def _dataset_samples(self) -> List[Dict[str, Any]]:
        """多源真实样本发现（[P873-3] 扩展——apple/text/chinese_daily）。

        源列表由配置 dataset_train.sources 驱动（P363 配置化），禁假 L6：
        全部样本来自真实文件内容，无合成/占位/缓存回放冒充。
        - apple：文本+特征配对（P873 原逻辑，5 样本）
        - text：纯文本语料（corpus_*.txt——大文件按确定性偏移采样 64 字符窗口）
        - chinese_daily：train.txt 按行
        样本 schema：{"text": 路径或文本, "feature": 路径或 None, "kind": 源名,
        "offset"/"length": text 源的分段窗口}。
        [P873-2] 路径基于项目根绝对化（__file__ 推导，不依赖运行时 cwd）。
        """
        if getattr(self, "_ds_samples", None) is not None:
            return self._ds_samples
        samples: List[Dict[str, Any]] = []
        try:
            import os

            _root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            )
            _cfg = self._dataset_cfg()
            sources = _cfg.get("sources") or ["apple"]
            max_per = max(1, int(_cfg.get("max_samples_per_source", 40)))
            for src in sources:
                if src == "apple":
                    _cfg_base = _cfg.get("path", "data/datasets/apple/processed")
                    if not os.path.isabs(_cfg_base):
                        _cfg_base = os.path.join(_root, _cfg_base)
                    text_dir = os.path.join(_cfg_base, "text")
                    feat_dir = os.path.join(_cfg_base, "features")
                    if os.path.isdir(text_dir):
                        for fn in sorted(os.listdir(text_dir)):
                            if not fn.endswith(".txt"):
                                continue
                            fid = fn.replace("_processed.txt", "").replace(".txt", "")
                            feat_name = fid.replace("apple_text_", "apple_feature_")
                            samples.append(
                                {
                                    "text": os.path.join(text_dir, fn),
                                    "feature": os.path.join(feat_dir, feat_name + "_processed.json"),
                                    "kind": "apple",
                                }
                            )
                elif src == "text":
                    _text_dir = os.path.join(_root, "data", "datasets", "text")
                    if os.path.isdir(_text_dir):
                        for fn in sorted(os.listdir(_text_dir)):
                            if not fn.endswith(".txt"):
                                continue
                            fp = os.path.join(_text_dir, fn)
                            size = os.path.getsize(fp)
                            if size < 16:
                                continue
                            # 大文件确定性分段：固定间隔取 64 字符窗口（真实文本）
                            win = 64
                            n = min(max_per, max(1, size // win))
                            step = max(1, size // n)
                            for k in range(n):
                                off = (k * step) % max(1, size - win)
                                samples.append(
                                    {
                                        "text": fp,
                                        "feature": None,
                                        "kind": "text",
                                        "offset": off,
                                        "length": win,
                                    }
                                )
                elif src == "chinese_daily":
                    fp = os.path.join(_root, "data", "datasets", "chinese_daily", "train.txt")
                    if os.path.exists(fp):
                        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                            for line in f:
                                line = line.strip()
                                if len(line) >= 8:
                                    samples.append({"text": line, "feature": None, "kind": "chinese_daily"})
                                if len(samples) >= max_per * 2:
                                    break
            self._ds_samples = samples
        except Exception:
            self._ds_samples = []
        return self._ds_samples

    # ── 数据集批构造（轮转采样——加载即用即弃）────────────────────────
    def _build_dataset_batch(self) -> Optional[Dict[str, Any]]:
        """从数据集采样 B 个真实样本 → 标准训练 batch。

        文本 → char tokenizer token（语言区自监督：labels 右移预测下一 token）；
        特征（颜色/成熟度/形状纹理哈希）→ brain_state 语义向量；
        images：apple 源按 `dataset_train.vision_images` 配置目录装载真实像素帧；
        未配置/目录缺失/一张帧都未加载时 images 显式 None（无真实像素帧不硬凑——P0-2 降级）；
        mel 显式 None。样本不足/读取失败 → None（不产噪声，规则 R）。
        """
        if not self._dataset_enabled():
            return None
        try:
            import torch
            import numpy as np
            import os
            import json

            samples = self._dataset_samples()
            if not samples:
                return None
            cfg = self._dataset_cfg()
            batch_size = max(1, min(int(cfg.get("batch_size", 2)), len(samples)))
            cursor = getattr(self, "_ds_cursor", 0)
            picked = [samples[(cursor + i) % len(samples)] for i in range(batch_size)]
            self._ds_cursor = (cursor + batch_size) % len(samples)
            seq_len = 32
            ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
            states = torch.zeros(batch_size, 256, dtype=torch.float32)
            texts: List[str] = []  # [P893-9] 原始文本回传，供词表观察（此前被丢弃）
            image_ids: List[Optional[str]] = []  # [taskC] 特征 json 关联的真实图片 id
            for i, s in enumerate(picked):
                text = ""
                feat_vec = np.zeros(256, dtype=np.float32)
                image_id: Optional[str] = None
                try:
                    # 分源读取：text 源用确定性偏移窗口；apple/chinese_daily 读全文
                    if s.get("kind") == "text" and s.get("offset") is not None:
                        with open(s["text"], "r", encoding="utf-8", errors="ignore") as f:
                            f.seek(s["offset"])
                            text = f.read(s.get("length", 64)) or ""
                    elif s.get("text") and os.path.exists(str(s.get("text"))):
                        with open(s["text"], "r", encoding="utf-8", errors="ignore") as f:
                            text = f.read() or ""
                    else:
                        text = str(s.get("text") or "")
                    fp = s.get("feature")
                    if fp and os.path.exists(str(fp)):
                        with open(str(fp), "r", encoding="utf-8", errors="ignore") as f:
                            fj = json.load(f)
                        image_id = fj.get("image_id")
                        c = fj.get("color") or {}
                        feat_vec[0:3] = [
                            float(c.get("r", 0)),
                            float(c.get("g", 0)),
                            float(c.get("b", 0)),
                        ]
                        score = fj.get("ripeness_score")
                        if score is not None:
                            feat_vec[3] = float(score)
                        h = abs(hash((fj.get("shape", ""), fj.get("texture", "")))) % 240 + 8
                        feat_vec[h] = 1.0
                    elif text:
                        # 文本源派生确定性特征（真实内容哈希——禁假：非随机/非冒充感知）
                        h1 = abs(hash(text[:32])) % 220 + 8
                        feat_vec[h1] = 1.0
                        feat_vec[4:6] = [
                            float(len(text) % 50) / 50.0,
                            float(sum(ord(c) for c in text[:16]) % 100) / 100.0,
                        ]
                except Exception as e:
                    _logger.warning("_build_dataset_batch 操作失败: %s", e)
                ids[i] = torch.tensor(self._encode_text_ids(text, seq_len), dtype=torch.long)
                states[i] = torch.as_tensor(feat_vec)
                texts.append(text)
                image_ids.append(image_id)

            # [taskC] 真实像素帧装入 batch：按 image_id 配对配置目录中的真实图片，
            # 未配对时按序号在真实图片清单内轮转（同批均为真实文件，非 randn 占位）。
            # 一张真实帧都未加载 → images 显式 None（禁假，P0-2 降级语义不变）。
            images: Optional[Any] = None
            vision_cfg = self._dataset_vision_cfg()
            if vision_cfg.get("enabled", False):
                image_map = self._dataset_image_map()
                img_paths = sorted(image_map.values())
                img_size = int(vision_cfg.get("size", 64))
                chw_list: List[Optional[Any]] = []
                for i, iid in enumerate(image_ids):
                    ipath = None
                    if iid and iid in image_map:
                        ipath = image_map[iid]
                    elif img_paths:
                        ipath = img_paths[i % len(img_paths)]
                    chw_list.append(self._load_dataset_image(ipath, img_size) if ipath else None)
                real_frames = [a for a in chw_list if a is not None]
                if real_frames:
                    images = np.stack([a if a is not None else real_frames[0] for a in chw_list], axis=0)

            # [VISION-WIRE] 数据集帧归一为 float32 张量，对齐 _adapt_real_batch 产出口径；
            # 编排器视觉分支仅接受带 numel 的张量（ndarray 会被守卫判非张量跳过）。
            # 回退：删除本段，images 回到 np.ndarray 产出（视觉分支按非张量跳过）。
            if images is not None:
                images = torch.as_tensor(images, dtype=torch.float32)

            labels = ids.roll(-1, dims=1)
            return {
                "brain_state": states,
                "hidden_state": states.clone(),
                "latent_state": states.clone(),
                "images": images,
                "images_source": "dataset_real" if images is not None else None,
                "mel_spectrogram": None,
                "input_ids": ids,
                "labels": labels,
                "texts": texts,
                "_source": "dataset_real",
                "_simulated": False,
                "_has_physical": True,
            }
        except Exception:
            return None
