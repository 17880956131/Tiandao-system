# -*- coding: utf-8 -*-
"""
全模态实时训练数据源（训练侧统一入口）— Phase 10-补丁3 P0-1

审计实锤（2026-08-03）：后台 8ep×600 训练只用静态语料 data/text/corpus_zh.txt，
SensorDataBridge 感知批次 / ReflectionLoop 反思经验 / 决策日志均未流入训练权重——
"全模态实时训练认知意识学习推理服务机制"机制碎片存在但训练侧链路断开。

本模块：把系统侧积累的数据经统一清洗后实时并入训练批次——
  源1 静态语料（local）      data/text/corpus_zh.txt（本地，无网络 L12）
  源2 感知批次（physical/mock） 复用 SensorDataBridge.collect_batch()（全模态）
  源3 反思经验（reflection） 复用 ReflectionLoop.notes → 结构化规律文本
清洗：格式层（去控制字符/归一空白/限长），不伪造语义；感知帧原样透传（消费方编码）。
L10：每批次带 _source/_simulated/_kind 明确标注，真实优先，模拟不静默混合。
L8：任一源不可用 → 跳过该源；全不可用 → 空批次不 crash。
"""

from __future__ import annotations

import logging
import os
import random
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("RealtimeTrainingData")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "realtime_training_data.yaml",
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))


def _load_config() -> Dict[str, Any]:
    # [P489 修复] 配置路径走路由（P327）：routes.yaml 注册 realtime_training_data →
    # configs/services/training/unified/realtime_training_data.yaml。此前硬编码
    # _DEFAULT_CONFIG_PATH=configs/realtime_training_data.yaml（不存在）→ corpus_path=None
    # → 语料从不加载（训练只有合成/感知占位，无真实语料可学）。先走路由，失败回退旧路径。
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        data = load_yaml_config("realtime_training_data") or {}
        return (data.get("realtime_training_data", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("实时训练数据源配置路由失败（回退缺省）: %s", e)
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("realtime_training_data", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("实时训练数据源配置加载失败（用缺省）: %s", e)
    return {}


class _VideoBatchStream:
    """视频→多模态真实物理批次流（连续训练）

    扫描 path（单文件/目录 *.{mp4,avi,mov,mkv,webm,flv,wmv,m4v}），
    逐个打开 VideoMultimodalLoader 并按其时间窗迭代真实感知批次
    （vision/audio/touch/text 同步）。单视频耗尽 → 下一个；全部耗尽且 loop=true
    → 循环（训练不断流）。L8：无视频/打开失败 → next() 返回 None（调用方降级）。
    """

    _VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v")

    def __init__(self, config: Dict[str, Any], project_root: str) -> None:
        self._cfg = config or {}
        self._root = project_root
        self._videos = self._scan()
        self._idx = 0
        self._loader: Any = None
        self._iter: Any = None
        self._loop = bool(self._cfg.get("loop", True))

    def _resolve_path(self) -> str:
        path = str(self._cfg.get("path") or "").strip()
        if not path:
            return ""
        return path if os.path.isabs(path) else os.path.join(self._root, path)

    def _scan(self) -> List[str]:
        full = self._resolve_path()
        if not full:
            return []
        if os.path.isfile(full):
            return [full]
        if os.path.isdir(full):
            try:
                return sorted(
                    os.path.join(full, f) for f in os.listdir(full)
                    if f.lower().endswith(self._VIDEO_EXTS)
                    and os.path.isfile(os.path.join(full, f)))
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("视频目录扫描失败(降级): %s — %s",
                               type(e).__name__, str(e)[:80])
                return []
        return []

    def _open_next(self) -> Optional[Dict[str, Any]]:
        """打开下一个视频并打出首个批次；全部耗尽按 loop 决定是否循环"""
        while True:
            if self._idx < len(self._videos):
                vp = self._videos[self._idx]
                self._idx += 1
                try:
                    from common.L4_0_engines.cognitive.\
                        video_multimodal_loader import VideoMultimodalLoader
                    loader = VideoMultimodalLoader(
                        vp,
                        window_sec=float(self._cfg.get("window_sec", 1.0)),
                        sample_rate=int(self._cfg.get("sample_rate", 16000)),
                        use_audio=bool(self._cfg.get("use_audio", True)),
                        use_asr=bool(self._cfg.get("use_asr", True)),
                        asr_mode=str(self._cfg.get("asr_mode", "window")),
                    )
                    it = loader.iter_batches()
                    first = next(it, None)
                    if first is not None:
                        self._loader = loader
                        self._iter = it
                        logger.info("视频源打开: %s → %d 窗口 @%ss",
                                    os.path.basename(vp),
                                    loader.summary().get("n_frames", 0),
                                    self._cfg.get("window_sec", 1.0))
                        return first
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("视频源打开失败(跳过): %s — %s",
                                   type(e).__name__, str(e)[:80])
                continue
            if self._loop and self._videos:
                self._idx = 0
                continue
            return None

    def next(self) -> Optional[Dict[str, Any]]:
        """取下一个视频多模态批次（无视频/全部失败 → None）"""
        if not self._videos:
            return None
        if self._iter is not None:
            b = next(self._iter, None)
            if b is not None:
                return b
        return self._open_next()


from common.L4_0_engines.cognitive.realtime_data_batch_mixin import RealtimeDataBatchMixin

class RealtimeTrainingData(RealtimeDataBatchMixin, BaseSingleton):
    """全模态实时训练数据源（单例，训练侧统一入口）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.max_text_len = int(cfg.get("max_text_len", 200))
        # [P48-R6] glyph 源数据质量护栏阈值（见 glyph_batch）
        self.glyph_min_pairs = int(cfg.get("glyph_min_pairs", 5))
        self.prefer = str(cfg.get("prefer", "auto"))
        # [P48-R10] 感知帧附加：语料批次同时携带感知帧（文本+感知双输入）
        self.attach_perception = bool(cfg.get("attach_perception", True))  # [P140] 默认True：全脑训练感知帧附加语料
        # [P84] 反思经验附加：语料批次同时携带失败教训文本（辅助监督）。
        # 修复反思源架空——auto 恒走语料后 reflection 分支被跳过，改为附加进批次。
        self.attach_reflection = bool(cfg.get("attach_reflection", True))
        # [P85] 自生成语料混入比例（默认 0.05 低比例；主任务恒走真实语料，
        # 自生成样本仅按比例替换语料行并 L10 标注 _source="self_generated"）
        self.self_generated_ratio = float(cfg.get("self_generated_ratio", 0.05))
        # [TFT-01] 感知条件化配对：纯语料样本在开启时携带感知摘要文本作 context
        # （P87 感知条件化方向——感知摘要作条件、语料文本作目标；P80-R3 纪律保持：
        # 只附加条件不替代主任务）。HUD 无缓存/不可用 → None（L8 零回归）。
        self.attach_percept_ctx = bool(cfg.get("attach_percept_ctx", False))
        # [P48-R15] 多语句批次训练：语料每次取 batch_size 条并行训练（1=原单条行为）
        self.batch_size = int(cfg.get("batch_size", 1))
        # [视频源 2026-08-25 全模态信息还原] 视频→真实物理感知批次
        # （vision/audio/touch/text 同步），流入感知消费链修复"只训了语言模型"。
        self._video_cfg = cfg.get("video", {}) or {}
        self._video_stream: Any = None  # _VideoBatchStream 懒加载
        # [视频源] use_as_main=true：感知源优先返回视频真实批作主批（主文本=ASR 转写）；
        # false：视频仅作感知帧附加进语料批（主文本恒走语料）。
        self._use_video_as_main = bool(self._video_cfg.get("use_as_main", True))
        self._last_pb: Optional[Dict[str, Any]] = None  # 单 next_batch 周期感知批缓存
        # [B1 闭环] 外部注入感官向量（unified_train_step 传入的真实感知；L8：None 不影响既有路径）
        self._external_sensory: Optional[np.ndarray] = None
        self._external_sensory_modal = "vision"  # 外部感官注入的模态键（vision/audio/touch）
        # [B2 闭环] 输出反馈回流：系统自身动作产生的反馈（自听/触觉/运动结果）入队，
        # perception_batch 作为真实反馈帧消费，打通"输出→反馈→学习"闭环（修复只有推理侧
        # 纠错、训练侧无反馈的断点）。按模态分桶、FIFO 消费；空队列零回归。
        self._feedback_buffer: Dict[str, List[Dict[str, Any]]] = {
            "vision": [], "audio": [], "touch": [],
        }
        self._max_feedback = int(cfg.get("max_feedback", 8))  # 单模态最大缓存数（防膨胀）
        # [B4 闭环] 事件驱动唤醒：每次输出反馈入队/外部感官注入，wake_version 自增，
        # 供 ClosedLoopOrchestrator 在等待阶段检测新事件立即触发学习（而非纯 5s 定时轮询）。
        self._wake_version = 0
        self._wake_event = threading.Event()
        self._sink_enabled = bool((cfg.get("buffer_sink", {}) or {}).get("enabled", False))  # [§48] 可选镜像共享缓冲，默认关闭
        sources = cfg.get("sources", {}) or {}
        self._sources = {
            "corpus": bool(sources.get("corpus", True)),
            "perception": bool(sources.get("perception", True)),
            "reflection": bool(sources.get("reflection", True)),
            # [Phase 10-自主数据 P0-2] 字形-词表配对源（自主学习沉淀的真实转译文本）
            "glyph": bool(sources.get("glyph", True)),
            # [桌宠隔线蒸馏 2026-08-25] 外部 teacher→桌宠采集→本地 student 回流源
            "pet": bool(sources.get("pet", True)),
            # 视频多模态源（真实物理感知；路径无效/无视频 → 自动降级，零回归）
            "video": bool(self._video_cfg.get("enabled",
                                              sources.get("video", False))),
        }
        if not self.enabled:
            self.failed_reason = "realtime_training_data.enabled=false（L8 降级）"
            logger.warning("实时训练数据源未启用（配置关闭）")
            return
        self._corpus_lines: List[str] = []
        self._corpus_ok = False
        self._corpus_reason: Optional[str] = None
        # [数据预处理接线] 外部语料注入（联网/感知清洗后实时入训）：
        # max_corpus_lines 上限（FIFO 淘汰最旧），_corpus_lock 防多线程并发写。
        # _loaded_lines=静态语料基线：注入修剪只作用于增量，绝不动已加载真实语料（防误删）。
        self.max_corpus_lines = int(cfg.get("max_corpus_lines", 200000))
        self._loaded_lines = 0
        self._corpus_lock = threading.Lock()
        self._bridge: Any = None    # SensorDataBridge 懒加载
        self._reflection: Any = None  # ReflectionLoop 懒加载
        self._glyph: Any = None    # GlyphTokenPairCollector 懒加载（P0-2）
        self._sg: Any = None       # SelfGeneratedCorpus 懒加载（P85 自生成语料）
        self._pet: Any = None      # PetDistiller 懒加载（桌宠隔线蒸馏源）
        self._call_stats: Dict[str, int] = {
            "batch": 0, "corpus": 0, "perception": 0,
            "reflection": 0, "glyph": 0, "video": 0, "pet": 0, "mock": 0, "empty": 0,
        }
        if self._sources["corpus"]:
            # [P573续 2026-10-13 本能闭环] corpus_globs 目录扫描优先（落盘即入训，
            # 模型自产语料零配置生效）；未配置回退 corpus_path 逗号串（向后兼容）。
            paths = self._expand_corpus_globs(cfg)
            self._load_corpus(paths or cfg.get(
                "corpus_path", "data/text/corpus_zh.txt"))
        # [数据预处理接线] 记录静态语料基线：注入修剪只作用于后续增量（防误删真实语料）
        self._loaded_lines = len(self._corpus_lines)
        # [内存瘦身] 静态语料截断：736MB 语料全量入 list ≈1.6GB，超 max_corpus_lines
        # 时 random.sample 截断（随机子集防偏置），基线同步更新。
        if self._corpus_lines and len(self._corpus_lines) > self.max_corpus_lines:
            import random as _rnd
            self._corpus_lines = _rnd.sample(self._corpus_lines, self.max_corpus_lines)
            self._loaded_lines = len(self._corpus_lines)
            logger.info("实时训练数据源: 静态语料截断→%d（max=%d）", self._loaded_lines, self.max_corpus_lines)
        # enabled 即 ok（各源可 L8 降级，不因单源失败停用整体）
        self.ok = True
        logger.info("实时训练数据源激活: prefer=%s 源=%s 语料=%d 条",
                    self.prefer, self._sources, len(self._corpus_lines))

    # ── 源1 静态语料（本地） ──

    def _load_corpus(self, rel_paths) -> None:
        """加载静态语料（支持逗号分隔多文件；[补丁33] 语料多源：原语料+firefly 等）
        """
        if isinstance(rel_paths, str):
            rel_paths = [p.strip() for p in rel_paths.split(",") if p.strip()]
        if not rel_paths:
            return
        for rel_path in rel_paths:
            path = rel_path if os.path.isabs(rel_path) \
                else os.path.join(_PROJECT_ROOT, rel_path)
            try:
                if not os.path.exists(path):
                    logger.warning("实时训练数据源: 语料缺失 %s", path)
                    continue
                with open(path, "r", encoding="utf-8") as f:
                    for ln in f:
                        t = self._clean_text(ln)
                        if t:
                            self._corpus_lines.append(t)
                logger.info("实时训练数据源: 语料 %s → %d 条(累计)",
                            rel_path, len(self._corpus_lines))
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("实时训练数据源: 语料加载失败 %s: %s", rel_path, e)
        self._corpus_ok = bool(self._corpus_lines)
        self._corpus_reason = None if self._corpus_ok else "语料清洗后为空"

    # ── 外部语料注入（联网/感知清洗后实时入训，接通"数据预处理→训练语料"链路） ──

    def add_corpus_lines(self, lines: Any, source: str = "network") -> int:
        """注入清洗后的外部语料（联网/网页/接口等来源）。

        与 _load_corpus 静态加载互补：训练运行期可实时追加，无需重启 / 重读文件。
        每条过 _clean_text 格式层清洗（去控制字符/归一空白/限长），并受 max_corpus_lines
        上限约束（超限 FIFO 淘汰最旧样本，防内存无限膨胀）。
        L10：来源经 source 标注（默认 network），_source 由批次组装时透传带出。
        L8：单条失败静默跳过；全部为空/未启用 → 返回 0，不 crash。
        返回实际注入条数。
        """
        if not self.enabled:
            return 0
        if isinstance(lines, str):
            lines = [lines]
        if isinstance(lines, (list, tuple)):
            items = list(lines)
        else:
            return 0
        if not items:
            return 0
        added = 0
        with self._corpus_lock:
            for ln in items:
                try:
                    t = self._clean_text(ln)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("add_corpus_lines 执行失败: %s", e)
                    continue
                if not t:
                    continue
                self._corpus_lines.append(t)
                # [P573续 2026-10-13 本能闭环] 持久化镜像：清洗后缓冲落盘（按日
                # 分卷），推理积攒数据重启不丢；缓冲由 _flush_persist_buffer 节流。
                self._persist_corpus_line(t, source)
                added += 1
            # [内存瘦身] 注入段 FIFO 修剪（基线截断后≤上限，门控永远生效）
            evicted = 0
            if len(self._corpus_lines) > self.max_corpus_lines:
                over = len(self._corpus_lines) - self.max_corpus_lines
                del self._corpus_lines[self._loaded_lines:self._loaded_lines + over]
                evicted = over
            if added:
                self._corpus_ok = True
                self._call_stats["network"] = self._call_stats.get("network", 0) + added
        logger.info("实时训练数据源: 注入 %s=%d 条(累计 %d, evicted=%d)",
                    source, added, len(self._corpus_lines), evicted)
        # [P573续 2026-10-13 本能闭环] 锁外节流落盘（缓冲满才写盘，防高频 IO）
        if added:
            self._flush_persist_buffer()
        return added

    # ── 源2 感知批次（复用 SensorDataBridge） ──

    def _get_bridge(self) -> Any:
        if self._bridge is None:
            try:
                from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
                    SensorDataBridge,
                )
                self._bridge = SensorDataBridge()
            except Exception as e:
                logger.warning("实时训练数据源: 感知桥不可用(降级): %s", e)
                self._bridge = False
        return self._bridge if self._bridge is not False else None

    # ── 外部感官注入（UnifiedTrainingSystem.unified_train_step 传入的真实感知，B1 闭环） ──

    def set_external_sensory(self, sensory: Optional[np.ndarray],
                             modal: str = "vision") -> None:
        """[B1 闭环] 注入外部感官向量（unified_train_step 传入），下一个批次周期作为真实帧消费。

        L8：None 直接清除；modal 限定 vision/audio/touch（缺省 vision），
        供 _perception_to_semantic 按对应感知键消费。只作附加帧，绝不替代语料主任务。
        """
        if sensory is None:
            self._external_sensory = None
            return
        self._external_sensory = sensory
        if modal in ("vision", "audio", "touch"):
            self._external_sensory_modal = modal
        self._notify_wake()  # [B4 闭环] 外部感官注入 → 立即唤醒闭环学习
        logger.info("实时训练数据源: 外部感官注入 modal=%s shape=%s",
                    self._external_sensory_modal, getattr(sensory, "shape", None))

    def clear_external_sensory(self) -> None:
        """[B1 闭环] 清除外部感官向量（训练完成后调用，防跨周期残留重复携带同一帧）。"""
        self._external_sensory = None

    # ── B2 闭环：输出反馈回流（自听/触觉/运动结果→学习侧感官） ──

    def feed_output_feedback(self, modal: str, vector: Optional[np.ndarray],
                             meta: Optional[Dict[str, Any]] = None) -> None:
        """[B2 闭环] 输出反馈回流：把系统自身动作产生的反馈（自听失配、触觉-运动结果
        等）作为真实感知帧入队，供 perception_batch 消费，打通"输出→反馈→学习"闭环。

        参数:
          modal - 反馈模态键（vision/audio/touch，非法键回落 vision）
          vector - 反馈向量（自动 pad/截断到 256 维）
          meta - 附加元数据（来源、误差、一致性等，供审计/训练侧区分反馈类型）
        L8：None/异常 → 零回归。
        """
        if vector is None:
            return
        if modal not in self._feedback_buffer:
            modal = "vision"
        try:
            arr = np.asarray(vector, dtype=np.float32).reshape(-1)
            if arr.shape[0] < 256:
                arr = np.pad(arr, (0, 256 - arr.shape[0]), mode="constant")
            arr = arr[:256]
            entry: Dict[str, Any] = {
                "vision": arr if modal == "vision" else None,
                "audio": arr if modal == "audio" else None,
                "touch": arr if modal == "touch" else None,
                "text": (meta or {}).get("text", "输出反馈样本"),
                "_source": "physical", "_simulated": False,
                "_has_physical": True, "_kind": "feedback",
                "_meta": meta or {},
            }
            self._feedback_buffer[modal].append(entry)
            # 防队列无限膨胀：单模态超上限丢最旧（FIFO 保最新反馈优先）
            if len(self._feedback_buffer[modal]) > self._max_feedback:
                self._feedback_buffer[modal] = \
                    self._feedback_buffer[modal][-self._max_feedback:]
            self._notify_wake()  # [B4 闭环] 输出反馈入队 → 立即唤醒闭环学习
            logger.info("实时训练数据源: 输出反馈回流 modal=%s shape=%s 反馈数=%s",
                        modal, arr.shape,
                        {k: len(v) for k, v in self._feedback_buffer.items()})
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("实时训练数据源: 输出反馈注入失败(降级): %s", e)

    def _pop_feedback(self) -> Optional[Dict[str, Any]]:
        """[B2 闭环] 取最早一条待消费输出反馈（FIFO，按模态优先序）。空队列 → None。"""
        for modal in ("vision", "audio", "touch"):
            q = self._feedback_buffer.get(modal) or []
            if q:
                return q.pop(0)
        return None

    # ── [B4 闭环] 事件驱动唤醒信号 ──

    def _notify_wake(self) -> None:
        """[B4 闭环] 记录一次"新事件"（反馈入队/外部感官注入），通知闭环编排器立即学习。"""
        self._wake_version += 1
        self._wake_event.set()

    def wake_version(self) -> int:
        """[B4 闭环] 当前事件版本号。编排器据此检测是否有新事件（版本号变化→立即唤醒）。"""
        return self._wake_version

    def has_wake_event(self) -> bool:
        """[B4 闭环] 是否有未消费的唤醒事件（供编排器判断是否需要立即响应）。"""
        return self._wake_event.is_set()

    def clear_wake_event(self) -> None:
        """[B4 闭环] 清除唤醒事件标志（编排器响应后调用，防止同事件反复唤醒）。"""
        self._wake_event.clear()

    # ── [B3 闭环] 真实感知语义快照（只读，不消耗批次/反馈状态，供闭环推理嵌入） ──

    @staticmethod
    def _is_real_frame(frame: Optional[Dict[str, Any]]) -> bool:
        """判断感知帧是否源自真实/物理（而非纯模拟）。

        _simulated=True 且 _has_physical=False → 纯模拟，不算真实感知语义。
        外部注入(external)/输出反馈(feedback)/视频(video)/物理(physical) → 真实。
        """
        if not frame:
            return False
        if frame.get("_simulated") and not frame.get("_has_physical"):
            if frame.get("_source") not in ("physical", "mixed"):
                return False
        if frame.get("_kind") in ("external", "feedback", "video"):
            return True
        if frame.get("_has_physical") or frame.get("_source") == "physical":
            return True
        return False

    @staticmethod
    def _semantic_from_modal(data: Any, dim: int) -> Optional[np.ndarray]:
        """单模态帧 → dim 维语义向量：flatten → pad/均值池化 → L2 归一化。"""
        try:
            arr = np.asarray(data, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                return None
            if arr.size >= dim:
                seg = arr.size // dim
                if seg > 0:
                    arr = arr[:seg * dim].reshape(dim, seg).mean(axis=1)
                else:
                    idx = np.linspace(0, arr.size - 1, dim).astype(np.int64)
                    arr = arr[idx]
            else:
                arr = np.pad(arr, (0, dim - arr.size), mode="constant")
            arr = arr.astype(np.float32)
            n = np.linalg.norm(arr) + 1e-8
            return (arr / n).astype(np.float32)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_semantic_from_modal 执行失败: %s", e)
            return None

    def perception_semantic(self, dim: int = 128) -> Optional[np.ndarray]:
        """[B3 闭环] 当前真实感知语义向量（非随机）。

        与 perception_batch 不同：本方法只读 peek——不消费反馈、不注入 mock、
        不改 _last_pb，把 vision/audio/touch 各投影到 dim 维后按可用模态融合（均值），
        作为闭环推理的嵌入，修复"推理用 np.random.randn 纯随机污染训练样本"。

        L8：无真实帧/异常 → 返回 None（调用方做确定性语义回退）。
        """
        try:
            frames: List[Dict[str, Any]] = []
            # 1) 最近一次真实感知批（若缓存且含真实帧）
            if self._last_pb is not None and self._is_real_frame(self._last_pb) \
                    and any(self._last_pb.get(k) is not None
                            for k in ("vision", "audio", "touch")):
                frames.append(self._last_pb)
            # 2) 桥只读快照（不注入/不消耗）
            bridge = self._get_bridge()
            if bridge is not None:
                try:
                    snap = bridge.collect_batch() or {}
                    if self._is_real_frame(snap) and any(
                            snap.get(k) is not None
                            for k in ("vision", "audio", "touch")):
                        frames.append(snap)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("perception_semantic 执行失败: %s", e)
            if not frames:
                return None
            parts: List[np.ndarray] = []
            for frame in frames:
                for k in ("vision", "audio", "touch"):
                    if frame.get(k) is not None:
                        v = self._semantic_from_modal(frame[k], dim)
                        if v is not None:
                            parts.append(v)
            if not parts:
                return None
            fused = np.mean(np.stack(parts, axis=0), axis=0)
            n = np.linalg.norm(fused) + 1e-8
            return (fused / n).astype(np.float32)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("perception_semantic 执行失败: %s", e)
            return None

    # ── 源3 反思经验（复用 ReflectionLoop） ──

    def _get_reflection(self) -> Any:
        if self._reflection is None:
            try:
                from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
                self._reflection = ReflectionLoop.get_instance()
            except Exception as e:
                logger.warning("实时训练数据源: 反思经验源不可用(降级): %s", e)
                self._reflection = False
        return self._reflection if self._reflection is not False else None

    # ── 清洗（格式层，不伪造语义） ──

    def _clean_text(self, text: Any) -> str:
        if text is None:
            return ""
        t = str(text).strip()
        t = "".join(ch for ch in t if ch >= " " or ch in "\n\t")
        t = " ".join(t.split())
        if len(t) > self.max_text_len:
            t = t[:self.max_text_len]
        return t

    # ── 批次组装 ──

    def corpus_batch(self) -> Optional[Dict[str, Any]]:
        if not self._corpus_ok or not self._corpus_lines:
            return None
        self._call_stats["corpus"] += 1
        # [P85] 低比例混入自生成语料（门控沉淀池随机取；L8 池不可用 → 走原语料）
        # [P87] 混入改为配对采样：返回 (context, text)——context 作条件化训练头条件
        text = random.choice(self._corpus_lines)
        src = "local"
        ctx: Optional[str] = None
        pair = self._maybe_self_generated_pair()
        if pair:
            ctx, text = pair
            src = "self_generated"
        # [TFT-01] 感知条件化配对：纯语料样本携带感知摘要作 context（附加条件不替代主任务）
        if ctx is None:
            ctx = self._get_percept_ctx_text()
        return self._stamp_provenance({
            "text": text,
            "context": ctx,  # [P87] 配对样本条件上下文（None=纯语料）
            "vision": None, "audio": None, "touch": None,
            "_source": src, "_simulated": False, "_kind": "corpus",
            # [P84] 反思经验附加（失败教训辅助监督；无反思 → None）
            "reflection": self._get_reflection_text() if self.attach_reflection else None,
        })

    def corpus_batch_multi(self, n: int = 1, min_len: int = 0) -> Optional[Dict[str, Any]]:
        """[P48-R15] 多语句批次：一次取 n 条语料 + 单帧感知附加（标准 LM 批处理）
        - 多条文本打包（BPE tokenize 固定 pad 到 seq_len，CE ignore_index=0 忽略 pad）
        - 感知帧全局单帧广播到整批（L10 标注 _percept_source）；L8：感知失败不 crash
        - [P48-R17] min_len>0：batch 内只取长度≥min_len 的长句（对齐标准 LM 长样本
          信息密度，降低平均梯度抬高 EOS 的坍缩风险；pool 按 min_len 懒缓存）
        """
        if not self._corpus_ok or not self._corpus_lines:
            return None
        self._call_stats["corpus"] += 1
        if min_len > 0:
            pool_cache = getattr(self, "_long_lines_pool", None)
            if pool_cache is None or pool_cache[0] != min_len:
                pool_cache = self._long_lines_pool = (
                    min_len, [ln for ln in self._corpus_lines if len(ln) >= min_len])
            pool = pool_cache[1]
            if not pool:
                return None
        else:
            pool = self._corpus_lines
        # [P85] 按条低比例混入自生成语料（门控沉淀池；L8 池不可用 → 纯语料）
        # [P87] 混入改为配对采样：contexts[i] 为 texts[i] 的条件上下文（None=纯文本）
        texts = []
        ctxs: List[Optional[str]] = []
        mixed = False
        for _ in range(max(1, int(n))):
            t = random.choice(pool)
            c: Optional[str] = None
            pair = self._maybe_self_generated_pair()
            if pair:
                c, t = pair
                mixed = True
            # [TFT-01] 感知条件化配对：纯语料样本携带感知摘要作 context（附加条件不替代主任务）
            if c is None:
                c = self._get_percept_ctx_text()
            texts.append(t)
            ctxs.append(c)
        cb: Dict[str, Any] = {
            "texts": texts,
            "contexts": ctxs,  # [P87] 与 texts 逐条对齐的条件上下文
            "vision": None, "audio": None, "touch": None,
            "_source": "mixed" if mixed else "local",
            "_simulated": False, "_kind": "corpus_multi",
            # [P84] 反思经验附加（失败教训辅助监督；无反思 → None）
            "reflection": self._get_reflection_text() if self.attach_reflection else None,
        }
        if self.attach_perception:
            try:
                pb = self.perception_batch()
                if pb:
                    for k in ("vision", "audio", "touch"):
                        if pb.get(k) is not None:
                            cb[k] = pb[k]
                    if pb.get("_simulated"):
                        cb["_simulated"] = True
                        # 混合批含真实帧 → 保留真实来源标注（不掩盖真实帧）
                        cb["_percept_source"] = (
                            "mixed" if pb.get("_has_physical") else "mock")
                    else:
                        cb["_percept_source"] = "physical"
            except Exception as e:  # noqa: BLE001 — L8 感知附加失败不阻塞文本批次
                logger.warning("实时训练数据源: 多批感知附加失败(降级纯文本): %s", e)
        return self._stamp_provenance(cb)

    def perception_batch(self) -> Optional[Dict[str, Any]]:
        # [视频源 2026-08-25 全模态信息还原] 感知批次优先级：
        #   硬件桥真实帧 > 视频真实帧 > 硬件桥 mock 兜底。
        # 视频解复用出同步 vision/audio/text 真实帧（_source=physical，_kind=video），
        # 在硬件桥无真实帧（或桥不可用）时优先注入视频真实帧替换 mock 兜底，使视觉/
        # 听觉/对齐感知通路真实收到梯度（修复"只训了语言模型"。桥不可用不再提前返回
        # None——视频源仍可独立提供真实感知批。L8：无视频/全失败 → 降级 mock/空批。
        bridge = self._get_bridge()
        batch: Dict[str, Any] = {}
        if bridge is not None:
            try:
                batch = bridge.collect_batch() or {}
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("实时训练数据源: 感知采集失败(降级): %s", e)
                batch = {}
            # [补丁39 P0-1] 帧供给保障：无帧（真实硬件未激活/池子空）→ 自动注入真实帧。
            # 感知通路训练前置：保证感知编码器有输入、感知投影收梯度，避免"感知训练空转"。
            # 真实优先不变（有真实帧时 mock 不注入）；mock 帧带 _simulated 标注（L10 纪律）。
            # [P80 真实优先] 池子无帧且真实硬件可采集时，先注入真实帧（麦克风/摄像头
            # 真实波形，source=physical）再取——修复"麦克风在采集但训练批次永远拿 mock"
            # 的断点（push_real_physical 原零调用点）。真实不可用才 mock 兜底（L10）。
            if not any(batch.get(k) is not None for k in ("vision", "audio", "touch")):
                try:
                    if hasattr(bridge, "push_real_physical"):
                        injected = bridge.push_real_physical()
                        if injected.get("audio") or injected.get("vision"):
                            batch = bridge.collect_batch() or {}
                            logger.info(
                                "实时训练数据源: 真实感知帧注入: audio=%s vision=%s",
                                injected.get("audio"), injected.get("vision"))
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("实时训练数据源: 真实帧注入失败: %s", e)
        # [视频源] 硬件桥无真实帧（空批/mock 兜底）→ 注入视频真实帧替换 mock。
        # 真实优先：批内含真实物理帧时视频不注入；mock 帧仅是兜底，应被视频真实帧替换。
        # 原按"无任何帧"判断（not any(is not None)）在桥返回 mock 帧时恒为 False，
        # 导致真实视频帧永远挤不掉 mock——视频模态训练空转。改为按"无真实物理帧"判断。
        if not batch.get("_has_physical") and self._sources.get("video"):
            try:
                if self._video_stream is None:
                    self._video_stream = _VideoBatchStream(self._video_cfg, _PROJECT_ROOT)
                vb = self._video_stream.next()
                if vb is not None and any(
                        vb.get(k) is not None for k in ("vision", "audio", "touch")):
                    self._call_stats["video"] += 1
                    text = self._clean_text(vb.get("text") or "")
                    logger.info(
                        "实时训练数据源: 视频真实帧注入: vision=%s audio=%s text_len=%s",
                        vb.get("vision") is not None,
                        vb.get("audio") is not None, len(text))
                    self._last_pb = {
                        "vision": vb.get("vision"), "audio": vb.get("audio"),
                        "touch": vb.get("touch"),
                        "text": text or "视频样本",
                        "_source": "physical", "_simulated": False,
                        "_has_physical": True, "_kind": "video",
                    }
                    return self._stamp_provenance(self._last_pb)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("实时训练数据源: 视频源取批失败(降级): %s", e)
        # [B1 闭环] 外部注入感官帧（unified_train_step 传入的真实感知向量在桥/视频均无
        # 真实帧时作为附加真实帧消费）。_kind="external" 使 next_batch 放行逻辑认识到是
        # 真实帧而附加进语料批、但绝不提升为主批（防假收敛）。L8：为空 → 跳过走 mock 兜底。
        if not any(batch.get(k) is not None for k in ("vision", "audio", "touch")) \
                and self._external_sensory is not None:
            try:
                modal = self._external_sensory_modal or "vision"
                arr = np.asarray(self._external_sensory, dtype=np.float32).reshape(-1)
                if arr.shape[0] < 256:
                    arr = np.pad(arr, (0, 256 - arr.shape[0]), mode="constant")
                arr = arr[:256]
                self._call_stats["perception"] += 1
                self._last_pb = {
                    "vision": arr if modal == "vision" else None,
                    "audio": arr if modal == "audio" else None,
                    "touch": arr if modal == "touch" else None,
                    "text": "外部感知样本",
                    "_source": "physical", "_simulated": False,
                    "_has_physical": True, "_kind": "external",
                }
                logger.info("实时训练数据源: 外部感官帧注入 modal=%s shape=%s",
                            modal, arr.shape)
                return self._stamp_provenance(self._last_pb)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("实时训练数据源: 外部感官帧注入失败(降级): %s", e)
        # [B2 闭环] 输出反馈回流帧（自听/触觉/运动结果等系统自身动作产生的反馈，真实帧）。
        # 在桥/视频/外部注入均无真实帧时消费；_kind="feedback" 标记真实反馈，
        # next_batch 放行逻辑据此附加进语料批、绝不提升为主批（防假收敛）。L8：空队列 → 跳过。
        if not any(batch.get(k) is not None for k in ("vision", "audio", "touch")):
            fb = self._pop_feedback()
            if fb is not None:
                try:
                    self._call_stats["perception"] += 1
                    self._last_pb = fb
                    logger.info("实时训练数据源: 输出反馈帧消费 来源=%s modal=%s",
                                (fb.get("_meta") or {}).get("source", "feedback"),
                                next((m for m in ("vision", "audio", "touch")
                                      if fb.get(m) is not None), "?"))
                    return self._stamp_provenance(self._last_pb)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("实时训练数据源: 输出反馈帧消费失败(降级): %s", e)
        # mock 兜底（仅桥存在且仍无帧；视频禁用/失败时）
        if bridge is not None:
            if not any(batch.get(k) is not None for k in ("vision", "audio", "touch")):
                try:
                    if hasattr(bridge, "push_mock_data"):
                        injected = bridge.push_mock_data(n_frames=1)
                        if injected:
                            batch = bridge.collect_batch() or {}
                            logger.info("实时训练数据源: 感知无帧，注入模拟帧兜底: %s", injected)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("实时训练数据源: mock 帧注入失败: %s", e)
        if not batch:
            return None
        is_mock = bool(batch.get("_simulated", False))
        has_physical = bool(batch.get("_has_physical", False))
        if not is_mock and not has_physical and not any(batch.get(k) is not None
                                                        for k in ("vision", "audio", "touch")):
            is_mock = True  # 无真实帧 → 视为 mock（标注纪律 L10）
        # 混合批含真实帧 → 记 perception（真实优先统计）；纯模拟才记 mock
        self._call_stats["mock" if (is_mock and not has_physical) else "perception"] += 1
        text = self._clean_text(batch.get("text") or "")
        # 源标注透传三态（physical/mock/mixed——真实帧不被模拟掩盖，用户硬约束）
        src = str(batch.get("_source") or "")
        if src not in ("physical", "mock", "mixed"):
            src = "mock" if is_mock else "physical"
        self._last_pb = {
            "vision": batch.get("vision"), "audio": batch.get("audio"),
            "touch": batch.get("touch"),
            "text": text or ("感知样本（simulated）" if is_mock else "感知样本"),
            "_source": src, "_simulated": is_mock,
            "_has_physical": has_physical, "_kind": "perception",
        }
        return self._stamp_provenance(self._last_pb)

    # ── 源4 字形-词表配对（复用 GlyphTokenPairCollector，Phase 10-自主数据 P0-2） ──

    # [P168] glyph/pet/reflection 批次组已提取到 realtime_data_batch_mixin.py

    def next_batch(self, prefer: Optional[str] = None) -> Dict[str, Any]:
        """混合批次：真实优先（感知真实帧 > 字形配对 > 本地语料 > 反思 > mock 标注）"""
        self._call_stats["batch"] += 1
        self._last_pb = None  # [视频源] 重置单周期感知批缓存（防 use_as_main=false 双推进）
        mode = prefer or self.prefer
        if mode == "corpus":
            return self.corpus_batch() or self._empty()
        if mode == "perception":
            return self.perception_batch() or self._empty()
        if mode == "reflection":
            return self.reflection_batch() or self._empty()
        if mode == "glyph":
            return self.glyph_batch() or self._empty()
        if mode == "pet":
            return self.pet_batch() or self._empty()
        # auto：语料为主 + 感知附加（[P80-R3 根因修复] 原"感知真实优先"会把
        # perception_batch 直接作为主批次——其文本为"感知样本"占位符（非真实语料），
        # 真实感知帧就位后（P80-R2 修复）导致主任务无语料可学 → loss 假收敛负值 + 生成坍缩。
        # R26/R31 正常期池子空→感知 mock(_simulated)→auto 跳过感知走语料，掩盖此缺陷。
        # 修正：auto 恒走语料批次（attach_perception 已把真实感知帧附加进批次，
        # 感知真实数据仍进训练但作为附加模态，不替代语料文本）。
        # [2026-08-23 端到端图对齐修复] 删除语料提前 return 的冗余分支——原分支在
        # corpus 有数据时直接返回 cb，使下方 [P48-R10] 感知帧附加逻辑（line ~515-537）
        # 永远不执行，导致 attach_perception=true 配置下线，语料批次不带感知帧 →
        # perception_projection 阶段 perception=None → audio/touch 编码器与 dual_vision
        # 永远收不到梯度。删除后统一走下方 corpus+attach_perception 分支，感知帧真实入训。
        if self._sources["perception"]:
            pb = self.perception_batch()
            # 真实帧放行: 纯 physical 或 含真实帧的 mixed 批（真实优先，模拟不掩盖真实）
            if pb and (not pb["_simulated"] or pb.get("_has_physical")):
                # [视频源 use_as_main] use_as_main=false 时视频批不提升为主批
                # （主文本恒走语料，帧交给下方 corpus 附加）；其余真实批照常返回。
                # [B1 闭环] _kind="external"（unified_train_step 注入的外部感官）恒不提升为
                # 主批——仅作感知附加，避免外部帧文本占位符替代语料主任务（防假收敛）。
                # [B2 闭环] _kind="feedback"（输出反馈回流帧）同样不提升为主批——反馈是
                # 单帧真实信号，附加进语料批供感知通路收梯度，绝不替代语料主任务。
                # [P140-根因修复] perception 类型批次文本为"感知样本"占位符，
                # 直接返回会替代真实语料 → 模型只学4个字占位符 → 训练假收敛/坍缩。
                # 改为不返回，pb 留在自缓存供下方语料批次附加复用（感知帧作附加模态，不替代语料）。
                if pb.get("_kind") in ("external", "feedback", "perception") \
                        or (pb.get("_kind") == "video" and not self._use_video_as_main):
                    pass  # 不返回，pb 留在自缓存供下方感知附加复用
                else:
                    return pb
        if self._sources["glyph"]:
            gb = self.glyph_batch()
            if gb:
                return gb
        # [桌宠隔线蒸馏] 蒸馏配对（teacher→桌宠→student 回流）作真实优先链上的一环；
        # PetDistiller.sample_pair 已按 min_records 门控、随机采样防退化饿死，L8 零回归。
        # [P141-修复] pet批次也附加感知帧（原仅corpus批次附加，导致pet批次无感知输入）
        if self._sources["pet"]:
            pb_pet = self.pet_batch()
            if pb_pet:
                if self.attach_perception:
                    try:
                        pb = self._last_pb
                        if pb is None:
                            pb = self.perception_batch()
                        if pb:
                            for k in ("vision", "audio", "touch"):
                                if pb.get(k) is not None:
                                    pb_pet[k] = pb[k]
                            if pb.get("_simulated"):
                                pb_pet["_simulated"] = True
                                pb_pet["_percept_source"] = (
                                    "mixed" if pb.get("_has_physical") else "mock")
                            else:
                                pb_pet["_percept_source"] = "physical"
                    except Exception as e:  # noqa: BLE001 — L8
                        logger.warning("实时训练数据源: pet批次感知附加失败(降级): %s", str(e)[:60])
                return pb_pet
        if self._sources["corpus"]:
            cb = self.corpus_batch()
            if cb:
                # [P48-R10] 感知帧附加：语料批次同时携带感知帧（文本+感知双输入）。
                # 物理帧优先；无帧时 perception_batch 内部 mock 兜底并标注 _simulated（L10）。
                # 使 run_unified_step 生产训练中感知编码器真实收到梯度（R10"感知空转"修复）。
                if self.attach_perception:
                    try:
                        # [视频源] 复用本周期已取感知批（防 next_batch 内二次推进视频帧）
                        pb = self._last_pb
                        if pb is None:
                            pb = self.perception_batch()
                        if pb:
                            for k in ("vision", "audio", "touch"):
                                if pb.get(k) is not None:
                                    cb[k] = pb[k]
                            if pb.get("_simulated"):
                                cb["_simulated"] = True
                                # 混合批含真实帧 → 保留真实来源标注（不掩盖真实帧）
                                cb["_percept_source"] = (
                                    "mixed" if pb.get("_has_physical") else "mock")
                            else:
                                cb["_percept_source"] = "physical"
                    except Exception as e:  # noqa: BLE001 — L8
                        logger.warning("实时训练数据源: 感知帧附加失败(降级): %s", str(e)[:60])
                return cb
        if self._sources["reflection"]:
            rb = self.reflection_batch()
            if rb:
                # [P47] 统一价值吸收：enabled=false 零回归；不通过则跳过该源
                try:
                    from common.L4_0_engines.cognitive.value_absorber import should_absorb
                    if should_absorb(rb).get("absorb", True):
                        return rb
                except Exception as e:  # noqa: BLE001 — L8 原路径
                    logger.warning("价值吸收降级(吸收反思): %s", str(e)[:80])
                    return rb
        if self._sources["perception"] and pb:
            return pb  # mock 标注（明确 _simulated=True）
        return self._empty()

    def next_batch_for_scope(self, scope: Optional[str] = None) -> Dict[str, Any]:
        """[2026-08-25 统一训练引擎·scope] 按训练范围选批 — 全脑统一 scope 的数据源开关。

        full     → next_batch()：auto（语料为主 + 感知附加 + 视频 use_as_main 全模态）
        language → 仅语料文本（剥离感知帧，纯语言区域数据）
        video    → 视频解复用批（vision+audio+ASR 文本，_kind=video 优先；无视频回退
                  任何真实感知批；纯模拟才往下）——单独视频训练数据
        image    → 视觉帧批（保留 vision，剥离 audio/touch）——单独图像训练数据
        非法 scope 回退 full。L8：各源不可用 → 空批（标注 _simulated=True，不 crash）。
        """
        scope = (scope or "full").lower()
        if scope == "language":
            return self._language_batch()
        if scope == "video":
            return self._video_batch()
        if scope == "image":
            return self._image_batch()
        return self.next_batch()

    def _language_batch(self) -> Dict[str, Any]:
        """单独语言 scope：仅语料文本（corpus_batch 恒剥离感知帧），无文本 → 空批。"""
        cb = self.corpus_batch()
        if cb and cb.get("text"):
            cb["vision"] = None
            cb["audio"] = None
            cb["touch"] = None
            return cb
        return self._empty()

    def _video_batch(self) -> Dict[str, Any]:
        """单独视频 scope：视频解复用批（vision+audio+文本）优先；视频源禁用/未命中 →
        回退任何真实感知批；纯模拟 → 空批（不把模拟视频当真实视频训练）。"""
        pb = self.perception_batch()
        if pb and pb.get("_kind") == "video":
            return pb
        if pb and pb.get("_has_physical"):
            return pb
        return self._empty()

    def _image_batch(self) -> Dict[str, Any]:
        """单独图像 scope：视觉帧批（保留 vision，剥离 audio/touch）；无文本 → 空批。"""
        pb = self.perception_batch()
        if not pb or not pb.get("text"):
            return self._empty()
        img: Dict[str, Any] = dict(pb)
        img["audio"] = None
        img["touch"] = None
        return self._stamp_provenance(img)

    def _empty(self) -> Dict[str, Any]:
        self._call_stats["empty"] += 1
        return self._stamp_provenance({
            "text": "", "vision": None, "audio": None, "touch": None,
            "_source": "none", "_simulated": True, "_kind": "empty",
        })

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "RealtimeTrainingData (Phase 10-补丁3 P0-1)",
            "ok": self.ok,
            "enabled": self.enabled,
            "prefer": self.prefer,
            "sources": dict(self._sources),
            "corpus": {"ok": self._corpus_ok, "lines": len(self._corpus_lines),
                       "reason": self._corpus_reason},
            "perception": {"bridge_ok": self._get_bridge() is not None},
            "reflection": {"source_ok": self._get_reflection() is not None},
            "glyph": {"source_ok": self._get_glyph() is not None},
            "pet": {"source_ok": self._get_pet() is not None,
                    "pool_ok": getattr(self._get_pet(), "ok", False)},
            "video": {
                "enabled": bool(self._sources.get("video")),
                "stream_ok": self._video_stream is not None,
                "config": dict(self._video_cfg),
            },
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
        }


__all__ = ["RealtimeTrainingData"]

# [P573续 2026-10-13] import_files 批量数据集导入扩展（规则 G 补丁，主文件超 500 行）
from common.L4_0_engines.cognitive.realtime_training_data_import_patch import (
    RealtimeTrainingDataImportPatch,
)
RealtimeTrainingData.import_files = RealtimeTrainingDataImportPatch.import_files

# [P573续 2026-10-13 本能闭环] 自产语料持久化扩展（按日分卷落盘 + glob 扫描加载）
from common.L4_0_engines.cognitive.realtime_training_data_persist_patch import (
    RealtimeTrainingDataPersistPatch,
)
RealtimeTrainingData._persist_corpus_line = (
    RealtimeTrainingDataPersistPatch._persist_corpus_line)
RealtimeTrainingData._flush_persist_buffer = (
    RealtimeTrainingDataPersistPatch._flush_persist_buffer)
RealtimeTrainingData._expand_corpus_globs = (
    RealtimeTrainingDataPersistPatch._expand_corpus_globs)

