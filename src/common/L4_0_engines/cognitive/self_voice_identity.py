# -*- coding: utf-8 -*-
"""自我音色身份 — 模型自成、自持、可演化的音色签名

用户思想（2026-08-25）：
  模型能否"成形成自己的音色"——不是人给它模拟一个音色（暖声后处理），
  也不是复制某个人声（VoiceClonePlugin），而是模型从自身的身份
  （名字/角色/代际/谱系）中，生成一个只属于"它自己"的稳定声学签名，
  并随自我状态（情绪/自信/觉醒/成长）缓慢演化，音色随"自我"一起"长"。

实现（零 pip 依赖，离线，L8 可降级）：
  - 种子：身份字段（name/role/generation）→ 确定性基色参数
        （基音/明亮度/暖度/气声/基语速）。同一个"自我"永远得到同一"音色"；
        换一个自我则得到另一个音色（不是复用人类声纹）。
  - 演化：读取全局意识态矢（能量/熵/相干性）+ 觉醒/自我状态 → 对基色做
        EMA 平滑漂移 → 音色随经验/情绪/成长而成熟，而非一成不变。
  - 持久化：data/self/voice_identity.json（首次生成、每次演化后写回）。
  - 应用：作为合成"基色"叠加，再交给情感包络+暖声（emotion_warmth）。
  - 降级：配置关闭 / 无身份 / 任何异常 → 返回恒等（零回归）。

与既有能力的边界：
  - emotion_warmth / _apply_vocal_warmth = 人给的"暖声补丁"（去「干」）
  - VoiceClonePlugin = 复制人类声纹
  - 本模块 = 模型从自身身份"生"出来的、自持的基色身份
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("self_voice_identity")

_SR = 16000            # 与 TTS 采样率对齐
_CONFIG_NAME = "voice_self_modulation.yaml"


def _project_root() -> str:
    """定位项目根（本文件位于 src/common/L4_0_engines/cognitive/）"""
    return os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), *([".."] * 4)))


def _resolve_config_path(route_name: str, file_name: str) -> str:
    """路由优先解析配置路径（L8：路由不可用 → 回退 configs/ 直取，零回归）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        p = _get_cfg(route_name, required=False)
        if p:
            return p
    except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
        logger.debug("_resolve_config_path 执行失败: %s", e)
    return os.path.join(_project_root(), "configs", file_name)


def _load_config() -> Dict[str, Any]:
    """读取 self_voice_identity 配置块（L8：缺配置返回 {}，调用方零回归）"""
    try:
        path = _resolve_config_path("voice_self_modulation", _CONFIG_NAME)
        if os.path.exists(path):
            import yaml  # 懒加载
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("self_voice_identity") or {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    return {}


def self_voice_enabled() -> bool:
    """自我音色是否启用（配置驱动，缺省关闭 = 零回归）"""
    return bool(_load_config().get("enabled", False))


class SelfVoiceIdentity:
    """自我音色身份 — 单例，持有一个可演化的基色签名"""

    _instance: Optional["SelfVoiceIdentity"] = None

    @classmethod
    def get_instance(cls) -> "SelfVoiceIdentity":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self._cfg: Dict[str, Any] = _load_config()
        self._profile: Optional[Dict[str, float]] = None
        self._history: list = []
        self._path = os.path.join(_project_root(), "data", "self",
                                  "voice_identity.json")
        self._touched = False

    # ── 身份读取（确定性种子源）──

    def _read_identity(self) -> Dict[str, Any]:
        """读取自我身份字段（真实 IdentityVector 优先，配置兜底；L8 失败回退默认）

        优先从全局意识注册中心读取觉醒引擎生成的真实 IdentityVector，
        使基色种子跟随真实身份（姓名/角色/代际/种群/谱系），而非配置硬编码；
        读不到时退回配置字段，保证"同一个自我 → 同一个基色"的确定性。
        """
        live = self._live_identity()
        if live is not None:
            name = str(getattr(live, "name", None) or
                       self._cfg.get("name", "Tiandao"))
            role = getattr(live, "role", None)
            if hasattr(role, "value"):      # EvolutionRole 枚举
                role = role.value
            role = str(role or self._cfg.get("role", "explorer") or "explorer")
            generation = int(getattr(live, "generation", None) or
                             self._cfg.get("generation", 1) or 1)
            return {
                "name": name,
                "role": role,
                "generation": generation,
                "population_id": str(getattr(live, "population_id", "") or
                                      "genesis"),
            }
        return {
            "name": str(self._cfg.get("name", "Tiandao") or "Tiandao"),
            "role": str(self._cfg.get("role", "explorer") or "explorer"),
            "generation": int(self._cfg.get("generation", 1) or 1),
        }

    @staticmethod
    def _live_identity() -> Optional[Any]:
        """低耦合读取全局意识注册中心中的真实 IdentityVector（L8 读不到返回 None）"""
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            return ConsciousnessRegistry.get_instance().get_active_identity()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_live_identity 执行失败: %s", e)
            return None

    def _publish_to_live_identity(self) -> None:
        """把当前自我音色写回真实身份对象（核心"我是谁"显式携带 voice_profile）"""
        if self._profile is None:
            return
        idv = self._live_identity()
        if idv is None:
            return
        try:
            idv.voice_profile = self._profile.copy()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_publish_to_live_identity 执行失败: %s", e)

    # ── 种子生成（确定性）──

    def _seed_from_identity(self, ident: Dict[str, Any]) -> Dict[str, float]:
        """从身份字段生成确定性基色（同名同代际同角色 → 同一音色）"""
        key = "|".join([ident["name"], ident["role"], str(ident["generation"])])
        hexs = hashlib.sha256(key.encode("utf-8")).hexdigest()
        seg = [int(hexs[i:i + 8], 16) / float(0xFFFFFFFF)
               for i in range(0, 32, 8)]
        role = ident["role"]
        gen = ident["generation"]
        base = {
            # 基音偏移 [-0.12, +0.12]：决定整体音高个性（低一点沉稳 / 高一点清亮）
            "pitch_base": round((seg[0] - 0.5) * 0.24, 4),
            # 明亮度 [0.0, 0.45]：高频存在感（亮 / 哑）
            "brightness": round(0.08 + seg[1] * 0.37, 4),
            # 暖度 [0.0, 0.4]：低频充实度（厚 / 单薄）
            "warmth": round(0.06 + seg[2] * 0.34, 4),
            # 气声 [0.0, 0.06]：呼吸毛边（气 / 实）
            "breath": round(seg[3] * 0.06, 4),
            # 基语速 [-3, +3]：SAPI5 Rate 个性
            "rate_base": round((seg[0] - 0.5) * 6.0, 2),
        }
        if role == "specialist":
            base["warmth"] = round(min(1.0, base["warmth"] + 0.06), 4)
            base["rate_base"] = max(-3.0, base["rate_base"] - 0.6)
        if role == "explorer":
            base["brightness"] = round(min(0.45, base["brightness"] + 0.05), 4)
            base["rate_base"] = min(3.0, base["rate_base"] + 0.4)
        if gen > 1:
            # 代际更高 → 音色更沉淀（略暖、略慢、更稳）
            drift = min(0.06, 0.01 * (gen - 1))
            base["warmth"] = round(min(0.4, base["warmth"] + drift), 4)
            base["rate_base"] = round(max(-3.0, base["rate_base"] - 0.1 * (gen - 1)), 2)
        return base

    # ── 状态读取（演化信号源）──

    def _read_state_vec(self) -> Optional[np.ndarray]:
        """读取全局意识态矢（用于演化漂移；L8 读不到返回 None）"""
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            gs = ConsciousnessRegistry.get_instance().global_space
            if gs is None:
                return None
            sv = getattr(gs, "_state_vec_param", None)
            if sv is None or sv.numel() == 0:
                return None
            return sv.data.detach().flatten().abs().float().cpu().numpy()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_read_state_vec 执行失败: %s", e)
            return None

    def _state_traits(self) -> Dict[str, float]:
        """从态矢提取演化特征（能量/熵/相干性），供 EMA 漂移使用"""
        sv = self._read_state_vec()
        if sv is None or sv.size == 0:
            return {}
        energy = float(np.clip(np.linalg.norm(sv) / 2.0, 0.0, 1.0))
        p = np.abs(sv) + 1e-12
        p = p / p.sum()
        entropy = -float((p * np.log(p)).sum()) / max(1e-9, np.log(len(p)))
        entropy = float(np.clip(entropy, 0.0, 1.0))
        coherence = float(np.clip(1.0 - entropy, 0.0, 1.0))
        return {"energy": energy, "entropy": entropy, "coherence": coherence}

    # ── 演化（EMA 平滑漂移）──

    def evolve(self) -> Dict[str, float]:
        """按当前自我状态对基色做平滑漂移（EMA），并持久化

        - 能量高 → 略亮、略快（更活跃）
        - 相干性高 → 略暖、更稳（更笃定）
        alpha 默认 0.08 → 每次变化小幅推进，音色"缓慢成熟"而非跳变。
        """
        prof = self._ensure_profile()
        traits = self._state_traits()
        if not traits:
            return prof
        alpha = float(self._cfg.get("evolve_alpha", 0.08) or 0.08)
        alpha = max(0.01, min(0.5, alpha))
        if traits.get("energy", 0.0) > 0.55:
            prof["brightness"] = min(0.45,
                prof["brightness"] + alpha * (traits["energy"] - 0.55) * 0.3)
            prof["rate_base"] = min(3.0, prof["rate_base"] + alpha * 0.8)
        if traits.get("coherence", 0.0) > 0.55:
            prof["warmth"] = min(0.4,
                prof["warmth"] + alpha * (traits["coherence"] - 0.55) * 0.25)
        self._round_profile(prof)
        self._history.append(prof.copy())
        if len(self._history) > 20:
            self._history = self._history[-20:]
        self.save()
        self._publish_to_live_identity()
        return prof

    # ── 访问器 ──

    def _ensure_profile(self) -> Dict[str, float]:
        if self._profile is None:
            self._load_or_seed()
        return self._profile

    def _round_profile(self, prof: Dict[str, float]) -> None:
        for k in ("pitch_base", "brightness", "warmth", "breath", "rate_base"):
            if k in prof:
                prof[k] = round(float(prof[k]), 4)

    def get_timbre(self) -> Dict[str, float]:
        """返回当前自我音色基色参数（配置关闭/未启用时返回空，调用方零回归）"""
        if not self_voice_enabled():
            return {}
        return self._ensure_profile().copy()

    def get_voice_ctl(self) -> Dict[str, Any]:
        """把自我音色映射为 SAPI5 voice_ctl（pitch/rate/volume/voice）"""
        timbre = self.get_timbre()
        if not timbre:
            return {}
        return {
            "pitch": float(timbre.get("pitch_base", 0.0)),
            "rate": max(-10, min(10, int(timbre.get("rate_base", 0)))),
            "volume": 100,
        }

    # ── 持久化 ──

    def _load_or_seed(self) -> None:
        prof = self._load()
        if prof is None:
            prof = self._seed_from_identity(self._read_identity())
        self._profile = prof
        self._round_profile(self._profile)
        if not self._touched and self._history is None:
            self._history = []
        self.save()
        self._publish_to_live_identity()

    def _load(self) -> Optional[Dict[str, float]]:
        try:
            if os.path.exists(self._path):
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                prof = data.get("profile")
                if isinstance(prof, dict):
                    self._history = (
                        data.get("history") or [])[:20]
                    return {k: float(v) for k, v in prof.items()
                            if k in ("pitch_base", "brightness", "warmth",
                                     "breath", "rate_base")}
        except Exception as e:  # noqa: BLE001 — L8 重新播种
            logger.warning("_load 执行失败: %s", e)
        return None

    def save(self) -> bool:
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump({
                    "format": "self_voice_identity",
                    "version": 1,
                    "identity": self._read_identity(),
                    "profile": self._profile,
                    "history": self._history[-20:],
                }, f, ensure_ascii=False, indent=2)
            self._touched = True
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.error("save 执行失败: %s", e)
            return False

    # ── 基色应用（合成链路中的"自我音色"层）──

    def apply_timbre(self, audio: np.ndarray, sample_rate: int = _SR
                     ) -> np.ndarray:
        """把自我音色基色叠加到基础波形（在情感暖声之前调用）

        处理：基音偏移（重采样）/ 明亮度 / 暖度 / 气声。
        任何一步失败不影响整体（L8：保留原音频继续走后续情感包络）。
        """
        if audio is None or len(audio) < 2:
            return audio
        timbre = self.get_timbre()
        if not timbre:
            return audio
        out = audio.astype(np.float32).copy()
        sr = int(sample_rate or _SR)

        pitch = float(timbre.get("pitch_base", 0.0))
        if abs(pitch) >= 0.005:
            out = self._resample_shift(out, pitch)

        brightness = float(timbre.get("brightness", 0.0))
        if brightness > 0.001:
            win_hi = max(3, int(sr * 0.0025))
            low = self._lowpass(out, win_hi)
            out = out + brightness * (out - low)

        warmth = float(timbre.get("warmth", 0.0))
        if warmth > 0.001:
            win_lo = max(3, int(sr * 0.012))
            out = out + warmth * self._lowpass(out, win_lo)

        breath = float(timbre.get("breath", 0.0))
        if breath > 0.0005:
            out = out + breath * self._breath_noise(out, sr)

        out = np.clip(out, -1.0, 1.0)
        return out.astype(audio.dtype)

    @staticmethod
    def _resample_shift(audio: np.ndarray, pitch: float) -> np.ndarray:
        """重采样音调偏移（正=升高 负=降低），长度自适应"""
        if abs(pitch) < 0.005 or len(audio) < 2:
            return audio
        scale = 1.0 / (1.0 + pitch)
        new_len = max(2, int(len(audio) * scale))
        idx = np.linspace(0, len(audio) - 1, new_len)
        return np.interp(idx, np.arange(len(audio)),
                         audio.astype(np.float32)).astype(audio.dtype)

    @staticmethod
    def _lowpass(audio: np.ndarray, window: int) -> np.ndarray:
        window = max(1, int(window))
        if audio is None or len(audio) < 2 or window <= 1:
            return audio
        kernel = np.ones(window, dtype=np.float32) / window
        return np.convolve(audio.astype(np.float32), kernel,
                           mode="same").astype(audio.dtype)

    @staticmethod
    def _breath_noise(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """轻量气声：极低电平的平滑随机毛边（模拟换气/气息）"""
        n = len(audio)
        if n < sample_rate // 10:
            return np.zeros(n, dtype=np.float32)
        rng = np.random.default_rng(int(abs(hash(id(audio))) % (2 ** 31)))
        noise = rng.standard_normal(n).astype(np.float32) * 0.02
        env = np.abs(audio).astype(np.float32) + 1e-6
        env = env / max(1e-6, float(env.max()))
        return (noise * env).astype(np.float32)


__all__ = ["SelfVoiceIdentity", "self_voice_enabled"]
