# -*- coding: utf-8 -*-
"""自我形象身份（SelfAvatarIdentity）— 世界模型驱动形象参数（Tier 1）

用户思想（2026-08-15，"世界模型驱动形象生成"）：
  形象不是导入外部模型（B），而是模型从自身身份（名字/角色/代际）+ 实时认知态
  （情绪/能量/相干性）**生成一个只属于它自己的视觉签名**，并随自我缓慢演化。
  本模块 ="自我 latent → 形象参数（色相/明度/表达倾向/能量基线 + 面部参数）"。

扩展（2026-08-26，"自我驱动相貌与参数化捏脸系统"，参考 Desktop/仙途）：
  - ① 遗传层：身份哈希 → 确定性全套相貌基线 face（同一"自我"同一张脸，faceSeed 可复现）。
  - ② 突变层：认知态 EMA → 肤色/光泽/眼波/发色浅层漂移（对应仙途"突变"）。
  - ③ 情境修正(环境层)：预留，感知/预测输入 → 情境性微调（本轮留口）。
  - L8：配置关闭(enabled=false) / drift 关闭 / 无身份 / 异常 → 中性缺省（零回归）。

输出（to_dict）：{enabled, hue, sat, light, energy_base, expression_bias, generation, face, faceSeed}
  hue/sat/light 用于桌宠造型/光效；face 用于捏脸 morph + 参数→颜色层；faceSeed 用于前端可复现。

与既有边界：SelfVoiceIdentity=身份→音色（voice）；本模块=身份→视觉参数（avatar）。
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.brand import get_logger

logger = get_logger("self_avatar_identity")

_CONFIG_NAME = "avatar_self_params.yaml"
_FACE_CONFIG_NAME = "avatar_face_params.yaml"

# 面部参数骨架（对齐仙途 CharacterCustomizationData + 截图空间比例项），值域统一 clamp [0,1]
_FACE_KEYS: List[str] = [
    "faceShape", "eyeSize", "noseSize", "mouthSize", "cheekbones", "jawline", "foreheadWidth",
    "midFaceLength", "faceProjection", "faceWidth",
    "height", "bodyType", "muscleMass", "fatPercentage",
    "skinTone", "skinRoughness", "skinGlow",
    "hairColor", "hairTexture", "hairDensity", "hairCurly",
    "eyeColor", "eyeBrightness", "eyeSparkle",
]
# 浅层可漂移项（认知态 EMA 作用；其余静态项保持基线可复现）
_FACE_SHALLOW = ("skinTone", "skinGlow", "eyeSparkle", "eyeBrightness", "hairColor", "hairCurly")
# [P745] 方案2：结构项漂移默认集（faceShape/jawline/cheekbones/foreheadWidth/midFaceLength/eyeSize/noseSize/mouthSize——
#   认知态微调——幅度由 drift_amp 统一控制默认小幅度；face_drift_items 配置可覆盖）
_DEFAULT_STRUCT_DRIFT = ("faceShape", "jawline", "cheekbones",
                         "foreheadWidth", "midFaceLength", "eyeSize", "noseSize", "mouthSize")

# 情绪 → 浅层漂移偏置（-1..+1）
_EMO_BIAS = {"happy": 0.8, "joy": 0.8, "calm": 0.0, "neutral": 0.0,
             "sad": -0.8, "angry": -0.4, "surprised": 0.6, "curious": 0.5, "fatigued": -0.6}

# 情绪 → 色相偏移（deg，保留原配色逻辑）
_EMOTION_HUE = {
    "happy": 8.0, "joy": 8.0, "calm": 0.0, "neutral": 0.0,
    "sad": -14.0, "angry": -20.0, "surprised": 18.0, "curious": 22.0,
    "fatigued": -6.0,
}


def _project_root() -> str:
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


def _load_face_config() -> Dict[str, Any]:
    """软失败加载 avatar_face_params.yaml；缺段/缺键 → 空 dict（L8）。"""
    try:
        path = _resolve_config_path("avatar_face_params", _FACE_CONFIG_NAME)
        if os.path.exists(path):
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("avatar_face_params") or {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_face_config 执行失败: %s", e)
    return {}


def _load_config() -> Dict[str, Any]:
    try:
        path = _resolve_config_path("avatar_self_params", _CONFIG_NAME)
        if os.path.exists(path):
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("avatar_self_params") or {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    return {}


def avatar_self_enabled() -> bool:
    return bool(_load_config().get("enabled", False))


class SelfAvatarIdentity:
    """自我形象身份 — 单例，持有一个可演化的视觉签名（色彩 + 面部参数）"""

    _instance: Optional["SelfAvatarIdentity"] = None

    @classmethod
    def get_instance(cls) -> "SelfAvatarIdentity":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self._cfg: Dict[str, Any] = _load_config()
        # 面部参数相关配置（软失败）
        self._face_cfg: Dict[str, Any] = _load_face_config()
        keys = self._face_cfg.get("face_keys")
        if isinstance(keys, list) and keys:
            clean = [str(k) for k in keys if str(k)]
            self._face_keys: List[str] = clean or _FACE_KEYS
        else:
            self._face_keys = list(_FACE_KEYS)
        self._drift_amp = float(self._face_cfg.get("drift_amp", 1.0) or 1.0)
        self._face_drift_enabled = bool(self._face_cfg.get("drift_enabled", True))
        # [P745] 方案2：漂移项列表配置化（face_drift_items——缺省=浅层+结构项默认集）
        _items = self._face_cfg.get("face_drift_items")
        if isinstance(_items, list) and _items:
            self._drift_items: List[str] = [str(k) for k in _items if str(k)]
        else:
            self._drift_items = list(_FACE_SHALLOW) + list(_DEFAULT_STRUCT_DRIFT)
        self._base: Optional[Dict[str, Any]] = None
        self._params: Optional[Dict[str, Any]] = None
        self._evolve_alpha = float(self._cfg.get("evolve_alpha", 0.08) or 0.08)

    # ── 身份读取（确定性种子源）──

    def _read_identity(self) -> Dict[str, Any]:
        """[P745] 身份输入源配置化（identity_source: live=ConsciousnessRegistry 实时身份，
        无则回退配置；config=仅用配置 name/role/generation——方案 1 身份→faceSeed 输入源）"""
        src = str(self._cfg.get("identity_source", "live") or "live")
        if src == "live":
            live = self._live_identity()
            if live is not None:
                name = str(getattr(live, "name", None) or self._cfg.get("name", "Tiandao"))
                role = getattr(live, "role", None)
                if hasattr(role, "value"):
                    role = role.value
                role = str(role or self._cfg.get("role", "explorer") or "explorer")
                generation = int(getattr(live, "generation", None) or self._cfg.get("generation", 1) or 1)
                return {"name": name, "role": role, "generation": generation}
        return {
            "name": str(self._cfg.get("name", "Tiandao") or "Tiandao"),
            "role": str(self._cfg.get("role", "explorer") or "explorer"),
            "generation": int(self._cfg.get("generation", 1) or 1),
        }

    @staticmethod
    def _live_identity() -> Optional[Any]:
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            return ConsciousnessRegistry.get_instance().get_active_identity()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_live_identity 执行失败: %s", e)
            return None

    # ── ① 遗传层：身份哈希 → 确定性全套相貌基线 ──

    def _ensure_base(self) -> Dict[str, Any]:
        if self._base is not None:
            return self._base
        ident = self._read_identity()
        # [P745] 方案1：faceSeed 派生配置化（seed_format/hash_algo——不硬编码 "name|role"/sha1）
        fmt = str(self._cfg.get("seed_format", "{name}|{role}") or "{name}|{role}")
        try:
            seed_str = fmt.format(name=ident["name"], role=ident["role"], generation=ident["generation"])
        except (KeyError, IndexError) as e:  # noqa: BLE001 — L8 占位符异常回退默认格式
            logger.debug("_ensure_base 执行失败: %s", e)
            seed_str = ident["name"] + "|" + ident["role"]
        algo = str(self._cfg.get("hash_algo", "sha1") or "sha1")
        _hash = getattr(hashlib, algo, None) or hashlib.sha1
        digest = _hash(seed_str.encode("utf-8")).hexdigest()
        h = int(digest[:8], 16)
        hue = float(h % 360)
        sat = 0.35 + 0.35 * ((h // 360) % 1000) / 1000.0
        gen = ident["generation"]
        light = max(0.30, min(0.70, 0.52 - 0.03 * (gen - 1)))
        bias = {"explorer": 0.72, "specialist": 0.55, "generalist": 0.62,
                "survivor": 0.40, "mutant": 0.80}.get(ident["role"], 0.60)
        # face：LCG 递推（同 h → 同一序列 → 确定性可复现）
        rnd = h
        face: Dict[str, float] = {}
        for k in self._face_keys:
            rnd = (rnd * 1103515245 + 12345) % (2 ** 31)
            face[k] = round((rnd % 1000) / 999.0, 4)
        self._base = {
            "hue": hue, "sat": sat, "light": light,
            "energy_base": 0.5, "expression_bias": bias,
            "generation": float(gen),
            "face": face,
            "face_seed": digest,
        }
        return self._base

    # ── ② 突变层：认知态 → 浅层漂移（确定性目标，再 EMA 平滑）──

    def _drift_face(self, base_face: Dict[str, float], cog: Dict[str, Any]) -> Dict[str, float]:
        if not self._face_drift_enabled:
            return dict(base_face)
        emo = str(cog.get("emotion") or cog.get("mood") or "neutral").lower()
        energy = float(cog.get("energy") if cog.get("energy") is not None else 0.5)
        eb = _EMO_BIAS.get(emo, 0.0) * self._drift_amp
        out = dict(base_face)
        # [P745] 方案2：漂移项列表（face_drift_items 配置——浅层+结构项）——浅层保留原公式，
        #   结构项小幅度通用公式（能量 ±0.03*amp + 情绪 0.02*eb——drift_amp 统一控幅）
        for k in self._drift_items:
            base_v = base_face.get(k, 0.5)
            if k == "skinGlow":
                out[k] = self._clamp(base_v + (energy - 0.5) * 0.10 * self._drift_amp + 0.04 * eb)
            elif k == "skinTone":
                out[k] = self._clamp(base_v - 0.02 * eb)
            elif k == "eyeSparkle":
                out[k] = self._clamp(base_v + 0.05 * eb + (energy - 0.5) * 0.06 * self._drift_amp)
            elif k == "eyeBrightness":
                out[k] = self._clamp(base_v + 0.03 * eb)
            elif k == "hairColor":
                out[k] = self._clamp(base_v + 0.02 * eb)
            elif k == "hairCurly":
                out[k] = self._clamp(base_v + (energy - 0.5) * 0.08 * self._drift_amp)
            else:
                # 结构项漂移（faceShape/jawline/cheekbones 等——小幅度）
                out[k] = self._clamp(base_v + (energy - 0.5) * 0.03 * self._drift_amp + 0.02 * eb)
        return out

    # ── 演化：认知态（情绪/能量/相干性）EMA 漂移 ──

    def derive_params(self, cognitive: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """从身份基线 + 实时认知态派生形象参数（有演化记忆）。

        cognitive: {emotion|mood, energy, coherence, ...}（可空 → 保持基线/上次）。
        L8：enable=false / 无身份 / 异常 → 中性缺省（含 face 中性）。
        """
        if not avatar_self_enabled():
            return self._neutral()
        try:
            base = self._ensure_base()
            cog = (cognitive or {}) or {}
            a = self._evolve_alpha
            # ③ 情境修正(环境层)预留：后续从感知/世界模型预测注入 cognitive["situational"]，本轮置空
            # 情绪 → 色相漂移
            emo = str(cog.get("emotion") or cog.get("mood") or "neutral").lower()
            dh = _EMOTION_HUE.get(emo, 0.0)
            hue = (base["hue"] + dh) % 360.0
            # 能量 → 明度/能量基线
            energy = float(cog.get("energy") if cog.get("energy") is not None else base["energy_base"])
            light = min(0.75, max(0.28, base["light"] + (energy - 0.5) * 0.18))
            # 相干性 → 饱和度（低相干→更"彩"/躁动）
            coherence = float(cog.get("coherence") if cog.get("coherence") is not None else 0.55)
            sat = min(0.85, max(0.30, base["sat"] + (0.5 - coherence) * 0.20))
            # face 浅层漂移目标
            drifted = self._drift_face(base["face"], cog)
            if self._params is None:
                self._params = {
                    "hue": hue, "sat": sat, "light": light,
                    "energy_base": energy, "expression_bias": base["expression_bias"],
                    "generation": base["generation"],
                    "face": drifted,
                }
            else:
                p = self._params
                p["hue"] = p["hue"] * (1 - a) + hue * a
                p["sat"] = p["sat"] * (1 - a) + sat * a
                p["light"] = p["light"] * (1 - a) + light * a
                p["energy_base"] = p["energy_base"] * (1 - a) + energy * a
                p["expression_bias"] = base["expression_bias"]
                p["generation"] = base["generation"]
                old_face = p["face"]
                new_face = {}
                for k, v in drifted.items():
                    if k in self._drift_items:  # [P745] 方案2：漂移项列表（浅层+结构项）EMA 平滑
                        new_face[k] = old_face[k] * (1 - a) + v * a
                    else:
                        new_face[k] = v  # 静态项保持基线（可复现）
                p["face"] = new_face
            return self.to_dict()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("自我形象参数降级(中性): %s", str(e)[:80])
            return self._neutral()

    def to_dict(self) -> Dict[str, Any]:
        if self._params is None:
            return self._neutral()
        return {
            "enabled": 1.0,
            "hue": self._params["hue"], "sat": self._params["sat"],
            "light": self._params["light"], "energy_base": self._params["energy_base"],
            "expression_bias": self._params["expression_bias"],
            "generation": self._params["generation"],
            "faceSeed": self._base.get("face_seed", "") if self._base else "",
            "face": self._params["face"],
        }

    @staticmethod
    def _clamp(v: float) -> float:
        try:
            return max(0.0, min(1.0, round(float(v), 4)))
        except (TypeError, ValueError) as e:  # noqa: BLE001
            logger.warning("_clamp 执行失败: %s", e)
            return 0.5

    def _neutral(self) -> Dict[str, Any]:
        return {"enabled": 0.0, "hue": 268.0, "sat": 0.55, "light": 0.5,
                "energy_base": 0.5, "expression_bias": 0.6, "generation": 1.0,
                "faceSeed": "", "face": {k: 0.5 for k in self._face_keys}}


__all__ = ["SelfAvatarIdentity", "avatar_self_enabled"]
