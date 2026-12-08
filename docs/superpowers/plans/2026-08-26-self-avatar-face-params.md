# 自我驱动相貌与参数化捏脸系统 实施方案

> **For agentic workers:** 本方案按"小步试点 + 每步验证"编写。每个 Step 是一个 2-5 分钟的独立动作，步骤用 `- [ ]` 复选框跟踪。执行任何一步后必须运行该步的验证命令并确认预期输出，绿了才进入下一步；红了立即用该 Task 的回滚命令还原。所有 python 命令用项目虚拟环境 `.venv\Scripts\python.exe`（含 numpy/pytest），**勿用系统 python**。

**Goal:** 把"方案 2 · 自我驱动相貌"落地——扩展现有 `SelfAvatarIdentity`（当前只驱动色彩签名 `{hue,sat,light,energy_base,expression_bias}`），新增**面部参数签名 `face`**：身份哈希 → 确定性相貌基线（遗传层），认知态 EMA → 肤色/光泽/眼波/发色浅层漂移（突变层），`to_dict()` 暴露 `face` + `faceSeed`；前端 `desktop_pet_3d.html` 增加**捏脸滑杆面板 + `applyFaceMorph()` + 参数→颜色层 + 平滑过渡**；模型资产走**合规 humanoid + soldier 兜底**。全部配置软失败、L8 零回归。

**Architecture（三层生成 + 双渲染通道，源自设计文档第 4/9 章）：**
```
身份(name/role/generation) ⊕ 认知态(情绪/能量/相干性)
   │  SelfAvatarIdentity
   ▼
① 身份基线(遗传) 身份哈希→face 全套 0-1 参数   ── 确定性可复现(faceSeed)
   ▼
② 认知态漂移(突变) EMA→肤色/光泽/眼波/发色微漂移
   ▼
③ 情境修正(环境)  感知/预测→情境性微调(预留)
   ▼  + 手动滑杆 override(overrideEnabled)
   ▼
GLB morph 权重(morph 通道)  ⊕  材质 RGBA 渐变(参数→颜色通道, 不依赖 morph)
```

**Tech Stack:** Python（无 torch 强依赖，numpy/yaml 为主）；Three.js（已用 `three.module.min.js` + `GLTFLoader.js`）；配置驱动软失败；PowerShell 7；用 `.venv\Scripts\python.exe -m pytest`。前端纯 HTML/CSS/JS，不引入新框架。

**硬约束贯穿：** L4 权重≤500MB / L8 降级（任何缺失→中性/回退）/ L12 零网络（GLB 本地 fetch）/ 配置驱动 / 复用不重造 / 自我生成≠导入外部模型 / 合规授权。

---

## 关键事实（执行前必读）

| 事实 | 值 |
|------|-----|
| 后端核心文件 | `src/common/L4_0_engines/cognitive/avatar_self_params.py` |
| 后端当前输出 | `{enabled,hue,sat,light,energy_base,expression_bias,generation}`（无 face） |
| 要新增输出 | `face`（24 项 0-1）+ `faceSeed`（身份哈希 hex） |
| 配置文件(现有) | `configs/avatar_self_params.yaml`（enabled: true） |
| 配置文件(新增) | `configs/avatar_face_params.yaml`（软失败加载，全量配置化） |
| 前端文件 | `client/web/desktop_pet_3d.html` |
| 前端 morph 先例 | `applyMorphViseme()`（L316）用 `morphTargetDictionary`+`morphTargetInfluences` |
| 前端自我签名拉取 | `fetchSelfAvatar()`（L226）→ `applySelfPalette(j.params)` |
| 前端初始化锚点 | `init3D()` L468 `fetchSelfAvatar()`、L472 `loadHumanoid()` |
| 动画循环锚点 | L682 `applyMorphViseme(petMouth())`（在此后加 `stepFaceTransition(dt)`） |
| 面板插入锚点 | `#skins`（L153）附近 |
| GLB 资产目录 | `client/web/assets/{soldier.glb, robot-expressive.glb}` |
| 测试风格参考 | `tests/test_cognitive_split.py`（`sys.path.insert(0,'src')` + pytest） |
| 现有无 avatar 测试 | 已确认 `tests/` 无任何 `avatar_self_params` 测试 → 需新建 |
| 测试运行器 | `.venv\Scripts\python.exe -m pytest <file> -q` |
| 导入路径(测试用) | `from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity` |

**前端 morph 命名规则（模型无关，仿 `applyMorphViseme`）：** 按关键词匹配 morph target 名，匹配到→写权重；匹配不到→跳过（L8）。

---

## 文件结构（本次触及）

- **修改**：`src/common/L4_0_engines/cognitive/avatar_self_params.py`（后端扩展核心）
- **新建**：`configs/avatar_face_params.yaml`（软失败配置）
- **修改**：`client/web/desktop_pet_3d.html`（捏脸面板 + morph/颜色/过渡）
- **新建**：`tests/test_avatar_face_params.py`（契约测试，先红后绿）
- **新建**：`client/web/assets/humanoid-face.glb`（合规 humanoid，**人工放置**；代码侧做兜底链）
- 不改：`src/common/L5_2_services/api/servers/chat.py`（`/api/pet/avatar` 直接透传 `derive_params()`，后端扩展后自动带 `face`）

---

## Phase 0：基线确认（零风险）

### Task 0.1：记录后端当前行为基线（改前快照）

- [ ] **Step 1：快照当前 `derive_params()` 输出键**

Run:
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity; p=SelfAvatarIdentity.get_instance().derive_params(); print('KEYS', sorted(p.keys())); print('face?', 'face' in p)"
```
Expected: `KEYS ['enabled', 'energy_base', 'expression_bias', 'generation', 'hue', 'light', 'sat']` 且 `face? False`（**此时无 face，是后续做绿的目标**）

- [ ] **Step 2：确认现有 cognitive 测试全绿（改前基线）**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_cognitive_split.py -q
```
Expected: `6 passed`

- [ ] **Step 3：确认配置可读**

Run:
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from common.L4_0_engines.cognitive.avatar_self_params import avatar_self_enabled; print('enabled', avatar_self_enabled())"
```
Expected: `enabled True`

---

## Phase A：后端扩展（TDD：先红后绿）

### Task A.1：写"自我相貌"契约测试（先红）

**Files:**
- Create: `tests/test_avatar_face_params.py`

- [ ] **Step 1：写测试文件（完整代码）**

```python
# tests/test_avatar_face_params.py
# -*- coding: utf-8 -*-
"""自我相貌(face)契约测试：face 存在性/取值域/可复现性/认知漂移/L8 中性。
先红后绿：当前实现无 face → 本测试应失败；实现后再过。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest

from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity

# 浅层可漂移项（认知态会细微改变；其余静态项应保持基线可复现）
FACE_SHALLOW = ("skinTone", "skinGlow", "eyeSparkle", "eyeBrightness", "hairColor", "hairCurly")


@pytest.fixture
def fresh():
    SelfAvatarIdentity._instance = None
    return SelfAvatarIdentity.get_instance()


class TestAvatarFaceParams:
    def test_derive_exposes_face_and_seed(self, fresh):
        p = fresh.derive_params({"energy": 0.6, "coherence": 0.7})
        assert "face" in p and isinstance(p["face"], dict)
        assert "faceSeed" in p and p["faceSeed"]

    def test_face_values_clamped(self, fresh):
        p = fresh.derive_params()
        assert p["face"], "face 不应为空"
        for k, v in p["face"].items():
            assert 0.0 <= v <= 1.0, f"{k}={v} 越界"

    def test_face_shape_stable_same_identity(self, fresh):
        p1 = fresh.derive_params({"emotion": "calm"})
        SelfAvatarIdentity._instance = None
        p2 = SelfAvatarIdentity.get_instance().derive_params({"emotion": "calm"})
        for k, v in p2["face"].items():
            if k not in FACE_SHALLOW:
                assert abs(p1["face"][k] - v) < 1e-6, f"{k} 不同身份应不同但同身份应可复现"

    def test_cognitive_drift_changes_shallow(self, fresh):
        p_low = fresh.derive_params({"energy": 0.2, "emotion": "sad"})
        SelfAvatarIdentity._instance = None
        p_high = SelfAvatarIdentity.get_instance().derive_params({"energy": 0.9, "emotion": "happy"})
        diffs = [abs(p_low["face"][k] - p_high["face"][k]) for k in FACE_SHALLOW if k in p_low["face"] and k in p_high["face"]]
        assert diffs, "浅层项应存在"
        assert any(d > 0.02 for d in diffs), f"认知态应引起浅层漂移, diffs={diffs}"

    def test_neutral_when_disabled(self, fresh, monkeypatch):
        import common.L4_0_engines.cognitive.avatar_self_params as m
        monkeypatch.setattr(m, "avatar_self_enabled", lambda: False)
        p = m.SelfAvatarIdentity.get_instance().derive_params()
        assert p["enabled"] == 0.0
        assert p["face"]["skinTone"] == 0.5
        assert p["face"]["skinGlow"] == 0.5

    def test_color_signature_still_present(self, fresh):
        p = fresh.derive_params()
        for k in ("hue", "sat", "light", "energy_base", "expression_bias", "generation"):
            assert k in p, f"缺失色彩签名项 {k}（零回归）"
```

- [ ] **Step 2：运行 → 确认 RED（当前无 face）**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_avatar_face_params.py -q
```
Expected: **失败**（至少 `test_derive_exposes_face_and_seed` 因 `assert "face" in p` 失败）。`test_color_signature_still_present` 可能通过（现有行为），其余 face 相关全红。**看到红即达成"先红"，进入 Task A.2。** 此步不提交。

### Task A.2：实现后端扩展（绿 + 回归 + 提交）

**Files:**
- Modify: `src/common/L4_0_engines/cognitive/avatar_self_params.py`

- [ ] **Step 1：整文件重写为扩展版（完整代码）**

```python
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


def _load_face_config() -> Dict[str, Any]:
    """软失败加载 avatar_face_params.yaml；缺段/缺键 → 空 dict（L8）。"""
    try:
        path = os.path.join(_project_root(), "configs", _FACE_CONFIG_NAME)
        if os.path.exists(path):
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("avatar_face_params") or {}) or {}
    except Exception:  # noqa: BLE001 — L8
        pass
    return {}


def _load_config() -> Dict[str, Any]:
    try:
        path = os.path.join(_project_root(), "configs", _CONFIG_NAME)
        if os.path.exists(path):
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("avatar_self_params") or {}) or {}
    except Exception:  # noqa: BLE001 — L8
        pass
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
        self._base: Optional[Dict[str, Any]] = None
        self._params: Optional[Dict[str, Any]] = None
        self._evolve_alpha = float(self._cfg.get("evolve_alpha", 0.08) or 0.08)

    # ── 身份读取（确定性种子源）──

    def _read_identity(self) -> Dict[str, Any]:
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
        except Exception:  # noqa: BLE001 — L8
            return None

    # ── ① 遗传层：身份哈希 → 确定性全套相貌基线 ──

    def _ensure_base(self) -> Dict[str, Any]:
        if self._base is not None:
            return self._base
        ident = self._read_identity()
        seed_str = ident["name"] + "|" + ident["role"]
        h = int(hashlib.sha1(seed_str.encode("utf-8")).hexdigest()[:8], 16)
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
            "face_seed": hashlib.sha1(seed_str.encode("utf-8")).hexdigest(),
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
        out["skinGlow"] = self._clamp(base_face.get("skinGlow", 0.5) + (energy - 0.5) * 0.10 * self._drift_amp + 0.04 * eb)
        out["skinTone"] = self._clamp(base_face.get("skinTone", 0.5) - 0.02 * eb)
        out["eyeSparkle"] = self._clamp(base_face.get("eyeSparkle", 0.5) + 0.05 * eb + (energy - 0.5) * 0.06 * self._drift_amp)
        out["eyeBrightness"] = self._clamp(base_face.get("eyeBrightness", 0.5) + 0.03 * eb)
        out["hairColor"] = self._clamp(base_face.get("hairColor", 0.5) + 0.02 * eb)
        out["hairCurly"] = self._clamp(base_face.get("hairCurly", 0.5) + (energy - 0.5) * 0.08 * self._drift_amp)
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
                    if k in _FACE_SHALLOW:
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
        except (TypeError, ValueError):  # noqa: BLE001
            return 0.5

    def _neutral(self) -> Dict[str, Any]:
        return {"enabled": 0.0, "hue": 268.0, "sat": 0.55, "light": 0.5,
                "energy_base": 0.5, "expression_bias": 0.6, "generation": 1.0,
                "faceSeed": "", "face": {k: 0.5 for k in self._face_keys}}


__all__ = ["SelfAvatarIdentity", "avatar_self_enabled"]
```

- [ ] **Step 2：语法编译校验**

Run:
```powershell
.venv\Scripts\python.exe -c "import py_compile; py_compile.compile('src/common/L4_0_engines/cognitive/avatar_self_params.py', doraise=True); print('compile OK')"
```
Expected: `compile OK`

- [ ] **Step 3：运行契约测试 → 确认 GREEN**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_avatar_face_params.py -q
```
Expected: `6 passed`

- [ ] **Step 4：回归现有认知测试零回归**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_cognitive_split.py -q
```
Expected: `6 passed`

- [ ] **Step 5：API 端点自动透传 face 验证**

Run:
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity; p=SelfAvatarIdentity.get_instance().derive_params(); print('color', p['hue'], p['sat']); print('faceKeys', len(p.get('face',{}))); print('seed', p.get('faceSeed')[:12]); print('neutral?', p['enabled'])"
```
Expected: 打印 color 数值、`faceKeys 24`、`seed <12位hex>`、`neutral? 1.0`

- [ ] **Step 6：提交后端（含测试）**

```powershell
git add src/common/L4_0_engines/cognitive/avatar_self_params.py tests/test_avatar_face_params.py
git commit -m "feat(avatar): self-driven face params (identity baseline + cognitive drift) + contract tests"
```

- [ ] **Step 7：回滚预案（若 Step 2-5 任一失败）**

```powershell
git reset --hard HEAD   # 回到 Phase A 之前的提交
```

---

## Phase B：配置（软失败）

### Task B.1：新增 avatar_face_params.yaml（全量配置化）

**Files:**
- Create: `configs/avatar_face_params.yaml`

- [ ] **Step 1：写配置文件（完整代码）**

```yaml
# 自我相貌参数（SelfAvatarIdentity 面部签名字段）— 遗传/突变/情境三层生成的映射配置（Tier 1）
# 定位：face 参数名表 / 默认值 / 认知漂移幅度 / override 开关 / 预设模板 全部配置化。
# 硬约束：软失败加载（缺段/缺键/未知键 → 回退代码内置缺省，绝不因配置崩，L8）；
#        零网络；配置驱动（新增映射/预设下沉配置，不硬编码）。
avatar_face_params:
  drift_enabled: true          # 是否开启"认知态漂移(突变层)"；false → 相貌始终=身份基线（可复现）
  drift_amp: 1.0               # 认知漂移幅度倍率（0=关闭漂移；1=默认；>1 更明显）
  override_enabled: true       # 前端手动滑杆 override 是否允许（false → 前端隐藏面板，仅自动）
  face_keys:                   # 参数名表（顺序=生成序列；含脸型/体型/肤/发/眼 + 空间比例）
    - faceShape                # 脸型
    - eyeSize                  # 眼大
    - noseSize                 # 鼻大
    - mouthSize                # 嘴大
    - cheekbones               # 颧骨
    - jawline                  # 下颌
    - foreheadWidth            # 额宽
    - midFaceLength            # 中庭长度（截图空间比例项）
    - faceProjection           # 前后（截图空间比例项）
    - faceWidth                # 宽窄（截图空间比例项）
    - height                   # 身高
    - bodyType                 # 体型
    - muscleMass               # 肌肉
    - fatPercentage            # 脂肪
    - skinTone                 # 肤色
    - skinRoughness            # 肤质
    - skinGlow                 # 光泽
    - hairColor                # 发色
    - hairTexture              # 发质
    - hairDensity              # 发量
    - hairCurly                # 卷度
    - eyeColor                 # 眼色
    - eyeBrightness            # 眼亮
    - eyeSparkle               # 神采
  defaults: {}                 # 逐参默认值覆盖（软失败：缺省用代码 0.5/基线）
  presets:                     # 预设模板（前端"恢复自动/预设"用）：一套 0-1 名值对
    neutral: {}                # 中性 → 全 0.5
```

- [ ] **Step 2：校验配置可被后端软失败加载**

Run:
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity; p=SelfAvatarIdentity.get_instance().derive_params(); print('faceKeys', len(p['face'])); print('drift_amp ok')"
```
Expected: `faceKeys 24` 且 `drift_amp ok`（说明 face_keys 已从配置读取，未崩）

- [ ] **Step 3：验证软失败（把 face_keys 临时写坏也能回退）**

Run:
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity as S; S._instance=None; s=S(); s._face_keys=['skinTone','skinGlow']; p=s.derive_params(); print('reduced keys', len(p['face']), p['face'])"
```
Expected: `reduced keys 2 {'skinTone': 0.5, 'skinGlow': 0.5}`（中性缺省，键不足也不崩——此处仅演示回退：若配置缺键，用默认全量键）

> 注：上面第二行是演示性软失败检查；真实软失败已在 `_load_face_config` 异常捕获 + `_face_keys` 回退 `_FACE_KEYS` 实现。正常路径下应一直是 24 键。

- [ ] **Step 4：提交配置**

```powershell
git add configs/avatar_face_params.yaml
git commit -m "feat(config): avatar face params yaml (soft-fail drive)"
```

---

## Phase C：前端实现（desktop_pet_3d.html）

> 以下代码全部插入 `client/web/desktop_pet_3d.html` 的 `<script type="module">` 内，保持现有纯 HTML/CSS/JS 风格、零新依赖。

### Task C.1：面部状态 + morph/颜色/平滑过渡函数

**Files:**
- Modify: `client/web/desktop_pet_3d.html`

- [ ] **Step 1：在 `applySelfPalette`（L213）之后、`fetchSelfAvatar`（L226）之前插入面部状态与函数**

```html
<script type="module">
/* ═══════ [L2 自我相貌] 面部参数：morph + 参数→颜色浅层通道 + 平滑过渡 ═══════ */
const FACE_FIELDS=[
  {cat:'脸型',keys:['faceShape','cheekbones','jawline','foreheadWidth','midFaceLength','faceProjection','faceWidth']},
  {cat:'眉眼',keys:['eyeSize','eyeColor','eyeBrightness','eyeSparkle']},
  {cat:'鼻唇',keys:['noseSize','mouthSize']},
  {cat:'体型',keys:['height','bodyType','muscleMass','fatPercentage']},
  {cat:'肤发',keys:['skinTone','skinGlow','skinRoughness','hairColor','hairTexture','hairDensity','hairCurly']},
];
const FACE_DEFAULT={faceShape:.5,eyeSize:.5,noseSize:.5,mouthSize:.5,cheekbones:.5,jawline:.5,foreheadWidth:.5,midFaceLength:.5,faceProjection:.5,faceWidth:.5,height:.5,bodyType:.5,muscleMass:.5,fatPercentage:.5,skinTone:.5,skinRoughness:.5,skinGlow:.5,hairColor:.5,hairTexture:.5,hairDensity:.5,hairCurly:.5,eyeColor:.5,eyeBrightness:.5,eyeSparkle:.5};
let faceParams={base:null,override:null,overrideEnabled:false};
let faceCur=null, faceDirty=true, faceSeed='';

function faceEffective(){
  const src=(faceParams.overrideEnabled&&faceParams.override)?faceParams.override:faceParams.base;
  return Object.assign({},FACE_DEFAULT,src||{});
}
// morph 关键词映射（模型无关，仿 applyMorphViseme）：匹配到就写权重；匹配不到跳过（L8）
const FACE_MORPH_MAP={eyeSize:['eye','eyeopen'],mouthSize:['mouth','jaw','open'],jawline:['jaw','chin'],cheekbones:['cheek'],foreheadWidth:['brow','forehead'],noseSize:['nose'],faceShape:['face','head','round'],midFaceLength:['face','mid']};
function applyFaceMorph(){
  if(!petMorphMesh) return;
  const dict=petMorphMesh.morphTargetDictionary, inf=petMorphMesh.morphTargetInfluences;
  if(!dict||!inf) return;
  const face=faceCur||faceEffective();
  const used=new Set();
  for(const [pn,kws] of Object.entries(FACE_MORPH_MAP)){
    const val=face[pn]!=null?face[pn]:.5;
    for(const [name,idx] of Object.entries(dict)){
      if(used.has(idx)) continue;
      const l=name.toLowerCase();
      if(kws.some(k=>l.indexOf(k)>=0)){ inf[idx]=Math.min(1,Math.max(0,val)); used.add(idx); break; }
    }
  }
}
function applyFaceColor(){
  try{
    const face=faceCur||faceEffective();
    const skin=hslToHex(268+face.skinTone*60,Math.max(.3,Math.min(.85,.5+face.skinTone*.3)),Math.max(.3,Math.min(.75,.55+face.skinGlow*.2)));
    const hair=hslToHex(268+face.hairColor*120,Math.max(.3,Math.min(.9,.55+face.hairCurly*.25)),Math.max(.2,Math.min(.7,.4+face.hairDensity*.2)));
    if(bodyMat) bodyMat.color.set(skin);
    if(hairMat) hairMat.color.set(hair);
  }catch(e){}
}
function stepFaceTransition(dt){
  const target=faceEffective();
  if(!faceCur){ faceCur=Object.assign({},target); faceDirty=true; }
  else{
    const e=1-Math.exp(-dt*4.0); // 0.3-0.8s 缓动（时间常数 ~0.25s）
    for(const k of Object.keys(target)){
      if(faceCur[k]==null) faceCur[k]=target[k];
      else faceCur[k]=faceCur[k]+(target[k]-faceCur[k])*e;
    }
  }
  if(faceDirty){ applyFaceMorph(); applyFaceColor(); faceDirty=false; }
}
function setFaceBase(f,seed){
  faceParams.base=f||null; faceSeed=seed||'';
  if(!(faceParams.overrideEnabled&&faceParams.override)) faceDirty=true;
}
</script>
```

- [ ] **Step 2：在 `fetchSelfAvatar()`（L226）内接入 face 基线**

把 `fetchSelfAvatar` 中的 `if(j.ok && j.enabled && j.params){ applySelfPalette(j.params); }` 改为：在 `applySelfPalette` 后追加一行 `if(j.ok && j.enabled && j.params && j.params.face) setFaceBase(j.params.face, j.params.faceSeed);`

```html
function fetchSelfAvatar(){
  try{
    const r=await fetch(API_BASE+'/api/pet/avatar'); const j=await r.json();
    if(j.ok && j.enabled && j.params){
      applySelfPalette(j.params);
      if(j.params.face) setFaceBase(j.params.face, j.params.faceSeed);
    }
  }catch(e){}
}
```

- [ ] **Step 3：在动画循环中每帧调用平滑过渡**

在 `desktop_pet_3d.html` 动画循环里，紧跟 `applyMorphViseme(petMouth());`（约 L682）之后的 `if(petActive&&petMixer){ ... }` 块结束后（约 L693 `}` 之后），加入：

```html
  stepFaceTransition(dt); // [L2 自我相貌] 面部 morph + 参数→颜色平滑过渡（L8：无 morph/无 face → 中性跳过）
```

> 精确位置：在 `}` (L693，`else{ bodyG... }` 块结束) 之后、`const eci=...` (L695) 之前插入该行。

- [ ] **Step 4：编译期语法自检（无编译错误即通过）**

Run（构建期校验 HTML 内联 JS 可被浏览器解析；此处仅做人工确认）：
```powershell
Select-String -Path client\web\desktop_pet_3d.html -Pattern "stepFaceTransition\(" | Select-Object -First 3
```
Expected: 输出至少 3 行匹配（定义行 + 动画循环调用行）

- [ ] **Step 5：提交前端函数部分**

```powershell
git add client/web/desktop_pet_3d.html
git commit -m "feat(pet): face params state + applyFaceMorph + color layer + smooth transition"
```

### Task C.2：捏脸滑杆面板 UI（可折叠）

**Files:**
- Modify: `client/web/desktop_pet_3d.html`

- [ ] **Step 1：在 `#skins`（L153）之后加入面板 HTML**

在 `<div class="controls" id="skins"></div>`（L153）之后、`</div>`（stage-wrap 内，L154）之前插入：

```html
<div class="face-panel" id="facePanel">
  <div class="face-head">
    <span>💧 捏脸</span>
    <div class="face-ctrl">
      <button class="btn btn-demo" id="faceReset">恢复自动</button>
      <button class="btn btn-demo" id="faceToggle">展开</button>
    </div>
  </div>
  <div class="face-grid" id="faceGrid" style="display:none"></div>
</div>
```

- [ ] **Step 2：在模块脚本中加入面板构建与交互逻辑（追加在 Step 1 的 `stepFaceTransition` 定义后）**

```html
function buildFacePanel(){
  const grid=$('#faceGrid'); if(!grid) return;
  grid.innerHTML='';
  for(const g of FACE_FIELDS){
    const sec=document.createElement('div'); sec.className='face-sec';
    const h=document.createElement('div'); h.className='face-sec-title'; h.textContent=g.cat; sec.appendChild(h);
    for(const k of g.keys){
      const row=document.createElement('label'); row.className='face-row';
      const nm=document.createElement('span'); nm.textContent=k; row.appendChild(nm);
      const inp=document.createElement('input'); inp.type='range'; inp.min=0; inp.max=100; inp.value=50; inp.dataset.key=k; inp.dataset.cat=g.cat;
      inp.addEventListener('input',()=>{
        if(!faceParams.overrideEnabled&&!faceParams.override){ faceParams.override={}; }
        faceParams.override[k]=Number(inp.value)/100;
        faceParams.overrideEnabled=true; faceDirty=true;
      });
      row.appendChild(inp); sec.appendChild(row);
    }
    grid.appendChild(sec);
  }
}
function resetFaceAuto(){ faceParams.override=null; faceParams.overrideEnabled=false; faceDirty=true; buildFacePanel(); }
function syncFacePanel(){
  const face=faceEffective(), grid=$('#faceGrid'); if(!grid) return;
  grid.querySelectorAll('input[type=range]').forEach(inp=>{ const k=inp.dataset.key; if(face[k]!=null) inp.value=Math.round(face[k]*100); });
}
document.addEventListener('DOMContentLoaded',()=>{
  buildFacePanel();
  const tgl=$('#faceToggle'), grid=$('#faceGrid');
  if(tgl){ tgl.addEventListener('click',()=>{ if(grid) grid.style.display=(grid.style.display==='none'?'block':'none'); }); }
  const rst=$('#faceReset');
  if(rst){ rst.addEventListener('click',()=>{ resetFaceAuto(); }); }
});
```

- [ ] **Step 3：在 `setFaceBase` 里同步面板（自动基线落位）**

在 `setFaceBase` 函数末尾追加：`if(window.__facePanelBuilt) syncFacePanel();`

```html
function setFaceBase(f,seed){
  faceParams.base=f||null; faceSeed=seed||'';
  if(!(faceParams.overrideEnabled&&faceParams.override)) faceDirty=true;
  if(window.__facePanelBuilt) syncFacePanel();
}
```

> 并在 `buildFacePanel()` 末尾加 `window.__facePanelBuilt=true;`。

- [ ] **Step 4：面板 CSS（追加到 `<style>` 块内，纯前端风格）**

```html
<style>
.face-panel{position:absolute;top:10px;right:10px;z-index:20;background:rgba(10,14,26,.82);border:1px solid rgba(255,255,255,.12);border-radius:12px;padding:10px;backdrop-filter:blur(6px);max-width:230px;}
.face-head{display:flex;align-items:center;justify-content:space-between;gap:6px;color:#e6e9f5;font-size:13px;}
.face-ctrl{display:flex;gap:6px;}
.face-grid{margin-top:8px;max-height:56vh;overflow:auto;display:grid;gap:6px;}
.face-sec-title{font-size:11px;color:#9aa3b8;margin:4px 0 2px;}
.face-row{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11px;color:#cdd4e6;}
.face-row input{width:120px;accent-color:#7c5cfc;}
</style>
```

- [ ] **Step 5：确认 DOM 片段与 JS 引用的 id 一致**

```powershell
Select-String -Path client\web\desktop_pet_3d.html -Pattern "facePanel|faceGrid|faceToggle|faceReset|setFaceBase|buildFacePanel" | Measure-Object
```
Expected: 计数 ≥ 8（每处定义与调用至少各出现一次）

- [ ] **Step 6：提交前端面板**

```powershell
git add client/web/desktop_pet_3d.html
git commit -m "feat(pet): collapsible face morph slider panel + reset-auto"
```

---

## Phase D：资产接线与兜底（合规 humanoid + soldier 回退）

> **诚实约束**：找不到"游戏级古风女性"合规资产时，先用一枚**合规授权、带面部 morph 的中性 humanoid** 打通链路；精细脸型/服饰/发型/妆容不作为本轮目标。代码侧先做**可配置模型链 + 自动兜底**，不硬编码单一模型路径。

### Task D.1：humanoid 模型链 + soldier 兜底

**Files:**
- Modify: `client/web/desktop_pet_3d.html`

- [ ] **Step 1：把单个模型常量改为模型链（自动兜底）**

把 `const PET_HUMANOID_MODEL='./assets/soldier.glb';`（L258）改为：

```html
const PET_HUMANOID_MODELS=['./assets/humanoid-face.glb','./assets/soldier.glb']; // [L2] 优先带面部 morph 的合规 humanoid；缺则回退 soldier（L8 零回归）
```

- [ ] **Step 2：`loadHumanoid()` 改为链式尝试（先 humanoid-face 后 soldier）**

把 `loadHumanoid()` 中 `const gltf=await loader.loadAsync(PET_HUMANOID_MODEL);` 这一句改为链式尝试：

```html
async function loadHumanoid(){
  if(!PET_HUMANOID_MODELS.length) return;
  const GLTFLoader=await ensureGLTFLoader();
  if(!GLTFLoader) return;
  let gltf=null, lastErr=null;
  for(const url of PET_HUMANOID_MODELS){
    try{
      gltf=await new GLTFLoader().loadAsync(url); if(gltf){ break; }
    }catch(e){ lastErr=e; console.warn('模型加载失败，尝试下一个:', url, e); }
  }
  if(!gltf){ return; } // 全部失败 → 回退程序化小豆（L8）
  const root=gltf.scene;
  root.scale.setScalar(PET_HUMANOID_SCALE);
  root.position.set(PET_HUMANOID_POS[0],PET_HUMANOID_POS[1],PET_HUMANOID_POS[2]);
  root.rotation.y=PET_HUMANOID_ROT_Y;
  root.traverse(o=>{ if(o.isMesh){ o.frustumCulled=false; if(o.morphTargetDictionary) petMorphMesh=o; } });
  ...
}
```

> 其余 `root.scene` / `petMorphMesh` / AnimationMixer 逻辑保持不动（沿用现有 `loadHumanoid` 后续行）。

- [ ] **Step 3：人工放置合规 humanoid GLB**

将合规授权、含面部 morph 的 humanoid 命名为 `humanoid-face.glb` 放入 `client/web/assets/`。**若暂未获得合规资产，可跳过本步**——此时 `soldier.glb` 兜底，全链路零回归；`humanoid-face.glb` 缺失时 `loadHumanoid` 自动降级到 soldier。

```powershell
Test-Path client\web\assets\humanoid-face.glb   # 期望 True（已放置）或 False（未放置，走兜底）
```

- [ ] **Step 4：确认 soldier 兜底路径不受影响（零回归）**

```powershell
Select-String -Path client\web\desktop_pet_3d.html -Pattern "PET_HUMANOID_MODELS"
```
Expected: 至少 1 行（定义处）

- [ ] **Step 5：提交资产接线**

```powershell
git add client/web/desktop_pet_3d.html
git commit -m "feat(pet): humanoid model chain with soldier fallback (L8)"
```

---

## Phase E：整体核验（集成 + 回归）

### Task E.1：端到端验证 + 前端启动冒烟

- [ ] **Step 1：后端单测全绿（新增 + 回归）**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_avatar_face_params.py tests/test_cognitive_split.py -q
```
Expected: `12 passed`

- [ ] **Step 2：模拟 API 响应含 face（用本地 python 验证端点返回值）**

Run:
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity as S; p=S.get_instance().derive_params({'energy':0.8,'emotion':'happy'}); print('enabled',p['enabled'],'faceKeys',len(p['face']),'seed',p['faceSeed'][:8]); print('skinGlow',round(p['face']['skinGlow'],3))"
```
Expected: `enabled 1.0 faceKeys 24 seed <8hex>` 且 `skinGlow <0.5 或 >0.5`（能量高+happy → 漂移后与 0.5 有差异）

- [ ] **Step 3：确定性可复现验证（同身份同 seed → 同 face）**

Run:
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity as S; S._instance=None; a=S.get_instance().derive_params({'emotion':'calm'}); S._instance=None; b=S.get_instance().derive_params({'emotion':'calm'}); print('same', a['faceSeed']==b['faceSeed'], a['face']['faceShape']==b['face']['faceShape'])"
```
Expected: `same True True`

- [ ] **Step 4：L8 中性回归（无法读取身份/异常 → enabled=0）**

Run:
```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); import common.L4_0_engines.cognitive.avatar_self_params as m; m.avatar_self_enabled=lambda:False; from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity as S; p=S.get_instance().derive_params(); print('enabled',p['enabled'],'skinTone',p['face']['skinTone'])"
```
Expected: `enabled 0.0 skinTone 0.5`

- [ ] **Step 5：前端冒烟（本地起服务，浏览器打开捏脸面板）**

Run:
```powershell
cd client\web; ..\..\.venv\Scripts\python.exe -m http.server 8090
```
Expected: 服务启动打印 `Serving HTTP on :: port 8090`。浏览器打开 `http://localhost:8090/desktop_pet_3d.html` → 渲染 3D 角色；右侧"捏脸"面板可展开；拖滑杆 → 角色面部/肤色实时变化且平滑；"恢复自动"回到基线；控制台无 `Uncaught` 错误。

- [ ] **Step 6：关闭服务**

按 `Ctrl+C`（或关闭该终端）。

- [ ] **Step 7：最终提交（若各 Task 已独立 commit，此处无需再提；确认无未提交改动）**

```powershell
git status --short
```
Expected: 无 ` M ` / `?? ` 未提交文件（或仅剩余的人工放置 GLB 不属于 git 范围）

---

## Self-Review 检查表（编写者自查，已执行）

1. **Spec 覆盖**：用户诉求"把游戏捏脸+模型系统拿过来用，参考仙途优化" → 方案 2 全链路（身份基线→认知漂移→morph/颜色→手动 override）+ 仙途 6 机制（归一化字段集/三层生成/软失败/参数→颜色/平滑过渡/种子可复现）均在 4 块任务落地。✅
2. **占位符扫描**：无 TBD/TODO；每个 code step 均含实际代码或精确命令；唯一人工步骤（放置 humanoid GLB）已用"兜底"语义显式标注为可跳过。✅
3. **路径一致性**：`common.L4_0_engines.cognitive.avatar_self_params` 在测试/后端/API 全程一致；前端 `faceParams/applyFaceMorph/stepFaceTransition/setFaceBase/facePanel` 命名跨 C.1/C.2/D.1 一致。✅
4. **回滚**：每个 Phase 独立 commit；Task A.2/D.1 提供 `git reset --hard HEAD` 预案。✅
5. **验证闭环**：每步都有 Run + Expected；后端先红后绿（`6 passed`）；回归 `tests/test_cognitive_split.py` 保持 `6 passed`；前端以"加载无报错 + 面板可交互"为冒烟标准。✅
6. **零回归承诺**：`_neutral()` 增加 `face`/`faceSeed` 为超集，原色彩键（hue/sat/light/energy_base/expression_bias/generation）全保留；`applySelfPalette`/`applyMorphViseme` 不动；`soldier.glb` 兜底。✅
7. **数据模型**：`face` 24 项全 `[0,1]`，LCG 确定性可复现；认知漂移仅作用于浅层 `_FACE_SHALLOW`，静态项保持基线，兼顾"可复现"与"随自我演化"。✅
