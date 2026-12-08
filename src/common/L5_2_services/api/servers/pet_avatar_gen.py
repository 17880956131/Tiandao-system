# -*- coding: utf-8 -*-
"""桌宠形象高清生成工具 — [P453] 高清化（生成解码器 → 真实清晰形象帧）

背景：
  可微画笔(diff_brush)训练到收敛仍是笔触画（高斯平滑核+低清目标的表示容量天花板），
  到不了照片级真实。本模块提供生成解码器路径：pet_idle → encode → latent → decode
  → 高清(256²/512²)真实纹理重建，产出清晰逼近桌宠形象的形象帧。

定位：服务端推理工具（非训练组件，不可训练），供 /api/pet/image 使用。
设计约束（P145）：不建训练模块/训练器；权重走 data/checkpoints；
L8：权重缺失 → 逐级降级（512→256→笔触），调用方兜底。
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger("PetAvatarGen")

_LATENT = 128
_SIZES = (512, 256)  # 生成分辨率优先级（512 高清优先，降级 256）


class HDGen(nn.Module):
    """高清桌宠形象生成解码器（latent→真实纹理），支持 256²/512²。

    结构：enc 逐级下采样到 16²(64 通道) → latent(128) → dec 逐级上采样回 size。
    size=256 用 4 级、size=512 用 5 级（每级 ×2 空间）。
    """
    def __init__(self, size: int = 512, latent: int = _LATENT):
        super().__init__()
        self.size = size
        n = int(round(math.log2(size // 16)))  # 下/上采样级数
        enc = [
            nn.Conv2d(3, 16, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
        ]
        for _ in range(n - 3):
            enc += [nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU()]
        self.enc = nn.Sequential(*enc)          # → 16² ×64
        self.enc_fc = nn.Sequential(
            nn.Linear(64 * 16 * 16, latent), nn.Tanh(),
        )
        self.dec_fc = nn.Sequential(
            nn.Linear(latent, 64 * 16 * 16), nn.ReLU(),
        )
        dec = []
        for _ in range(n - 3):
            dec += [nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU()]
        dec += [
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid(),
        ]
        self.dec = nn.Sequential(*dec)          # 16² → size²

    def encode(self, x):
        return self.enc_fc(self.enc(x).flatten(1))

    def decode(self, z):
        return self.dec(self.dec_fc(z).view(-1, 64, 16, 16))


def _root() -> str:
    """项目根（本文件位于 src/common/L5_2_services/api/servers/，上溯 6 层）。"""
    return os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))))


def _weight_path(size: int) -> str:
    """指定分辨率对应的解码器权重路径。"""
    fname = ("pet_avatar_hd_dec_512.pt" if size == 512
             else "pet_avatar_hd_dec.pt")
    return os.path.join(_root(), "data", "checkpoints", fname)


def _identity_latent_bias() -> Optional[list]:
    """[P745] 方案3：faceSeed 派生确定性 latent 向量（128 维——同身份同向量/不同身份不同向量）。

    注入源：SelfAvatarIdentity.to_dict()['faceSeed']（身份哈希）→ LCG 伪随机 128 维偏移；
    幅度 identity_latent_amp 配置化（avatar_self_params.yaml——默认 0.3）；
    无身份（faceSeed 空）/异常 → None（不注入——L8 降级链保持）。
    """
    try:
        from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity
        d = SelfAvatarIdentity.get_instance().to_dict()
        seed = str(d.get("faceSeed") or "")
        if not seed:
            return None
        amp = float(SelfAvatarIdentity.get_instance()._cfg.get("identity_latent_amp", 0.3) or 0.3)
        rnd = int(hashlib.sha1(("hd:" + seed).encode("utf-8")).hexdigest()[:8], 16)
        vec = []
        for _ in range(_LATENT):
            rnd = (rnd * 1103515245 + 12345) % (2 ** 31)
            vec.append(((rnd % 1000) / 999.0 - 0.5) * 2.0 * amp)
        return vec
    except Exception as _e:  # noqa: BLE001 — L8 注入失败不注入（降级链保持）
        logger.debug("[P745] 身份 latent 派生失败(跳过注入): %s", str(_e)[:80])
        return None


def _identity_latent_enabled() -> bool:
    try:
        from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity
        return bool(SelfAvatarIdentity.get_instance()._cfg.get("identity_latent_inject", True))
    except Exception:  # noqa: BLE001 — L8
        return True


def render_pet_avatar_hd() -> Optional[object]:
    """用生成解码器重建桌宠形象 → PIL Image（优先 512²，降级 256²）。
    权重全缺失/失败 → None（调用方降级笔触）。
    [P745] 方案3：identity_latent_inject 开启且 faceSeed 非空时——encode 后注入身份
    latent 偏移（不同身份→不同高清形象；固定输入注入前后输出变化）；关闭/无身份→原路径。
    """
    try:
        import numpy as np
        from PIL import Image
        pet = os.path.join(_root(), "client", "desktop-pet", "assets",
                           "pet_idle.png")
        im = Image.open(pet).convert("RGB")
        for size in _SIZES:
            w = _weight_path(size)
            if not os.path.exists(w):
                continue
            model = HDGen(size, _LATENT)
            model.load_state_dict(
                torch.load(w, map_location="cpu", weights_only=True))
            model.eval()
            cur = im.resize((size, size), Image.LANCZOS)
            arr = np.asarray(cur).astype("float32") / 255.0
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                z = model.encode(x)
                _bias = _identity_latent_bias() if _identity_latent_enabled() else None
                if _bias is not None:
                    z = z + torch.tensor(_bias, dtype=z.dtype).unsqueeze(0)
                    logger.info("[P745] HDGen 注入身份 latent（faceSeed 派生——128 维偏移）")
                rec = model.decode(z)[0].permute(1, 2, 0).numpy()
            out = (rec.clip(0, 1) * 255).astype("uint8")
            logger.info("桌宠形象高清生成: %dx%d", size, size)
            return Image.fromarray(out, "RGB")
        return None
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("高清形象生成失败（降级笔触）: %s", str(e)[:120])
        return None


# 皮肤配色（对齐 client/web/desktop_pet_3d.html 的 SKINS，取 body1 主色）
_SKIN_TINT = {
    "星光": (124, 92, 252),    # 紫 #7c5cfc
    "樱花": (244, 114, 182),   # 粉 #f472b6
    "赛博": (34, 211, 238),    # 青蓝 #22d3ee
    "极光": (52, 211, 153),    # 绿 #34d399
}

# mood 配色（对齐 pet_expression 白名单 mood）
_MOOD_TINT = {
    "happy": (255, 180, 180),
    "calm": (150, 200, 230),
    "serious": (120, 130, 200),
    "curious": (150, 210, 170),
    "sleepy": (140, 160, 200),
    "laugh": (255, 210, 150),
}


def _tint_rgb(img, tint: tuple, weight: float = 0.35):
    """主色调加权叠加（皮肤 body1 / mood）。"""
    import numpy as np
    from PIL import Image
    a = np.asarray(img).astype("float32")
    for i in range(3):
        a[..., i] = a[..., i] * (1 - weight) + tint[i] * weight
    return Image.fromarray(a.clip(0, 255).astype("uint8"), "RGB")


def render_pet_avatar(skin_id: str = "星光", mood: str = "calm"):
    """生成**透明背景**高清桌宠形象帧（HDGen 512 重建 + 透明蒙版 + 皮肤 + mood）。

    对齐桌宠形象工程实际用法：前端形象源为透明背景 PNG（可叠 CSS 动画），
    皮肤按 SKINS 切换配色。权重缺失 → None（调用方降级笔触）。
    """
    import numpy as np
    from PIL import Image
    try:
        img = render_pet_avatar_hd()  # (RGB, 512²) 高清重建
        if img is None:
            return None
        # 透明蒙版：pet_idle_transparent.png 的 alpha（保留原始抠图精度）
        pet = os.path.join(_root(), "client", "desktop-pet", "assets",
                           "pet_idle_transparent.png")
        alpha = np.asarray(Image.open(pet).convert("RGBA"))[..., 3]
        alpha = np.asarray(Image.fromarray(alpha).resize(
            img.size, Image.LANCZOS)).astype("float32")  # 0-255，与 RGB 一致
        # 皮肤配色（body1 叠加）→ mood 配色
        sk = _SKIN_TINT.get(skin_id)
        if sk:
            img = _tint_rgb(img, sk, 0.35)
        mo = _MOOD_TINT.get(mood)
        if mo:
            img = _tint_rgb(img, mo, 0.30)
        # 合成 RGBA（透明背景）
        arr = np.asarray(img).astype("float32")
        rgba = np.dstack([arr, alpha[..., None]])
        return Image.fromarray(rgba.clip(0, 255).astype("uint8"), "RGBA")
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("透明高清形象生成失败: %s", str(e)[:120])
        return None


__all__ = ["HDGen", "render_pet_avatar_hd", "render_pet_avatar",
           "_SKIN_TINT"]


# ═════════ 液态神经形象（C2：认知/液态状态调制 latent → 逐像素重建） ═════════
# 形象像素 = 神经状态函数：液态神经状态(attention/energy/entropy/eci)
# 沿 latent 各维度轴调制 base latent，解码器逐像素重建形象。
# 小幅度防形象崩坏；中性 0.5 时≈原形象。
_LIQUID_AMP = 5.0      # 液态调制幅度（相对段内均值；5.0 可见清晰变化且不崩坏）
_LIQ_AXIS = ("attention", "energy", "entropy", "eci")


def _liquid_latent(base: torch.Tensor, cognition: Optional[dict]) -> torch.Tensor:
    """液态神经调制 latent：认知状态沿各维度轴平移对应 latent 段。

    base: (latent,) 固定形象编码；cognition {energy,attention,entropy,eci} 各 0-1。
    每认知维度独占 latent 一段（128/4=32 维），(c-0.5)·amp·段均值 平移 →
    解码出的形象沿该认知轴连续变化；0.5 中性≈原形象。
    """
    z = base.clone()
    if not cognition:
        return z
    seg = max(1, base.numel() // len(_LIQ_AXIS))
    for i, k in enumerate(_LIQ_AXIS):
        c = cognition.get(k)
        if not isinstance(c, (int, float)):
            continue
        c = max(0.0, min(1.0, float(c)))
        s = slice(i * seg, min((i + 1) * seg, base.numel()))
        seg_mean = float(z[s].abs().mean())
        z[s] = z[s] + (c - 0.5) * _LIQUID_AMP * seg_mean
    return z


def render_pet_avatar_liquid(skin_id: str = "星光", mood: str = "calm",
                             cognition: Optional[dict] = None):
    """液态神经形象帧：认知状态调制 latent → 解码器逐像素重建（形象=神经状态函数）。

    与 render_pet_avatar 同蒙版/皮肤/mood 合成，但 latent 由液态神经状态实时生成
    （非固定 encode(pet_idle)），形象像素随认知一块块动态变化。
    权重缺失 → None（调用方降级）。
    """
    import numpy as np
    from PIL import Image
    try:
        pet = os.path.join(_root(), "client", "desktop-pet", "assets",
                           "pet_idle.png")
        im = Image.open(pet).convert("RGB")
        w = _weight_path(512)
        if not os.path.exists(w):
            return None
        model = HDGen(512, _LATENT)
        model.load_state_dict(torch.load(w, map_location="cpu",
                                         weights_only=True))
        model.eval()
        cur = im.resize((512, 512), Image.LANCZOS)
        arr = np.asarray(cur).astype("float32") / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            base = model.encode(x)[0]            # (128,)
            z = _liquid_latent(base, cognition)  # 液态神经调制
            rec = model.decode(z.unsqueeze(0))[0].permute(1, 2, 0).numpy()
        img = Image.fromarray((rec.clip(0, 1) * 255).astype("uint8"), "RGB")
        # 透明蒙版 + 皮肤 + mood（对齐 render_pet_avatar）
        pet_t = os.path.join(_root(), "client", "desktop-pet", "assets",
                             "pet_idle_transparent.png")
        alpha = np.asarray(Image.open(pet_t).convert("RGBA"))[..., 3]
        alpha = np.asarray(Image.fromarray(alpha).resize(
            img.size, Image.LANCZOS)).astype("float32")  # 0-255 与 RGB 一致
        sk = _SKIN_TINT.get(skin_id)
        if sk:
            img = _tint_rgb(img, sk, 0.35)
        mo = _MOOD_TINT.get(mood)
        if mo:
            img = _tint_rgb(img, mo, 0.30)
        a = np.asarray(img).astype("float32")
        rgba = np.dstack([a, alpha[..., None]])
        return Image.fromarray(rgba.clip(0, 255).astype("uint8"), "RGBA")
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("液态神经形象生成失败: %s", str(e)[:120])
        return None


def _load_self_adapter():
    """加载 self-latent → HDGen latent 对齐 adapter（P460 阶段四）；无权重 → None（L8 用原始 self-latent）。"""
    try:
        import torch.nn as nn
        path = os.path.join(_root(), "data", "checkpoints", "pet_self_adapter.pt")
        if not os.path.exists(path):
            return None
        adapter = nn.Sequential(nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 128))
        adapter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        adapter.eval()
        return adapter
    except Exception:  # noqa: BLE001 — L8
        return None


def render_pet_avatar_self(skin_id: str = "星光", mood: str = "calm",
                           cognition: Optional[dict] = None,
                           expression: Optional[dict] = None):
    """自我 latent → HDGen 解码（P460/HDGen 对接 · 阶段三+四）。

    形象像素 = 全脑自我 latent 的函数：SelfLatentAssembler.assemble(身份⊕认知⊕表情⊕状态)
    → [阶段四 adapter 对齐] → HDGen.decode → 512² 形象帧。权重缺失 → None（调用方降级）。
    阶段四 adapter 把 self-latent 对齐到 HDGen 自编码 latent 空间，使中性=pet_idle、非中性平滑演化。
    """
    import numpy as np
    from PIL import Image
    try:
        w = _weight_path(512)
        if not os.path.exists(w):
            return None
        model = HDGen(512, _LATENT)
        model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
        model.eval()
        from common.L4_0_engines.cognitive.self_latent import SelfLatentAssembler
        z = SelfLatentAssembler.get_instance().assemble(cognition, expression)  # (128,)
        z = torch.from_numpy(z).unsqueeze(0)  # (1,128)
        adapter = _load_self_adapter()
        if adapter is not None:
            z = adapter(z)  # 阶段四：self-latent → HDGen latent 对齐（中性=pet_idle）
        with torch.no_grad():
            rec = model.decode(z)[0].permute(1, 2, 0).numpy()
        img = Image.fromarray((rec.clip(0, 1) * 255).astype("uint8"), "RGB")
        # 透明蒙版 + 皮肤 + mood（对齐 render_pet_avatar）
        pet_t = os.path.join(_root(), "client", "desktop-pet", "assets",
                             "pet_idle_transparent.png")
        alpha = np.asarray(Image.open(pet_t).convert("RGBA"))[..., 3]
        alpha = np.asarray(Image.fromarray(alpha).resize(
            img.size, Image.LANCZOS)).astype("float32")
        sk = _SKIN_TINT.get(skin_id)
        if sk:
            img = _tint_rgb(img, sk, 0.35)
        mo = _MOOD_TINT.get(mood)
        if mo:
            img = _tint_rgb(img, mo, 0.30)
        a = np.asarray(img).astype("float32")
        rgba = np.dstack([a, alpha[..., None]])
        return Image.fromarray(rgba.clip(0, 255).astype("uint8"), "RGBA")
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("自我 latent 形象生成失败: %s", str(e)[:120])
        return None
