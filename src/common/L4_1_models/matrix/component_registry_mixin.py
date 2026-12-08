# -*- coding: utf-8 -*-
"""ComponentRegistryMixin — 组件注册与权重分离管理

从 CognitiveMatrixCore 拆分（2026-09-18），负责：
- register_encoder / register_decoder / register_component：组件注册
- get_encoder / get_decoder / get_component：组件查询
- list_components：组件列表
- load_components_from_registry：从全局注册表批量加载组件
- _try_load_separated_weights / save_separated_weights / save_all_separated_weights：分离权重管理

依赖主类持有：_encoders / _decoders / _components / _separation_manager /
add_module() / entity_dim
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger("CognitiveMatrixCore.ComponentRegistry")


# =============================================================================
# [P902] 组件权重 mmap 落盘（A 方案）—— 配置驱动加载辅助（模块级函数，非独立模块）
# 设计：docs/validation/P902_组件权重mmap落盘A方案设计专项.md
# enabled=false 时全部退化为原 torch.load(weights_only=False)，零回归（逐字节等价）。
# A 档(transient): torch.load(mmap=True,weights_only=True) → load_state_dict copy 进参数
# B 档(direct_param): mmap 张量直挂 param.data（不 copy），标记 _p902_mmap_view
# =============================================================================

def _p902_get_cfg() -> dict:
    """读取 weight_mmap 配置（P372 第二层，路由名 weight_mmap）。
    任何异常一律返回 disabled 字典 → 调用方走原路径，零回归。"""
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        raw = load_yaml_config("weight_mmap", required=False) or {}
        cfg = raw.get("weight_mmap", raw) if isinstance(raw, dict) else {}
        return {
            "enabled": bool(cfg.get("enabled", False)),
            "mode": str(cfg.get("mode", "transient")),
            "min_size_mb": float(cfg.get("min_size_mb", 50)),
            "mmap_load": bool(cfg.get("mmap_load", True)),
            "exclude_components": set(cfg.get("exclude_components") or []),
            "include_components": set(cfg.get("include_components") or []),
            "training_materialize": bool(cfg.get("training_materialize", True)),
        }
    except Exception as e:
        logger.warning("_p902_get_cfg 执行失败: %s", e)
        return {"enabled": False, "mode": "transient", "min_size_mb": 50.0,
                "mmap_load": True, "exclude_components": set(),
                "include_components": set(), "training_materialize": True}


def _p902_should_mmap(cfg: dict, name: str, path: str) -> bool:
    """判定该权重文件是否走 mmap：开关/大小门槛/排除名单/包含名单/文件存在。"""
    if not cfg.get("enabled") or not cfg.get("mmap_load", True):
        return False
    if name in cfg.get("exclude_components", set()):
        return False
    inc = cfg.get("include_components", set())
    if inc and name not in inc:
        return False
    import os as _os
    try:
        if not _os.path.exists(path):
            return False
        if _os.path.getsize(path) / 1048576.0 < cfg.get("min_size_mb", 50.0):
            return False
    except Exception as e:
        logger.warning("_p902_should_mmap 执行失败: %s", e)
        return False
    return True


def _p902_attach_direct(comp, sd: dict) -> int:
    """[P902 B 档] 把 sd 中的 mmap 张量直挂为组件参数（param.data = t，引用不 copy）。
    命中的 Parameter 标记 _p902_mmap_view 供训练物化/退还；未命中键忽略。"""
    own = dict(comp.named_parameters())
    own.update(dict(comp.named_buffers()))
    attached = 0
    for k, v in sd.items():
        if k not in own or not isinstance(v, torch.Tensor):
            continue
        tgt = own[k]
        if isinstance(tgt, nn.Parameter):
            tgt.data = v.detach()
            tgt._p902_mmap_view = v.detach()  # noqa: SLF001 — P902 运行期标记
            attached += 1
        else:
            tgt.data = v.detach()
    return attached


def p902_materialize_for_training(model) -> int:
    """[P902] 训练 tick 前：B 档直挂的 mmap 参数物化为可训练副本。
    p.data = p.data.detach().clone().requires_grad_()（CoW 私有页写脏 → 全驻留，与现状一致）。
    返回物化参数数；无标记参数时返回 0（零开销）。"""
    n = 0
    for p in model.parameters():
        if hasattr(p, "_p902_mmap_view"):
            p.data = p.data.detach().clone().requires_grad_()
            n += 1
    return n


def p902_dematerialize_after_training(model) -> int:
    """[P902] 训练后（对齐 P899 释放点）：冷路径参数退回 mmap 映射视图。
    p.data = p._p902_mmap_view；requires_grad 关闭。返回退还参数数。"""
    n = 0
    for p in model.parameters():
        if hasattr(p, "_p902_mmap_view"):
            p.data = p._p902_mmap_view
            p.requires_grad_(False)
            n += 1
    return n


class ComponentRegistryMixin:
    """组件注册与权重分离 Mixin

    用法：主类继承本 Mixin，即可获得编码器/解码器/组件注册 + 分离权重管理能力。
    依赖主类持有 _encoders / _decoders / _components 等实例属性。
    """

    def register_encoder(self, name: str, encoder: Any,
                         modality: str = 'text') -> None:
        if not hasattr(self, '_encoders'):
            self._encoders = {}
        self._encoders[name] = {'obj': encoder, 'modality': modality}
        if isinstance(encoder, nn.Module):
            self.add_module(f"encoder_{name}", encoder)
        logger.debug("编码器注册: %s (%s)", name, modality)

    def register_decoder(self, name: str, decoder: Any,
                         output_type: str = 'text') -> None:
        if not hasattr(self, '_decoders'):
            self._decoders = {}
        self._decoders[name] = {'obj': decoder, 'type': output_type}
        if isinstance(decoder, nn.Module):
            self.add_module(f"decoder_{name}", decoder)
        logger.debug("解码器注册: %s (%s)", name, output_type)

    def register_component(self, name: str, component: Any,
                           category: str = 'auxiliary') -> None:
        if not hasattr(self, '_components'):
            self._components = {}
        self._components[name] = {'obj': component, 'category': category}
        if isinstance(component, nn.Module):
            self.add_module(f"comp_{name}", component)
        logger.debug("组件注册: %s (%s)", name, category)

    def get_encoder(self, name: str) -> Optional[Any]:
        if not hasattr(self, '_encoders'):
            return None
        entry = self._encoders.get(name)
        return entry['obj'] if entry else None

    def get_decoder(self, name: str) -> Optional[Any]:
        if not hasattr(self, '_decoders'):
            return None
        entry = self._decoders.get(name)
        return entry['obj'] if entry else None

    def get_component(self, name: str) -> Optional[Any]:
        if not hasattr(self, '_components'):
            return None
        entry = self._components.get(name)
        return entry['obj'] if entry else None

    def list_components(self) -> Dict[str, List[str]]:
        encoders = getattr(self, '_encoders', {}).keys()
        decoders = getattr(self, '_decoders', {}).keys()
        components = getattr(self, '_components', {}).keys()
        return {
            'encoders': list(encoders),
            'decoders': list(decoders),
            'components': list(components),
        }

    def _p902_load_component_weights(self, weight_path: str, comp: Any, name: str) -> None:
        """[P902] 配置驱动权重加载（A/B 双档）。

        enabled=false / 文件<min_size_mb / 组件被排除 → 原 torch.load(weights_only=False)
        （与改动前逐字节等价，零回归）。
        enabled=true：
          transient(A档)：torch.load(mmap=True, weights_only=True) → load_state_dict copy 进参数；
          direct_param(B档)：mmap 张量直挂 param.data（_p902_attach_direct）。
        mmap 不兼容（含 pickle 非张量对象）自动降级原 weights_only=False 路径。
        """
        from common.L5_0_core.path_canon import path_canon
        p = path_canon.canonicalize(weight_path)  # P382
        cfg = _p902_get_cfg()
        if not _p902_should_mmap(cfg, name, p):
            # 原路径（零回归）
            ckpt = torch.load(p, map_location='cpu', weights_only=False)
            sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
            comp.load_state_dict(sd, strict=False)
            return
        mode = cfg.get("mode", "transient")
        try:
            ckpt = torch.load(p, map_location='cpu', mmap=True, weights_only=True)
            sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
            if mode == "direct_param":
                n = _p902_attach_direct(comp, sd)
                logger.info("[P902] B档(mmap直挂) %s: %d 参数直挂", name, n)
            else:
                comp.load_state_dict(sd, strict=False)
                logger.info("[P902] A档(mmap加载copy) %s", name)
        except Exception as e:
            logger.debug("[P902] mmap 失败降级原路径 [%s]: %s", name, e)
            ckpt = torch.load(p, map_location='cpu', weights_only=False)
            sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
            comp.load_state_dict(sd, strict=False)

    def load_components_from_registry(self, registry=None):
        if registry is None:
            try:
                from whole_brain.assembler.registry import get_component_registry
                registry = get_component_registry()
            except Exception as e:
                logger.warning("组件注册表不可用: %s", e)
                return

        # [P895-c] 感知/推理侧装配白名单：dynamic_activation.perception_component_whitelist
        # 空/未设置=全量装配（零回归）；设置后只装配名单内组件（对齐 P363/P148 训练侧白名单模式）。
        # 用途：感知/推理侧编解码器与组件装配裁剪（251→95），降启动峰值内存。
        whitelist = None
        try:
            _dyn = registry.get_dynamic_activation_config()
            _wl = _dyn.get('perception_component_whitelist') if _dyn else None
            if _wl:
                whitelist = set(_wl)
        except Exception as e:
            logger.debug("感知白名单读取失败（回退全量）: %s", e)

        import os

        all_comps = registry.list_all()
        # [P1001] 资源档位：minimal 档把白名单再收缩到核心编解码器（原只有静态白名单）
        _tier: dict = {}
        _policy = "p895_full"
        try:
            from common.L5_0_core.memory_governance import resolve_assembly_tier
            _tier = resolve_assembly_tier()
            _policy = _tier.get("whitelist_policy", "p895_full")
        except Exception as e:  # noqa: BLE001
            logger.debug("[P1001] 档位读取失败（回退 P895 白名单）: %s", e)
        if _policy == "none":
            logger.warning("[P1001] scope=none → 跳过感知组件装配")
            return
        if _policy == "core_encoders_only":
            _base = whitelist if whitelist is not None else set(all_comps.keys())
            # [P1-4] minimal 档显式额外保留名单（配置 whitelist_policy.minimal_extra），
            # 避免 vision_encoder 等必需链因名称不含 encoder/decoder 被误裁。
            _extra = set()
            try:
                from common.L5_0_core.memory_governance import get_minimal_extra
                _extra = set(get_minimal_extra())
            except Exception as _e:  # noqa: BLE001
                logger.debug("[P1-4] minimal_extra 读取失败（不额外保留）: %s", _e)
            whitelist = {n for n in _base
                         if "encoder" in n.lower() or "decoder" in n.lower()} | _extra
            logger.info(
                "[P1001] 资源档位 %s → 白名单收缩至核心编解码器 %d 项（extra=%d）",
                _tier.get("tier"), len(whitelist), len(_extra))
        for name, info in all_comps.items():
            if not info.enabled:
                continue
            if getattr(info, 'declaration_only', False):
                continue
            if whitelist is not None and name not in whitelist:
                continue

            try:
                comp = registry.create_instance(name)
                if comp is None:
                    continue

                if hasattr(comp, 'lm_forward') or hasattr(comp, 'forward'):
                    if info.role == 'encoder' or info.modality == 'language':
                        self.register_encoder(name, comp, info.modality or 'text')
                        # 修复: language 模态编码器额外注册 'text' 别名
                        # 原因: encode() 默认 encoder_name='text'，但注册键是组件名
                        if info.modality in ('language', 'text') and 'text' not in getattr(self, '_encoders', {}):
                            self.register_encoder('text', comp, info.modality or 'text')
                    elif info.role == 'decoder':
                        self.register_decoder(name, comp, info.modality or 'text')
                        # 同理: language 模态解码器注册 'text' 别名
                        if info.modality in ('language', 'text') and 'text' not in getattr(self, '_decoders', {}):
                            self.register_decoder('text', comp, info.modality or 'text')
                    else:
                        self.register_component(name, comp, info.role or 'auxiliary')

                    weight_path = info.default_config.get('weight_path', None)
                    if weight_path and os.path.exists(weight_path):
                        # [P902] 配置驱动 mmap 加载（enabled=false 时逐字节等价原 torch.load）
                        try:
                            self._p902_load_component_weights(weight_path, comp, name)
                            logger.info("组件权重已加载: %s -> %s", name, weight_path)
                        except Exception as e:
                            logger.debug("组件权重加载失败 [%s]: %s", name, e)
                    else:
                        self._try_load_separated_weights(name)

            except Exception as e:
                logger.debug("组件加载失败 [%s]: %s", name, e)

        logger.info("从注册表加载完成: %d 编码器, %d 解码器, %d 组件",
                     len(getattr(self, '_encoders', {})),
                     len(getattr(self, '_decoders', {})),
                     len(getattr(self, '_components', {})))

    def _try_load_separated_weights(self, component_name: str) -> bool:
        if self._separation_manager is not None:
            return self._separation_manager.load_component_weights(component_name)

        import os
        sep_dir = os.path.join('data', 'weights', 'separated', component_name)
        weight_path = os.path.join(sep_dir, 'weights.pt')
        if not os.path.exists(weight_path):
            return False
        try:
            comp = self.get_encoder(component_name) or \
                   self.get_decoder(component_name) or \
                   self.get_component(component_name)
            if comp is None:
                return False
            # [P902] 分离权重同样走配置驱动 mmap（enabled=false 时等价原 torch.load）
            self._p902_load_component_weights(weight_path, comp, component_name)
            logger.info("分离权重已加载: %s", component_name)
            return True
        except Exception as e:
            logger.debug("分离权重加载失败 [%s]: %s", component_name, e)
            return False

    def save_separated_weights(self, component_name: str, metadata: dict = None) -> bool:
        comp = self.get_encoder(component_name) or \
               self.get_decoder(component_name) or \
               self.get_component(component_name)
        if comp is None:
            return False

        if self._separation_manager is not None:
            return self._separation_manager.save_component_weights(component_name, comp, metadata)

        import os, json
        sep_dir = os.path.join('data', 'weights', 'separated', component_name)
        os.makedirs(sep_dir, exist_ok=True)
        try:
            sd = comp.state_dict()
            weight_path = os.path.join(sep_dir, 'weights.pt')
            torch.save(sd, weight_path)
            if metadata:
                meta_path = os.path.join(sep_dir, 'metadata.json')
                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)
            logger.info("分离权重已保存: %s", component_name)
            return True
        except Exception as e:
            logger.error("分离权重保存失败 [%s]: %s", component_name, e)
            return False

    def save_all_separated_weights(self) -> int:
        if self._separation_manager is not None:
            return self._separation_manager.save_all_weights()

        saved_count = 0
        for name in list(getattr(self, '_encoders', {}).keys()):
            if self.save_separated_weights(name):
                saved_count += 1
        for name in list(getattr(self, '_decoders', {}).keys()):
            if self.save_separated_weights(name):
                saved_count += 1
        for name in list(getattr(self, '_components', {}).keys()):
            if self.save_separated_weights(name):
                saved_count += 1
        logger.info("已保存 %d 个组件的分离权重", saved_count)
        return saved_count
