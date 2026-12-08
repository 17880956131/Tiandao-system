# -*- coding: utf-8 -*-
"""
分层色块叠合形状识别 — 马里奥实例演示

提取自 extended.py。
"""
from __future__ import annotations

import numpy as np

from common.L4_0_engines.vision.shape_aggregation.models import LayerBlock, LayerType
from common.L4_0_engines.vision.shape_aggregation.extended import LayerBasedShapeRecognizer
from common.L4_0_engines.vision.shape_aggregation._matcher import HuTemplateMatcher


def demo_mario_shape_recognition():
    print("=" * 66)
    print("分层色块叠合形状识别 — 马里奥实例演示")
    print("=" * 66)

    np.random.seed(42)
    img_h, img_w = 256, 256


    # ── 背景层: 蓝天 + 白云 ──
    bg_blocks = []
    for gy in range(8):
        for gx in range(8):
            if gy < 3:  # 天空
                r, g, b = 135 + np.random.randint(-10, 10), 206, 235
            else:  # 地面
                r, g, b = 139 + np.random.randint(-10, 10), 90, 43
            x1, y1 = gx * 32, gy * 32
            bg_blocks.append(LayerBlock(
                corners=((x1, y1), (x1+32, y1), (x1+32, y1+32), (x1, y1+32)),
                color=(r, g, b), layer_type=LayerType.BACKGROUND,
                block_id=f"bg_{gy}_{gx}", z_index=0,
            ))

    # ── 前景层: 马里奥 ──
    # 红色帽子块
    hat_blocks = []
    for gy in range(2):
        for gx in range(3):
            x, y = 96 + gx * 32, 32 + gy * 20
            hat_blocks.append(LayerBlock(
                corners=((x, y), (x+32, y), (x+32, y+20), (x, y+20)),
                color=(220, 30, 30), layer_type=LayerType.FOREGROUND,
                block_id=f"hat_{gy}_{gx}", z_index=1,
            ))
    # 肤色脸块
    face_blocks = []
    for gy in range(3):
        for gx in range(3):
            x, y = 96 + gx * 32, 72 + gy * 20
            r = 255 if (gx == 1 and gy == 1) else 250
            face_blocks.append(LayerBlock(
                corners=((x, y), (x+32, y), (x+32, y+20), (x, y+20)),
                color=(r, 200, 150), layer_type=LayerType.FOREGROUND,
                block_id=f"face_{gy}_{gx}", z_index=1,
            ))
    # 蓝色背带裤
    body_blocks = []
    for gy in range(3):
        for gx in range(4):
            x, y = 80 + gx * 32, 132 + gy * 25
            body_blocks.append(LayerBlock(
                corners=((x, y), (x+32, y), (x+32, y+25), (x, y+25)),
                color=(30, 30, 200), layer_type=LayerType.FOREGROUND,
                block_id=f"body_{gy}_{gx}", z_index=1,
            ))
    # 棕色鞋子
    shoe_blocks = []
    for gx in range(2):
        x, y = 90 + gx * 48, 210
        shoe_blocks.append(LayerBlock(
            corners=((x, y), (x+40, y), (x+40, y+18), (x, y+18)),
            color=(100, 60, 20), layer_type=LayerType.FOREGROUND,
            block_id=f"shoe_{gx}", z_index=1,
        ))

    mario_blocks = hat_blocks + face_blocks + body_blocks + shoe_blocks

    # ── 道具层: 砖块 + 金币 ──
    prop_blocks = []
    # 砖块
    for i in range(4):
        x = 160 + i * 24
        y = 180 + (i % 2) * 16
        prop_blocks.append(LayerBlock(
            corners=((x, y), (x+24, y), (x+24, y+16), (x, y+16)),
            color=(160, 80, 20), layer_type=LayerType.MIDDLE,
            block_id=f"brick_{i}", z_index=2,
        ))
    # 金币
    prop_blocks.append(LayerBlock(
        corners=((180, 60), (200, 60), (200, 80), (180, 80)),
        color=(255, 215, 0), layer_type=LayerType.MIDDLE,
        block_id="coin_0", z_index=2,
    ))

    # ── 识别 ──
    recog = LayerBasedShapeRecognizer(grid_size=8, img_h=img_h, img_w=img_w)
    recog.set_layer_blocks(LayerType.BACKGROUND, bg_blocks)
    recog.set_layer_blocks(LayerType.FOREGROUND, mario_blocks)
    recog.set_layer_blocks(LayerType.MIDDLE, prop_blocks)

    # 认知注意力: 关注马里奥
    recog.set_focus("mario", 1.0, cx=128, cy=120, radius=100)

    print()
    print("[分层] 3层色块:")
    print("  层0-背景: {} 块 (蓝天+地面)".format(len(bg_blocks)))
    print("  层1-角色: {} 块 (帽+脸+衣+鞋)".format(len(mario_blocks)))
    print("  层2-道具: {} 块 (砖块+金币)".format(len(prop_blocks)))

    shapes = recog.recognize_all()
    print()
    print("[识别] 共发现 {} 个形状:".format(len(shapes)))
    for s in shapes:
        layer_name = getattr(s, 'layer_type', '?')
        template = getattr(s, 'matched_template', '?')
        score = getattr(s, 'template_score', 0.0)
        print("  {} | layer={} | cat={} | label={} | template={} | score={:.3f}".format(
            s.shape_id, layer_name, s.category.value, s.label,
            template, score,
        ))

    # 验证: 前景层色块聚合
    fg_shapes = recog.recognize_layer(LayerType.FOREGROUND)
    print()
    print("[层内聚合] 前景层: {} 块 → {} 个形状".format(
        len(mario_blocks), len(fg_shapes)))

    if fg_shapes:
        main = fg_shapes[0]
        blocks_in_shape = len(main.blocks)
        aspect = HuTemplateMatcher.aspect_ratio(main.contour) if main.contour is not None else 0
        comp = HuTemplateMatcher.compactness(main.contour) if main.contour is not None else 0
        print("  主形状: {} 块  bbox=({},{},{},{})".format(
            blocks_in_shape, *main.bounding_box))
        print("  轮廓点数: {} 宽高比: {:.2f} 紧凑性: {:.3f}".format(
            len(main.contour) if main.contour is not None else 0, aspect, comp))
        hull = getattr(main, 'convex_hull', None)
        print("  凸包点数: {}".format(len(hull) if hull is not None else 0))
        template = getattr(main, 'matched_template', '?')
        score = getattr(main, 'template_score', 0)
        print("  模板匹配: {} (score={:.3f})".format(template, score))
        is_mario = score > 0.3
        print("  → 是马里奥? {}".format("✅ 是!" if is_mario else "⚠️ 不确定"))

    print()
    print("=" * 66)
    print("分层色块叠合形状识别 ✅")
    print("  3层(背景+角色+道具) → Moore轮廓 → Hu矩匹配")
    print("  层内聚合 + 颜色相似 + 认知注意力 → 马里奥识别")
    print("=" * 66)
