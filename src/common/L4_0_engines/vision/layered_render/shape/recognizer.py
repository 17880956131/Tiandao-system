# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""分层色块形状识别器 - Layered Shape Recognizer

解决分层色块叠加和整体形状识别问题：
1. 支持多层色块叠加（类似游戏图层）
2. 从分层色块中识别整体形状
3. 支持形状匹配和轮廓提取

核心概念：
- 图层(Layer)：不同深度的色块集合
- 形状(Shape)：由多个色块组成的有意义的整体
- 层次叠加：不同图层的色块叠加形成完整图像
- 形状识别：从色块组合中识别出有意义的形状

架构：
┌─────────────────────────────────────────────────────────────┐
│                    输入图像                                  │
└──────────────────────────┬────────────────────────────────┘
                           │
        ┌──────────────────▼──────────────────┐
        │          图层分离                    │
        │    - 按颜色/深度分层                  │
        │    - 提取各层色块                    │
        └──────────────────┬──────────────────┘
                           │
        ┌──────────────────▼──────────────────┐
        │          色块聚合                    │
        │    - 连通区域分析                    │
        │    - 形成形状候选                    │
        └──────────────────┬──────────────────┘
                           │
        ┌──────────────────▼──────────────────┐
        │          形状识别                    │
        │    - 轮廓提取                        │
        │    - 形状匹配                        │
        │    - 语义标注                        │
        └──────────────────────────────────────┘
"""

from common.L4_0_engines.vision.shape_aggregation.models import LayerType, LayeredImage
from common.L4_0_engines.vision.layered_render.separator import LayerSeparator
from common.L4_0_engines.vision.shape_aggregation.aggregator import ShapeAggregator
from common.L4_0_engines.vision.layered_render.image.renderer import LayeredImageRenderer


class LayeredShapeRecognizer(BaseModule):
    """分层色块形状识别器"""

    def __init__(self, grid_size: int = 8):
        self.grid_size = grid_size
        self.separator = LayerSeparator(grid_size)
        self.aggregator = ShapeAggregator(grid_size)
        self.renderer = LayeredImageRenderer()

    def separate_layers(self, image):
        """将图像分离为不同图层"""
        return self.separator.separate(image)

    def aggregate_blocks_into_shapes(self, layers, layer_type=None):
        """将色块聚合为形状"""
        return self.aggregator.aggregate(layers, layer_type)

    def render_layered_image(self, layered: LayeredImage):
        """渲染分层图像"""
        return self.renderer.render(layered)

    def process(self, image):
        """处理图像，返回分层结果和识别的形状"""
        layers = self.separate_layers(image)
        shapes = self.aggregator.aggregate(layers)

        return LayeredImage(
            layers=layers,
            width=image.shape[1],
            height=image.shape[0],
            shapes=shapes
        )


def demo_shape_recognition():
    """演示分层色块形状识别"""
    import numpy as np

    print("=" * 70)
    print("分层色块形状识别演示")
    print("=" * 70)
    print("\n场景：马里奥图片的分层识别")
    print("=" * 70)

    recognizer = LayeredShapeRecognizer(grid_size=8)

    height, width = 240, 320
    image = np.zeros((height, width, 3), dtype=np.uint8)

    image[:100, :] = (135, 206, 235)
    image[100:120, :] = (0, 128, 0)
    image[80:120, 250:270] = (34, 139, 34)
    image[40:60, 50:70] = (0, 0, 255)
    image[60:85, 50:70] = (255, 182, 193)
    image[85:110, 50:70] = (255, 0, 0)
    image[110:130, 50:70] = (0, 0, 255)
    image[30:45, 150:165] = (0, 255, 255)

    print(f"\n输入图像: {image.shape}")
    print("包含元素：天空、草地、管道、马里奥、金币")

    result = recognizer.process(image)

    print("\n图层分离结果:")
    layer_names = {
        LayerType.BACKGROUND: "背景层",
        LayerType.MIDDLE: "中间层",
        LayerType.FOREGROUND: "前景层",
        LayerType.OVERLAY: "叠加层"
    }

    for layer_type, blocks in result.layers.items():
        print(f"  {layer_names[layer_type]}: {len(blocks)} 个色块")

    print(f"\n形状识别结果 ({len(result.shapes)} 个形状):")
    for shape in result.shapes:
        print(f"\n  形状ID: {shape.shape_id}")
        print(f"    类别: {shape.category.value}")
        print(f"    标签: {shape.label}")
        print(f"    置信度: {shape.confidence:.2f}")
        print(f"    边界框: {shape.bounding_box}")
        print(f"    色块数: {len(shape.blocks)}")
        print(f"    中心位置: {shape.get_center()}")

    mario_shapes = [s for s in result.shapes if s.label == "mario"]
    if mario_shapes:
        print("\n✓ 成功识别马里奥!")
        mario = mario_shapes[0]
        print(
            f"  位置: ({int(mario.get_center()[0])}, {int(mario.get_center()[1])})")
        print(f"  大小: {mario.get_area()} 像素")

    print("\n" + "=" * 70)
    print("识别流程说明:")
    print("=" * 70)
    print("1. 图层分离 → 按颜色/亮度/位置分层")
    print("2. 色块聚合 → 连通区域分析")
    print("3. 形状识别 → 基于特征分类")
    print("4. 标签生成 → 基于颜色特征猜测")
    print("\n应用场景:")
    print("  1. 游戏画面分析 - 识别角色和物体")
    print("  2. 图像理解 - 分层语义分析")
    print("  3. 视频压缩 - 按层编码")
    print("  4. 目标跟踪 - 跨层追踪")


if __name__ == "__main__":
    demo_shape_recognition()
