# -*- coding: utf-8 -*-
"""
天道多模态数据生成器 — 为多模态 Transformer 统一架构提供训练数据

特性:
- 22 个场景，覆盖自然/城市/人文/科技/日常 5 大类
- 视觉数据增强（颜色抖动/模糊/裁剪/噪声）
- 音频数据增强（时间拉伸/频率偏移/噪声混合/振幅调制）
- 文本增强（同义词替换/描述丰富化）
- 跨模态一致性评分
"""

import numpy as np
import torch
from typing import Dict, Any, List, Tuple
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 7. 数据生成器
# ═══════════════════════════════════════════════════════════
class MultiModalDataGenerator:
    """
    增强版多模态数据生成器 v2.0

    特性:
    - 22 个场景，覆盖自然/城市/人文/科技/日常 5 大类
    - 视觉数据增强（颜色抖动/模糊/裁剪/噪声）
    - 音频数据增强（时间拉伸/频率偏移/噪声混合/振幅调制）
    - 文本增强（同义词替换/描述丰富化）
    - 跨模态一致性评分
    """

    # [P2-1] 扩展场景库（22个场景，5大类）
    SCENES = [
        # ── 自然类 (6) ──
        {"name": "city_park", "category": "nature", "tone": (120, 180, 100), "audio": 0.20,
         "text": "阳光透过树叶的缝隙洒落在公园小路上。远处传来孩子们嬉戏的笑声。一阵微风吹过, 树叶沙沙作响。",
         "keywords": ["自然", "公园", "阳光", "孩童", "微风"]},
        {"name": "rain_street", "category": "nature", "tone": (60, 60, 80), "audio": 0.55,
         "text": "雨越下越大了。霓虹灯的光芒在湿润的路面上折射出迷离的色彩。一个匆忙的身影撑着伞穿过马路。",
         "keywords": ["雨天", "街道", "霓虹", "倒影", "匆忙"]},
        {"name": "ocean_sunset", "category": "nature", "tone": (180, 120, 80), "audio": 0.30,
         "text": "海天交界处燃起了壮丽的晚霞。浪花一遍遍拍打着岸边。海鸥在天空中划出优美的弧线。",
         "keywords": ["海洋", "日落", "晚霞", "浪花", "海鸥"]},
        {"name": "mountain_mist", "category": "nature", "tone": (160, 180, 190), "audio": 0.10,
         "text": "浓雾笼罩着山顶。一切都显得朦胧而神秘。偶尔有一两只鸟儿从雾中掠过, 留下几声清脆的啁啾。",
         "keywords": ["山脉", "雾气", "神秘", "鸟鸣", "朦胧"]},
        {"name": "forest_deep", "category": "nature", "tone": (60, 100, 50), "audio": 0.15,
         "text": "茂密的森林里阳光斑驳。松鼠在树枝间跳跃。远处传来啄木鸟敲击树干的声音。",
         "keywords": ["森林", "树木", "阳光", "松鼠", "啄木鸟"]},
        {"name": "desert_dunes", "category": "nature", "tone": (220, 180, 100), "audio": 0.05,
         "text": "连绵的沙丘在阳光下泛着金色。微风掠过, 沙粒轻轻滑动。远处地平线处偶尔出现一棵孤独的仙人掌。",
         "keywords": ["沙漠", "沙丘", "金色", "仙人掌", "地平线"]},

        # ── 城市类 (5) ──
        {"name": "subway_rush", "category": "city", "tone": (100, 100, 100), "audio": 0.70,
         "text": "地铁站里挤满了通勤的人群。列车进站的轰鸣声震耳欲聋。广播反复播报着下一班列车的到达时间。",
         "keywords": ["地铁", "通勤", "列车", "广播", "人群"]},
        {"name": "business_district", "category": "city", "tone": (80, 90, 120), "audio": 0.40,
         "text": "繁华商业区高楼林立。玻璃幕墙反射着阳光。街道上车辆川流不息, 行人匆匆。",
         "keywords": ["商业区", "高楼", "车流", "繁华", "阳光"]},
        {"name": "night_market", "category": "city", "tone": (200, 100, 80), "audio": 0.60,
         "text": "夜市灯火通明。小吃摊的香味四溢。摊贩高声叫卖, 顾客们讨价还价。",
         "keywords": ["夜市", "小吃", "叫卖", "人群", "灯光"]},
        {"name": "residential_area", "category": "city", "tone": (150, 160, 180), "audio": 0.15,
         "text": "安静的住宅区。居民们在楼下乘凉。远处偶尔传来狗叫声和电视的声音。",
         "keywords": ["住宅", "乘凉", "安静", "狗叫", "邻里"]},
        {"name": "school_campus", "category": "city", "tone": (130, 170, 200), "audio": 0.35,
         "text": "校园里书声琅琅。学生们在操场上奔跑。教室里传出老师讲课的声音。",
         "keywords": ["学校", "操场", "学生", "读书", "教室"]},

        # ── 人文类 (4) ──
        {"name": "ancient_temple", "category": "culture", "tone": (100, 80, 60), "audio": 0.20,
         "text": "古寺钟声悠扬。香烟袅袅升起。参拜者们双手合十, 神情庄重。",
         "keywords": ["寺庙", "钟声", "香烟", "参拜", "庄重"]},
        {"name": "museum_hall", "category": "culture", "tone": (180, 180, 160), "audio": 0.08,
         "text": "博物馆大厅宽敞明亮。展品在聚光灯下闪耀。参观者们驻足凝视, 低声议论。",
         "keywords": ["博物馆", "展品", "聚光灯", "参观", "安静"]},
        {"name": "wedding_ceremony", "category": "culture", "tone": (250, 200, 200), "audio": 0.30,
         "text": "婚礼现场温馨浪漫。鲜花铺满走廊。宾客们欢笑鼓掌, 新人幸福地微笑。",
         "keywords": ["婚礼", "鲜花", "微笑", "宾客", "浪漫"]},
        {"name": "festival_celebration", "category": "culture", "tone": (220, 80, 60), "audio": 0.75,
         "text": "节日庆典热闹非凡。鞭炮声此起彼伏。舞龙舞狮在人群中穿行, 欢声笑语不断。",
         "keywords": ["庆典", "鞭炮", "舞龙", "欢笑", "热闹"]},

        # ── 科技类 (4) ──
        {"name": "research_lab", "category": "tech", "tone": (160, 180, 200), "audio": 0.10,
         "text": "实验室里仪器闪烁。研究员专注地操作设备。电脑屏幕上显示着复杂的数据图表。",
         "keywords": ["实验室", "仪器", "研究", "数据", "专注"]},
        {"name": "data_center", "category": "tech", "tone": (40, 80, 120), "audio": 0.45,
         "text": "机房里服务器嗡嗡作响。蓝色指示灯闪烁。温度较低, 空气中弥漫着电子设备的气息。",
         "keywords": ["机房", "服务器", "指示灯", "数据", "嗡嗡声"]},
        {"name": "space_station", "category": "tech", "tone": (200, 200, 220), "audio": 0.05,
         "text": "空间站窗外是壮丽的地球。宇航员漂浮着工作。通讯设备偶尔传来地面的问候。",
         "keywords": ["空间站", "地球", "宇航员", "失重", "通讯"]},
        {"name": "drone_view", "category": "tech", "tone": (140, 170, 200), "audio": 0.25,
         "text": "无人机俯瞰城市。建筑群像积木一样排列。螺旋桨发出持续的嗡嗡声。",
         "keywords": ["无人机", "俯瞰", "建筑群", "螺旋桨", "视角"]},

        # ── 日常类 (3) ──
        {"name": "cozy_kitchen", "category": "daily", "tone": (220, 180, 140), "audio": 0.30,
         "text": "温馨的厨房里飘着饭菜香。锅碗瓢盆碰撞作响。窗外夕阳染红了整个房间。",
         "keywords": ["厨房", "烹饪", "夕阳", "饭菜", "温馨"]},
        {"name": "office_work", "category": "daily", "tone": (170, 170, 180), "audio": 0.12,
         "text": "办公室里键盘敲击声不断。同事们忙碌地工作。空调发出低沉的嗡嗡声。",
         "keywords": ["办公室", "键盘", "工作", "空调", "忙碌"]},
        {"name": "gym_workout", "category": "daily", "tone": (180, 160, 160), "audio": 0.50,
         "text": "健身房里器械轰鸣。人们挥汗如雨。教练的呼喊声和音乐节拍交织在一起。",
         "keywords": ["健身房", "器械", "汗水", "教练", "音乐"]},
    ]

    # 文本增强：同义词替换词典
    TEXT_SYNONYMS = {
        "阳光": ["阳光", "日光", "阳光普照"],
        "雨声": ["雨声", "细雨声", "淅沥声"],
        "鸟鸣": ["鸟鸣", "鸟叫声", "啁啾声"],
        "微风": ["微风", "轻风", "和煦的风"],
        "忙碌": ["忙碌", "繁忙", "忙碌不停"],
        "安静": ["安静", "静谧", "寂静无声"],
        "人群": ["人群", "人流", "熙攘的人群"],
        "灯光": ["灯光", "光芒", "光辉"],
        "高速": ["高速", "疾驰", "风驰电掣"],
        "明亮": ["明亮", "透亮", "清晰"],
    }

    def __init__(self):
        self.tick = 0
        self.augmentation_enabled = True
        self.scene_index = 0
        self._rng = np.random.RandomState(42)

    def set_augmentation(self, enabled: bool) -> None:
        """启用/禁用数据增强"""
        self.augmentation_enabled = enabled

    def _augment_visual(self, frame: np.ndarray) -> np.ndarray:
        """[P2-1] 视觉数据增强管线

        增强策略：
        - 颜色抖动（亮度±15%, 对比度±20%, 饱和度±20%）
        - 高斯模糊（kernel=3-5, sigma=0.5-1.5）
        - 加入高斯噪声（σ=2-8）
        - 随机裁剪+缩放（保留90-100%区域）
        """
        if not self.augmentation_enabled:
            return frame

        try:
            import cv2

            # 转换到 [0,255] uint8 空间进行增强
            img = (frame * 255).astype(np.uint8).transpose(1, 2, 0).copy()

            # 1. 颜色抖动
            if self._rng.random() < 0.5:
                factor = 1.0 + self._rng.uniform(-0.15, 0.15)
                img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

            # 2. 高斯模糊（30%概率）
            if self._rng.random() < 0.3:
                ksize = int(self._rng.choice([3, 5]))
                sigma = self._rng.uniform(0.5, 1.5)
                img = cv2.GaussianBlur(img, (ksize, ksize), sigma)

            # 3. 高斯噪声
            if self._rng.random() < 0.4:
                sigma = self._rng.uniform(2, 8)
                noise = self._rng.randn(*img.shape) * sigma
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            # 4. 随机裁剪（40%概率）
            if self._rng.random() < 0.4:
                h, w = img.shape[:2]
                crop_ratio = self._rng.uniform(0.85, 1.0)
                new_h, new_w = int(h * crop_ratio), int(w * crop_ratio)
                y1 = self._rng.randint(0, h - new_h)
                x1 = self._rng.randint(0, w - new_w)
                img = img[y1:y1 + new_h, x1:x1 + new_w]
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

            # 转回 CHW float32 [0,1]
            return img.transpose(2, 0, 1).astype(np.float32) / 255.0

        except Exception as e:
            _logger.warning("_augment_visual 执行失败: %s", e)
            return frame

    def _augment_audio(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """[P2-1] 音频数据增强管线

        增强策略：
        - 时间拉伸（±10%，使用线性插值）
        - 频率偏移（±5%）
        - 背景白噪声混合（SNR=10-20dB）
        - 振幅调制（±10%）
        """
        if not self.augmentation_enabled:
            return audio

        try:
            augmented = audio.copy().astype(np.float32)

            # 1. 时间拉伸（30%概率）
            if self._rng.random() < 0.3:
                stretch_factor = 1.0 + self._rng.uniform(-0.1, 0.1)
                new_len = int(len(augmented) * stretch_factor)
                indices = np.linspace(0, len(augmented) - 1, new_len)
                augmented = np.interp(indices, np.arange(len(augmented)), augmented)
                # 裁剪/填充回原长度
                if len(augmented) > len(audio):
                    augmented = augmented[:len(audio)]
                elif len(augmented) < len(audio):
                    augmented = np.pad(augmented, (0, len(audio) - len(augmented)))

            # 2. 频率偏移（20%概率）
            if self._rng.random() < 0.2:
                freq_shift = self._rng.uniform(-0.05, 0.05) * sample_rate
                t = np.arange(len(augmented)) / sample_rate
                phase = 2 * np.pi * freq_shift * t
                cos_shift = np.cos(phase)
                sin_shift = np.sin(phase)
                # 简单的频率偏移：调制原始信号
                augmented = augmented * cos_shift + augmented * sin_shift * 0.3

            # 3. 背景噪声混合（40%概率）
            if self._rng.random() < 0.4:
                noise_level = self._rng.uniform(0.01, 0.1)
                noise = self._rng.randn(len(augmented)).astype(np.float32) * noise_level
                augmented = augmented + noise

            # 4. 振幅调制（30%概率）
            if self._rng.random() < 0.3:
                amp_factor = 1.0 + self._rng.uniform(-0.1, 0.1)
                augmented = augmented * amp_factor

            # 归一化
            max_val = np.max(np.abs(augmented))
            if max_val > 0:
                augmented = augmented / max_val * 0.8

            return augmented.astype(np.float32)

        except Exception as e:
            _logger.warning("_augment_audio 执行失败: %s", e)
            return audio

    def _augment_text(self, text: str) -> str:
        """[P2-1] 文本数据增强

        策略：同义词替换 + 描述丰富化
        """
        if not self.augmentation_enabled:
            return text

        try:
            augmented = text
            # 随机同义词替换（50%概率）
            if self._rng.random() < 0.5:
                for key, synonyms in self.TEXT_SYNONYMS.items():
                    if key in augmented and self._rng.random() < 0.3:
                        replacement = self._rng.choice(synonyms)
                        augmented = augmented.replace(key, replacement, 1)
                        break

            # 描述丰富化（30%概率）
            if self._rng.random() < 0.3:
                enrichments = [
                    "空气中弥漫着独特的氛围。",
                    "整个场景充满了生活的气息。",
                    "这一刻仿佛时间都慢了下来。",
                    "周围的一切都显得格外鲜活。",
                ]
                augmented += self._rng.choice(enrichments)

            return augmented

        except Exception as e:
            _logger.warning("_augment_text 执行失败: %s", e)
            return text

    def _compute_consistency_score(self, scene_name: str, text: str) -> float:
        """[P2-1] 计算跨模态语义一致性分数（0-1）

        基于场景关键词与文本内容的匹配度
        """
        for scene in self.SCENES:
            if scene["name"] == scene_name:
                keywords = scene.get("keywords", [])
                if not keywords:
                    return 0.7

                # 计算关键词在文本中的命中率
                hit_count = sum(1 for kw in keywords if kw in text)
                score = hit_count / len(keywords) * 0.7 + 0.3
                return min(1.0, round(score, 4))

        return 0.5

    def generate(self, batch_size=1, scene_idx=None) -> Tuple[torch.Tensor, torch.Tensor, str, float, Dict[str, Any]]:
        """
        生成一组多模态训练数据

        Args:
            batch_size: 批次大小
            scene_idx: 指定场景索引（None=自动轮询）

        Returns:
            (audio_tensor, vision_tensor, text, audio_level, meta_info)
            meta_info 包含: scene_name, category, consistency_score, augmentation_applied
        """
        # 选择场景
        if scene_idx is not None:
            scene = self.SCENES[scene_idx % len(self.SCENES)]
        else:
            scene = self.SCENES[self.scene_index % len(self.SCENES)]
            self.scene_index += 1

        scene_name = scene["name"]
        category = scene.get("category", "other")
        base_text = scene["text"]
        audio_level = scene["audio"]
        tone = scene["tone"]

        # ── 音频生成 ──
        audio_len = 8000
        raw_audio = np.zeros((batch_size, audio_len), dtype=np.float32)
        for b in range(batch_size):
            t = np.arange(audio_len) / 16000.0
            freq = 200 + 300 * audio_level + self._rng.uniform(-50, 50)
            # 丰富音频：基频 + 谐波 + 次谐波 + 噪声包络
            signal = 0.5 * np.sin(2 * np.pi * freq * t)
            signal += 0.25 * np.sin(2 * np.pi * freq * 2 * t)
            signal += 0.15 * np.sin(2 * np.pi * freq * 0.5 * t)
            signal += 0.1 * np.sin(2 * np.pi * freq * 3 * t)
            # 振幅包络
            envelope = 0.7 + 0.3 * np.sin(2 * np.pi * 2.0 * t)
            signal *= envelope
            # 背景噪声
            signal += self._rng.randn(audio_len).astype(np.float32) * 0.03
            raw_audio[b] = signal.astype(np.float32)

            # [P2-1] 音频增强
            raw_audio[b] = self._augment_audio(raw_audio[b])

        raw_audio_t = torch.tensor(raw_audio)

        # ── 视觉生成 ──
        frame = np.full((3, 180, 320), np.array(tone).reshape(3, 1, 1), dtype=np.uint8)
        # 纹理噪声
        noise = self._rng.randint(-15, 16, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        try:
            import cv2
            temp = frame.transpose(1, 2, 0).copy()

            # [P2-1] 根据场景类别生成独特视觉元素
            if category == "nature":
                # 自然场景：有机形状
                for _ in range(5):
                    cx, cy = self._rng.randint(0, 320), self._rng.randint(0, 180)
                    r = self._rng.randint(6, 30)
                    color = tuple(int(c) for c in self._rng.randint(50, 200, 3))
                    cv2.circle(temp, (cx, cy), r, color, -1)
            elif category == "city":
                # 城市场景：矩形建筑
                for _ in range(8):
                    x, y = self._rng.randint(0, 280), self._rng.randint(0, 140)
                    w, h = self._rng.randint(20, 50), self._rng.randint(20, 40)
                    color = tuple(int(c) for c in self._rng.randint(80, 180, 3))
                    cv2.rectangle(temp, (x, y), (x + w, y + h), color, -1)
            elif category == "tech":
                # 科技场景：几何线条
                for _ in range(6):
                    pt1 = (self._rng.randint(0, 320), self._rng.randint(0, 180))
                    pt2 = (self._rng.randint(0, 320), self._rng.randint(0, 180))
                    color = tuple(int(c) for c in self._rng.randint(100, 220, 3))
                    cv2.line(temp, pt1, pt2, color, self._rng.randint(1, 3))
            elif category == "culture":
                # 人文场景：温暖色调+装饰
                for _ in range(4):
                    cx, cy = self._rng.randint(20, 300), self._rng.randint(20, 160)
                    r = self._rng.randint(10, 25)
                    color = tuple(int(c) for c in self._rng.randint(180, 255, 3))
                    cv2.circle(temp, (cx, cy), r, color, 2)
            else:
                # 日常场景：柔和渐变
                for y in range(0, 180, 10):
                    alpha = y / 180.0
                    c = tuple(int(tone[i] * (1 - alpha) + 255 * alpha * 0.3) for i in range(3))
                    cv2.line(temp, (0, y), (320, y), c, 1)

            # [P2-1] 视觉增强（返回 CHW float32 [0,1]）
            aug_frame = self._augment_visual(temp.transpose(2, 0, 1).astype(np.float32) / 255.0)
            raw_frame_t = torch.tensor(aug_frame).unsqueeze(0)

        except ImportError as e:
            _logger.debug("generate 执行失败: %s", e)
            frame_f = frame.astype(np.float32) / 255.0
            frame_f = self._augment_visual(frame_f)
            raw_frame_t = torch.tensor(frame_f).unsqueeze(0)

        # ── 文本生成 ──
        aug_text = self._augment_text(base_text)

        # ── 一致性评分 ──
        consistency = self._compute_consistency_score(scene_name, aug_text)

        # ── 元信息 ──
        meta = {
            "scene_name": scene_name,
            "category": category,
            "consistency_score": consistency,
            "augmentation_applied": self.augmentation_enabled,
            "keywords": scene.get("keywords", []),
            "scene_index": self.scene_index - 1,
        }

        return raw_audio_t, raw_frame_t, aug_text, audio_level, meta

    def get_scene_count(self) -> int:
        """获取可用场景数量"""
        return len(self.SCENES)

    def get_scene_names(self) -> List[str]:
        """获取所有场景名称"""
        return [s["name"] for s in self.SCENES]

    def get_categories(self) -> List[str]:
        """获取所有场景类别"""
        return list(set(s.get("category", "other") for s in self.SCENES))
