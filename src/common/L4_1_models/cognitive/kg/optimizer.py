# -*- coding: utf-8 -*-
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Dict, Optional, Any, List


# 延迟导入已提升到顶层（原在函数内）
from common.L3_0_base import BaseModule
_logger = logging.getLogger(__name__)
try:
    from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
except ImportError as e:
    _logger.debug("optimizer 执行失败: %s", e)
    WeightRegistry = None


class KGColdStartImporter(BaseModule):
    """
    知识图谱冷启动导入器

    支持从多个来源批量导入三元组到知识图谱:
    1. ConceptNet CSV 导出 (https://github.com/commonsense/conceptnet5/wiki/Downloads)
    2. 自定义 JSON/CSV 格式
    3. 内建常识三元组 (无需下载，作为最低保障)

    用法:
        importer = KGColdStartImporter(kg, source_registry)
        importer.import_builtin_commonsense()  # 立即可用
        importer.import_from_dict("自定义源", my_facts)
    """

    def __init__(self, kg: Any, source_registry: Any = None):
        super().__init__(name='KGColdStartImporter')
        self.kg = kg
        self.source_registry = source_registry
        self._layer_id: Optional[str] = None
        self._imported_count = 0
        self._skipped_count = 0

    def import_builtin_commonsense(
        self,
        layer_name: str = "内建常识库",
        layer_trust: str = "standard",
    ) -> Dict[str, int]:
        if self.source_registry:
            # [修复 2026-08-17 懒加载死引用] kg_source_layer 无实现 → L8 跳过注册
            try:
                from .kg_source_layer import SourceType, SourceTrust
            except ImportError as e:
                _logger.debug("import_builtin_commonsense 执行失败: %s", e)
                logging.getLogger(__name__).warning(
                    "kg_source_layer 不可用，内建常识库注册跳过")
                return {"registered": 0, "skipped": True}
            s_type = SourceType.COMPUTED
            s_trust = SourceTrust(layer_trust) if layer_trust in [t.value for t in SourceTrust] else SourceTrust.STANDARD
            layer = self.source_registry.register_layer(
                layer_name, description="系统内置常识三元组（无需联网）",
                source_type=s_type, trust=s_trust,
            )
            self._layer_id = layer.layer_id

        self._imported_count = 0
        self._skipped_count = 0

        builtin = self._get_builtin_triples()
        self._import_triples(builtin)

        return {
            "imported": self._imported_count,
            "skipped": self._skipped_count,
            "total_available": len(builtin),
        }

    def import_from_dict(
        self,
        layer_name: str,
        triples: List[Dict[str, Any]],
        layer_trust: str = "standard",
    ) -> Dict[str, int]:
        if self.source_registry:
            layer = self.source_registry.register_layer(layer_name, trust=layer_trust)
            self._layer_id = layer.layer_id

        self._imported_count = 0
        self._skipped_count = 0
        self._import_triples(triples)
        return {"imported": self._imported_count, "skipped": self._skipped_count}

    def _import_triples(self, triples: List[Dict[str, Any]]):
        for t in triples:
            subj = t.get("subject") or t.get("subj") or t.get("entity") or t.get("s", "")
            pred = t.get("predicate") or t.get("pred") or t.get("relation") or t.get("p", "")
            obj = t.get("object") or t.get("obj") or t.get("target") or t.get("o", "")
            conf = float(t.get("confidence", t.get("conf", 0.5)))
            if not subj or not pred or not obj:
                self._skipped_count += 1
                continue

            try:
                if hasattr(self.kg, 'add_entity') and subj not in self.kg.get_all_nodes():
                    self.kg.add_entity(subj, {})

                if hasattr(self.kg, 'add_relation'):
                    self.kg.add_relation(subj, pred, obj)

                if self.source_registry and self._layer_id:
                    self.source_registry.add_fact(
                        self._layer_id, subj, pred, obj,
                        confidence=conf,
                    )

                self._imported_count += 1

                if self._imported_count % 200 == 0:
                    self.logger.info("已导入 %d 条三元组...", self._imported_count)

            except Exception as e:
                _logger.debug("_import_triples 执行失败: %s", e)
                self._skipped_count += 1

    @staticmethod
    def _get_builtin_triples() -> List[Dict[str, Any]]:
        return [
            {"s": "苹果", "p": "is", "o": "水果", "conf": 1.0},
            {"s": "梨", "p": "is", "o": "水果", "conf": 1.0},
            {"s": "香蕉", "p": "is", "o": "水果", "conf": 1.0},
            {"s": "橙子", "p": "is", "o": "水果", "conf": 1.0},
            {"s": "西瓜", "p": "is", "o": "水果", "conf": 1.0},
            {"s": "苹果", "p": "颜色", "o": "红色", "conf": 0.9},
            {"s": "苹果", "p": "味道", "o": "甜", "conf": 0.9},
            {"s": "梨", "p": "颜色", "o": "黄色", "conf": 0.9},
            {"s": "梨", "p": "味道", "o": "甜", "conf": 0.9},
            {"s": "香蕉", "p": "颜色", "o": "黄色", "conf": 0.9},
            {"s": "香蕉", "p": "味道", "o": "甜", "conf": 0.9},
            {"s": "橙子", "p": "颜色", "o": "橙色", "conf": 0.9},
            {"s": "西瓜", "p": "颜色", "o": "绿色", "conf": 0.9},
            {"s": "西瓜", "p": "特点", "o": "水分多", "conf": 0.8},
            {"s": "猫", "p": "is", "o": "动物", "conf": 1.0},
            {"s": "狗", "p": "is", "o": "动物", "conf": 1.0},
            {"s": "马", "p": "is", "o": "动物", "conf": 1.0},
            {"s": "鸟", "p": "is", "o": "动物", "conf": 1.0},
            {"s": "鱼", "p": "is", "o": "动物", "conf": 1.0},
            {"s": "猫", "p": "特点", "o": "四条腿", "conf": 0.9},
            {"s": "狗", "p": "特点", "o": "四条腿", "conf": 0.9},
            {"s": "鸟", "p": "特点", "o": "会飞", "conf": 0.85},
            {"s": "鱼", "p": "特点", "o": "生活在水中", "conf": 0.9},
            {"s": "中国", "p": "首都", "o": "北京", "conf": 1.0},
            {"s": "日本", "p": "首都", "o": "东京", "conf": 1.0},
            {"s": "美国", "p": "首都", "o": "华盛顿", "conf": 1.0},
            {"s": "法国", "p": "首都", "o": "巴黎", "conf": 1.0},
            {"s": "英国", "p": "首都", "o": "伦敦", "conf": 1.0},
            {"s": "中国", "p": "位于", "o": "亚洲", "conf": 1.0},
            {"s": "日本", "p": "位于", "o": "亚洲", "conf": 1.0},
            {"s": "法国", "p": "位于", "o": "欧洲", "conf": 1.0},
            {"s": "英国", "p": "位于", "o": "欧洲", "conf": 1.0},
            {"s": "中国", "p": "语言", "o": "汉语", "conf": 1.0},
            {"s": "日本", "p": "语言", "o": "日语", "conf": 1.0},
            {"s": "中国", "p": "面积", "o": "约960万平方公里", "conf": 0.95},
            {"s": "太阳", "p": "is", "o": "恒星", "conf": 1.0},
            {"s": "地球", "p": "is", "o": "行星", "conf": 1.0},
            {"s": "火星", "p": "is", "o": "行星", "conf": 1.0},
            {"s": "月球", "p": "is", "o": "卫星", "conf": 1.0},
            {"s": "地球", "p": "卫星", "o": "月球", "conf": 1.0},
            {"s": "太阳", "p": "影响", "o": "地球气候", "conf": 0.9},
            {"s": "水", "p": "is", "o": "液体", "conf": 1.0},
            {"s": "冰", "p": "is", "o": "固体", "conf": 1.0},
            {"s": "水蒸气", "p": "is", "o": "气体", "conf": 1.0},
            {"s": "水", "p": "温度低于0度", "o": "结成冰", "conf": 0.95},
            {"s": "三角形", "p": "is", "o": "几何形状", "conf": 1.0},
            {"s": "圆形", "p": "is", "o": "几何形状", "conf": 1.0},
            {"s": "正方形", "p": "is", "o": "四边形", "conf": 1.0},
            {"s": "圆", "p": "直径", "o": "是半径的两倍", "conf": 1.0},
            {"s": "李白", "p": "职业", "o": "诗人", "conf": 1.0},
            {"s": "杜甫", "p": "职业", "o": "诗人", "conf": 1.0},
            {"s": "牛顿", "p": "领域", "o": "物理学", "conf": 1.0},
            {"s": "爱因斯坦", "p": "领域", "o": "物理学", "conf": 1.0},
            {"s": "爱因斯坦", "p": "发明", "o": "相对论", "conf": 1.0},
            {"s": "达尔文", "p": "领域", "o": "生物学", "conf": 1.0},
            {"s": "达尔文", "p": "发明", "o": "进化论", "conf": 1.0},
            {"s": "水稻", "p": "is", "o": "农作物", "conf": 1.0},
            {"s": "小麦", "p": "is", "o": "农作物", "conf": 1.0},
            {"s": "玉米", "p": "is", "o": "农作物", "conf": 1.0},
            {"s": "水稻", "p": "用途", "o": "主食", "conf": 0.95},
            {"s": "小麦", "p": "用途", "o": "制作面粉", "conf": 0.95},
            {"s": "汽车", "p": "is", "o": "交通工具", "conf": 1.0},
            {"s": "飞机", "p": "is", "o": "交通工具", "conf": 1.0},
            {"s": "轮船", "p": "is", "o": "交通工具", "conf": 1.0},
            {"s": "汽车", "p": "使用能源", "o": "汽油或电力", "conf": 0.9},
            {"s": "飞机", "p": "使用能源", "o": "航空煤油", "conf": 0.9},
            {"s": "DNA", "p": "is", "o": "遗传物质", "conf": 1.0},
            {"s": "DNA", "p": "结构", "o": "双螺旋", "conf": 1.0},
            {"s": "基因", "p": "is", "o": "遗传信息载体", "conf": 1.0},
            {"s": "蛋白质", "p": "is", "o": "生物大分子", "conf": 1.0},
            {"s": "细胞", "p": "is", "o": "生命基本单位", "conf": 1.0},
            {"s": "呼吸", "p": "用途", "o": "获取氧气", "conf": 0.95},
            {"s": "绿色植物", "p": "功能", "o": "光合作用", "conf": 1.0},
            {"s": "光合作用", "p": "原料", "o": "二氧化碳和水", "conf": 0.95},
            {"s": "长城", "p": "位于", "o": "中国", "conf": 1.0},
            {"s": "长城", "p": "用途", "o": "古代防御工事", "conf": 0.9},
            {"s": "金字塔", "p": "位于", "o": "埃及", "conf": 1.0},
            {"s": "互联网", "p": "is", "o": "全球信息网络", "conf": 1.0},
            {"s": "互联网", "p": "出现", "o": "20世纪60年代末", "conf": 0.8},
            {"s": "万维网", "p": "发明", "o": "蒂姆·伯纳斯-李", "conf": 0.9},
            {"s": "万维网", "p": "开始", "o": "1989年", "conf": 0.85},
            {"s": "HTML", "p": "is", "o": "标记语言", "conf": 1.0},
            {"s": "Python", "p": "is", "o": "编程语言", "conf": 1.0},
            {"s": "推荐算法", "p": "风险", "o": "信息茧房", "conf": 0.85},
            {"s": "推荐算法", "p": "优点", "o": "个性化内容分发", "conf": 0.8},
            {"s": "人工智能", "p": "is", "o": "计算机科学分支", "conf": 1.0},
            {"s": "机器学习", "p": "is", "o": "人工智能子领域", "conf": 1.0},
            {"s": "深度学习", "p": "is", "o": "机器学习方法", "conf": 1.0},
            {"s": "时间", "p": "is", "o": "物理量", "conf": 1.0},
            {"s": "空间", "p": "is", "o": "物理量", "conf": 1.0},
            {"s": "引力", "p": "is", "o": "基本力", "conf": 1.0},
            {"s": "电磁力", "p": "is", "o": "基本力", "conf": 1.0},
            {"s": "原子", "p": "组成", "o": "原子核与电子", "conf": 0.95},
            {"s": "原子", "p": "大小", "o": "非常微小", "conf": 0.9},
            {"s": "光", "p": "速度", "o": "每秒约30万公里", "conf": 0.95},
            {"s": "声音", "p": "is", "o": "振动波", "conf": 0.95},
            {"s": "声音", "p": "速度", "o": "每秒约340米", "conf": 0.9},
            {"s": "花", "p": "is", "o": "植物器官", "conf": 0.95},
            {"s": "叶子", "p": "功能", "o": "光合作用", "conf": 0.95},
            {"s": "根", "p": "功能", "o": "吸收水分养分", "conf": 0.95},
            {"s": "蜜蜂", "p": "is", "o": "昆虫", "conf": 1.0},
            {"s": "蝴蝶", "p": "is", "o": "昆虫", "conf": 1.0},
            {"s": "蜜蜂", "p": "特点", "o": "产蜜", "conf": 0.95},
            {"s": "新闻", "p": "is", "o": "信息传播形式", "conf": 0.9},
            {"s": "教育", "p": "用途", "o": "传授知识技能", "conf": 0.95},
            {"s": "法律", "p": "用途", "o": "维护社会秩序", "conf": 0.9},
            {"s": "金钱", "p": "is", "o": "交换媒介", "conf": 0.9},
            {"s": "商品", "p": "is", "o": "交换对象", "conf": 0.9},
            {"s": "市场", "p": "is", "o": "交换场所", "conf": 0.9},
            {"s": "氧气", "p": "is", "o": "气体", "conf": 1.0},
            {"s": "氢气", "p": "is", "o": "气体", "conf": 1.0},
            {"s": "二氧化碳", "p": "is", "o": "气体", "conf": 1.0},
            {"s": "铁", "p": "is", "o": "金属", "conf": 1.0},
            {"s": "铜", "p": "is", "o": "金属", "conf": 1.0},
            {"s": "金", "p": "is", "o": "贵金属", "conf": 1.0},
            {"s": "银", "p": "is", "o": "贵金属", "conf": 1.0},
        ]


class SentenceBERTEmbedding(BaseModule):
    """
    Sentence-BERT 嵌入初始化器

    使用开源 sentence-transformers 将 KG 实体映射到语义向量空间，
    替代随机初始化的权重。

    安装: pip install sentence-transformers

    用法:
        embedder = SentenceBERTEmbedding()
        vector = embedder.encode("苹果")  # 512维语义向量
    """

    def __init__(self, model_name: str = None):
        super().__init__(name='SentenceBERTEmbedding')
        if model_name is None:
            try:
                if WeightRegistry is None:
                    raise ImportError("WeightRegistry 不可用")
                wr = WeightRegistry()
                wr.load()
                mid = wr.resolve_hf_model_id("sentence_bert")
                if mid:
                    model_name = mid
            except Exception as e:
                _logger.debug("__init__ 执行失败: %s", e)
                import traceback; import logging
                get_logger("kgopt").debug('skip: %s', traceback.format_exc()[-120:])
        if model_name is None:
            model_name = "paraphrase-multilingual-MiniLM-L12-v2"
        self.model_name = model_name
        self._model = None
        self._available = False

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._available is False and self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self._available = True
                self.logger.info("Sentence-BERT 模型加载成功: %s", self.model_name)
            except ImportError as e:
                _logger.debug("_ensure_loaded 执行失败: %s", e)
                self.logger.info("sentence-transformers 未安装，回退到零向量")
                self._available = False
            except Exception as e:
                self.logger.warning("模型加载失败: %s，回退到零向量", e)
                self._available = False
        return self._available

    def encode(self, text: str) -> "np.ndarray":
        import numpy as np
        if self._ensure_loaded() and self._model:
            try:
                vec = self._model.encode(text, show_progress_bar=False)
                return np.asarray(vec, dtype=np.float32)
            except Exception as e:
                _logger.debug("encode 执行失败: %s", e)
                import traceback; import logging
                get_logger("kgopt").debug('skip: %s', traceback.format_exc()[-120:])
        return np.zeros(512, dtype=np.float32)

    def init_meta_learning_modulator(
        self,
        modulator: Any,
        kg: Any,
        feature_dim: int = 512,
    ) -> Dict[str, Any]:
        import numpy as np
        if not kg or not hasattr(kg, 'get_all_nodes'):
            return {"status": "no_kg", "initialized": 0}

        all_nodes = kg.get_all_nodes()
        if not all_nodes:
            return {"status": "empty_kg", "initialized": 0}

        count = 0
        for node_id in all_nodes:
            try:
                if not node_id or not node_id.strip():
                    continue
                vec = self.encode(node_id)
                if len(vec) == feature_dim or feature_dim is None:
                    concept_embed = vec
                elif len(vec) > feature_dim:
                    concept_embed = vec[:feature_dim]
                else:
                    concept_embed = np.pad(vec, (0, feature_dim - len(vec)))

                if hasattr(modulator, '_register_concept'):
                    modulator._registered_concepts[node_id] = concept_embed
                elif hasattr(modulator, 'register'):
                    modulator.register(node_id, concept_embed)

                count += 1
            except Exception as e:
                _logger.warning("init_meta_learning_modulator 执行失败: %s", e)
                continue

        self.logger.info("已为 %d 个实体初始化语义嵌入", count)
        return {"status": "ok", "initialized": count, "total_nodes": len(all_nodes)}

    @property
    def is_available(self) -> bool:
        return self._available


__all__ = ["KGColdStartImporter", "SentenceBERTEmbedding"]
