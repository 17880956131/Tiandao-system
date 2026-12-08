"""KG开放生成器词典数据"""
from __future__ import annotations
from typing import Any, Dict


_GLOBAL_DICTIONARY: Dict[str, Dict[str, Any]] = {
    "苹果": {
        "definition": "蔷薇科苹果属落叶乔木的果实，也是全球市值最高的科技公司之一。",
        "category": ["水果"],
        "attributes": {"颜色": "红色/绿色", "味道": "酸甜", "形状": "圆形"},
        "relations": {"属于": ["水果", "蔷薇科"], "富含": ["维生素C", "膳食纤维"],
                       "相关": ["牛顿", "乔布斯"]},
    },
    "人工智能": {
        "definition": "研究、开发用于模拟和扩展人类智能的理论与技术系统的学科。",
        "category": ["计算机科学", "工程"],
        "attributes": {"核心": "机器学习", "范式": ["符号主义", "连接主义", "行为主义"]},
        "relations": {"属于": ["计算机科学"], "包括": ["机器学习", "深度学习", "强化学习"],
                       "应用": ["自然语言处理", "计算机视觉", "自动驾驶"]},
    },
    "神经网络": {
        "definition": "受生物神经系统启发的计算模型，由大量相互连接的节点组成。",
        "category": ["机器学习"],
        "attributes": {"结构": "多层", "学习方式": "反向传播", "激活函数": ["ReLU", "Sigmoid"]},
        "relations": {"属于": ["机器学习", "深度学习"], "相关": ["卷积", "Transformer", "注意力"],
                       "应用": ["图像分类", "语言模型"]},
    },
    "知识图谱": {
        "definition": "用图结构表示实体间语义关系的知识库。",
        "category": ["知识工程", "人工智能"],
        "attributes": {"组成": ["实体", "关系", "属性"], "表示": ["三元组(S,P,O)"],
                       "构建方式": ["自底向上", "自顶向下"]},
        "relations": {"属于": ["知识工程", "语义网"], "相关": ["本体论", "RDF", "图数据库"],
                       "应用": ["搜索引擎", "推荐系统", "问答系统"]},
    },
    "天道系统": {
        "definition": "基于九层一体架构的认知代理系统，支持感知、认知、执行、学习闭环。",
        "category": ["人工智能系统"],
        "attributes": {"架构": "九层一体", "机制": ["三线验证", "持续学习", "配置驱动"]},
        "relations": {"包括": ["天网感知", "天工执行", "天规约束", "天仓存储",
                             "天眼监控", "天矛攻击", "天盾防御", "天兵代理", "天牢惩戒"],
                       "使用": ["知识图谱", "认知矩阵", "世界模型"],
                       "特点": ["模块化", "配置驱动", "闭环验证"]},
    },
}


_RELATION_MAP: Dict[str, str] = {
    "是": "is_a", "属于": "is_a", "是一种": "is_a", "指": "is_a",
    "定义为": "is_a", "称为": "is_a",
    "有": "has_attribute", "具有": "has_attribute", "拥有": "has_attribute",
    "包括": "part_of", "包含": "part_of", "组成": "part_of", "构成": "part_of",
    "位于": "located_in", "在": "located_in", "处于": "located_in",
    "导致": "causes", "引起": "causes", "造成": "causes",
    "用于": "used_for", "用来": "used_for", "用途": "used_for", "应用于": "used_for",
    "相关": "related_to", "关联": "related_to", "有关": "related_to",
    "即": "synonym", "又称": "synonym", "别名": "synonym",
    "生产": "produces", "制造": "produces", "产生": "produces",
    "消耗": "consumes", "依赖": "consumes",
    "测量": "measured_by", "单位": "measured_by",
    "发现": "discovered_by", "提出": "discovered_by", "发明": "discovered_by",
}


__all__ = ["_GLOBAL_DICTIONARY", "_RELATION_MAP"]
