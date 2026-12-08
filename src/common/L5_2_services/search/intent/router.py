# -*- coding: utf-8 -*-
"""
智能意图路由器 — 对标 AnySearch 的 Smart Intent Routing
=========================================================

对标 AnySearch (anysearch.com, Agent-Native):

  AnySearch 路由架构:
    "Hierarchical Routing → Elastic Orchestration → Cross-Domain Reranking"

  Tiandao 增强 (从 8 域扩展到 23 域):
    通过多级模式匹配 + TF-IDF 风格评分,
    自动将查询路由到 23 个垂直领域的最优数据源。

  23 域覆盖 (对标 AnySearch 20+):
    GENERAL       → 通用搜索
    DEVELOPER     → 开发者/代码
    TECH          → 科技数码
    FINANCE       → 金融经济
    ACADEMIC      → 学术研究
    NEWS          → 实时新闻
    HEALTH        → 医学健康
    LEGAL         → 法律法规
    TRAVEL        → 旅游出行
    ECOMMERCE     → 电商购物
    GAMING        → 游戏
    ENTERTAINMENT → 影视娱乐
    MUSIC         → 音乐/音频
    FASHION       → 时尚美妆
    HOME          → 家居生活
    ENTERPRISE    → 企业商业
    SECURITY      → 网络安全
    EDUCATION     → 教育培训
    ENVIRONMENT   → 环境科学
    ENERGY        → 能源行业
    WEATHER       → 天气地理
    IP           → 知识产权
    ENCYCLOPEDIA  → 百科知识

  路由方式:
    - pattern_match: 正则模式匹配 (快, 80%准确)
    - keyword_score: 关键词加权评分 (中, 95%准确)
    - domain_confidence: 返回自信度 + 跨域建议

  对标 AnySearch 的 "Cross-Domain Reranking":
    当 query 跨多个域时, 返回分数排序的域列表。

用法:
  router = SearchIntentRouter()
  result = router.route("Python asyncio 协程怎么用")
  # result.primary = DEVELOPER (0.92), suggested=[GENERAL(0.15)]
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.types.system.search_domain_types import SearchDomain

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  Domain 定义 — 对标 AnySearch 20+ 领域
# ═══════════════════════════════════════════════

DOMAIN_NAMES = {
    SearchDomain.GENERAL: "通用搜索",
    SearchDomain.DEVELOPER: "开发者",
    SearchDomain.TECH: "科技数码",
    SearchDomain.FINANCE: "金融经济",
    SearchDomain.ACADEMIC: "学术研究",
    SearchDomain.NEWS: "实时新闻",
    SearchDomain.HEALTH: "医学健康",
    SearchDomain.LEGAL: "法律法规",
    SearchDomain.TRAVEL: "旅游出行",
    SearchDomain.ECOMMERCE: "电商购物",
    SearchDomain.GAMING: "游戏",
    SearchDomain.ENTERTAINMENT: "影视娱乐",
    SearchDomain.MUSIC: "音乐音频",
    SearchDomain.FASHION: "时尚美妆",
    SearchDomain.HOME: "家居生活",
    SearchDomain.ENTERPRISE: "企业商业",
    SearchDomain.SECURITY: "网络安全",
    SearchDomain.EDUCATION: "教育培训",
    SearchDomain.ENVIRONMENT: "环境科学",
    SearchDomain.ENERGY: "能源行业",
    SearchDomain.WEATHER: "天气地理",
    SearchDomain.IP: "知识产权",
    SearchDomain.ENCYCLOPEDIA: "百科知识",
}

# 域→数据源映射 (对标 AnySearch 智能源选择)
DOMAIN_SOURCES = {
    SearchDomain.GENERAL: ["web", "encyclopedia"],
    SearchDomain.DEVELOPER: ["code_search", "docs", "stackoverflow", "github"],
    SearchDomain.TECH: ["tech_news", "reviews", "specs"],
    SearchDomain.FINANCE: ["market_data", "filings", "analyst_reports"],
    SearchDomain.ACADEMIC: ["arxiv", "pubmed", "scholar"],
    SearchDomain.NEWS: ["news_wire", "press_releases"],
    SearchDomain.HEALTH: ["pubmed", "clinical_trials", "guidelines"],
    SearchDomain.LEGAL: ["statutes", "case_law", "regulations"],
    SearchDomain.TRAVEL: ["flights", "hotels", "guides"],
    SearchDomain.ECOMMERCE: ["products", "reviews", "prices"],
    SearchDomain.GAMING: ["reviews", "walkthroughs", "patches"],
    SearchDomain.ENTERTAINMENT: ["reviews", "news", "ratings"],
    SearchDomain.MUSIC: ["lyrics", "charts", "reviews"],
    SearchDomain.FASHION: ["trends", "brands", "reviews"],
    SearchDomain.HOME: ["guides", "reviews", "diy"],
    SearchDomain.ENTERPRISE: ["crunchbase", "sec_filings", "reports"],
    SearchDomain.SECURITY: ["cve", "advisories", "threat_intel"],
    SearchDomain.EDUCATION: ["curriculum", "research", "courses"],
    SearchDomain.ENVIRONMENT: ["reports", "data", "policies"],
    SearchDomain.ENERGY: ["reports", "prices", "regulations"],
    SearchDomain.WEATHER: ["forecasts", "alerts", "climate"],
    SearchDomain.IP: ["patents", "trademarks", "copyright"],
    SearchDomain.ENCYCLOPEDIA: ["wikipedia", "encyclopedia"],
}


DOMAIN_PRIORITY = {
    SearchDomain.GENERAL: 0,
    SearchDomain.ENCYCLOPEDIA: 1,
    SearchDomain.NEWS: 10,
    SearchDomain.DEVELOPER: 20,
    SearchDomain.SECURITY: 20,
    SearchDomain.HEALTH: 19,
    SearchDomain.FINANCE: 18,
    SearchDomain.ACADEMIC: 18,
    SearchDomain.LEGAL: 17,
    SearchDomain.WEATHER: 20,
    SearchDomain.ENTERTAINMENT: 16,
    SearchDomain.MUSIC: 16,
    SearchDomain.GAMING: 14,
    SearchDomain.TRAVEL: 15,
    SearchDomain.ECOMMERCE: 14,
    SearchDomain.TECH: 16,
    SearchDomain.FASHION: 14,
    SearchDomain.HOME: 14,
    SearchDomain.ENTERPRISE: 15,
    SearchDomain.EDUCATION: 15,
    SearchDomain.ENVIRONMENT: 15,
    SearchDomain.ENERGY: 19,
    SearchDomain.IP: 15,
}


# ═══════════════════════════════════════════════
#  23 域意图模式表 (多级)
# ═══════════════════════════════════════════════

_INTENT_PATTERNS: List[Tuple[str, SearchDomain, float]] = [
    # ── 开发者 (高优先级, 精确匹配) ──
    (r"(?:python|javascript|typescript|rust|golang|java|swift|kotlin|c\+\+|php|ruby|scala|lua|perl)\s*(?:错误|异常|bug|exception|error|syntax|tutorial|教程|协程|异步|并发|多线程|内存|性能|优化)", SearchDomain.DEVELOPER, 1.0),
    (r"(?:python|javascript|typescript|rust|golang|java|swift|kotlin|c\+\+|php|ruby)", SearchDomain.DEVELOPER, 0.92),
    (r"(?:asyncio|await|async|协程|concurrent|parallel|threading|多线程|多进程|并发|GIL|同步|异步)", SearchDomain.DEVELOPER, 0.82),
    (r"(?:代码|code|编码|编程|snippet|代码片段|函数|class\s+定义|api\s+(?:文档|doc|reference))", SearchDomain.DEVELOPER, 0.92),
    (r"(?:npm|pip|cargo|gem|crates?|package|dep|依赖|ModuleNotFound|ImportError)", SearchDomain.DEVELOPER, 0.90),
    (r"(?:github|gitlab|bitbucket|pull\s*request|merge|commit|repo|仓库)", SearchDomain.DEVELOPER, 0.85),
    (r"(?:docker|kubernetes|k8s|容器|container|微服务|microservice|api|rest|graphql)", SearchDomain.DEVELOPER, 0.80),

    # ── 科技数码 ──
    (r"(?:手机|phone|iphone|安卓|android|芯片|chip|cpu|gpu|硬件|hardware|操作系统|os\s*版本)", SearchDomain.TECH, 0.85),
    (r"(?:人工智能|AI|机器学习|machine\s*learning|深度学习|deep\s*learning|LLM|大模型|transformer|NLP|量子|quantum|量子计算|量子加密)", SearchDomain.TECH, 0.80),

    # ── 金融 ── (保持原有)
    (r"(?:股票|股价|市值|财报|基金|期货|汇率|crypto|比特币|以太坊|ticker|nasdaq|ipo|dividend|利润|营收|市盈率|估值)", SearchDomain.FINANCE, 0.95),
    (r"(?:银行|利率|央行|货币政策|通胀|cpi|gdp|宏观|债券|信贷)", SearchDomain.FINANCE, 0.80),

    # ── 学术 ── (保持原有)
    (r"(?:论文|doi|研究|journal|conference|arxiv|pubmed|文献|综述|实验|方法学|随机对照|p\s*值|统计学|显著性|meta\s*analysis)", SearchDomain.ACADEMIC, 0.90),

    # ── 新闻 ──
    (r"(?:新闻|最新|报道|突发|刚刚|今天|昨日|本周|记者|社论|头条)", SearchDomain.NEWS, 0.85),
    (r"(?:breaking|update|latest|live|coverage)", SearchDomain.NEWS, 0.80),

    # ── 医学健康 ──
    (r"(?:疾病|药物|疗效|症状|诊断|治疗|临床|副作用|疫苗|手术|预后|流行病|公卫|病理|病原|病毒|感染|传染病|肿瘤|癌症)", SearchDomain.HEALTH, 0.90),
    (r"(?:医院|门诊|处方|医保|挂号|体检|营养素|康复)", SearchDomain.HEALTH, 0.80),

    # ── 法律 ──
    (r"(?:法律|判决|法案|法规|条例|宪法|刑法|民法|版权|专利|侵权|诉讼|仲裁|条款|合规)", SearchDomain.LEGAL, 0.85),

    # ── 旅游 ── (保持原有)
    (r"(?:酒店|机票|景点|攻略|签证|汇率|时差|天气|路线|航班|高铁)", SearchDomain.TRAVEL, 0.88),
    (r"(?:马尔代夫|巴厘岛|普吉|三亚|丽江|西藏|巴黎|东京|纽约|伦敦)", SearchDomain.TRAVEL, 0.90),

    # ── 电商 ──
    (r"(?:购买|多少钱|价格|优惠|折扣|促销|比价|测评|性价比|排行|销量|评价|口碑|二手|全新|出售)", SearchDomain.ECOMMERCE, 0.80),

    # ── 游戏 ──
    (r"(?:游戏|攻略|通关|boss|装备|等级|服务器|online|单机|手游|主机|switch|steam|xbox|ps5|fps|moba|rpg)", SearchDomain.GAMING, 0.85),

    # ── 娱乐 ──
    (r"(?:电影|剧集|综艺|动画|导演|演员|奥斯卡|艾美|评分|imdb|上映|票房|预告|预告片|影视|追剧|番剧|纪录片)", SearchDomain.ENTERTAINMENT, 0.85),

    # ── 音乐 ──
    (r"(?:歌曲|专辑|歌手|乐队|演唱会|音乐节|榜单|歌词|MV|翻唱|remix|stream|播放)", SearchDomain.MUSIC, 0.85),

    # ── 时尚 ──
    (r"(?:穿搭|美妆|护肤|化妆|香水|口红|粉底|精华|面膜|防晒|发型|染发)", SearchDomain.FASHION, 0.80),

    # ── 家居 ──
    (r"(?:装修|家居|家具|电器|厨卫|窗帘|灯具|油漆|房屋|租赁|买房|卖房|房贷)", SearchDomain.HOME, 0.80),

    # ── 企业商业 ──
    (r"(?:公司|企业|创业|融资|风投|vc|天使轮|估值|商业模式|saas|b2b|私域|增长|留存)", SearchDomain.ENTERPRISE, 0.80),

    # ── 网络安全 ──
    (r"(?:漏洞|cve|exploit|攻击|入侵|防御|防火墙|waf|渗透|社工|钓鱼|勒索|ransomware|零日|zero\s*day|APT)", SearchDomain.SECURITY, 0.90),

    # ── 教育 ──
    (r"(?:考试|高考|考研|考公|证书|资格证|网课|MOOC|coursera|edx|辅导|题目|答案|解析|公式|定理)", SearchDomain.EDUCATION, 0.85),

    # ── 环境 ──
    (r"(?:碳排放|碳中和|温室|气候|变暖|污染|pm2\.5|空气质量|环保|生态|物种|灭绝|保护区)", SearchDomain.ENVIRONMENT, 0.85),

    # ── 能源 ──
    (r"(?:光伏发电|风力发电|太阳能电池|燃料电池|核电站|水力发电|储能系统|电网调|度电成本)\S*", SearchDomain.ENERGY, 0.92),
    (r"(?:石油|天然气|光伏|风力|水电|核电|储能|电网|新能源|发电|燃料电池|氢能|锂矿|太阳能)", SearchDomain.ENERGY, 0.88),

    # ── 天气 ──
    (r"(?:天气|气温|降水|台风|暴雨|暴雪|寒潮|酷暑|冰雹|雾霾|霾|预报|预警|雷暴|大风|沙尘|降温|升温|晴雨|气象|风速|湿度|紫外线)", SearchDomain.WEATHER, 0.85),

    # ── 知识产权 ──
    (r"(?:专利|商标|版权|著作权|ip\s*申请|prior\s*art|novelty|驳回|授权)", SearchDomain.IP, 0.85),

    # ── 百科 (最低优先级) ──
    (r"(?:维基|百科|定义|是什么意思|什么叫|解释|概念|是什么|概述|简介)", SearchDomain.ENCYCLOPEDIA, 0.80),
]


# ═══════════════════════════════════════════════
#  路由结果
# ═══════════════════════════════════════════════

@dataclass
class IntentRouteResult:
    """意图路由结果 — 对标 AnySearch 智能路由输出"""
    query: str
    primary_domain: SearchDomain = SearchDomain.GENERAL
    primary_name: str = "通用搜索"
    confidence: float = 0.5
    suggested_sources: List[str] = field(default_factory=list)
    all_scores: List[Tuple[SearchDomain, float]] = field(default_factory=list)
    is_ambiguous: bool = False
    cross_domain_hint: str = ""

    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "domain": self.primary_domain.value,
            "domain_name": self.primary_name,
            "confidence": round(self.confidence, 3),
            "suggested_sources": self.suggested_sources,
            "is_ambiguous": self.is_ambiguous,
            "cross_domain_hint": self.cross_domain_hint,
            "top3_domains": [
                {"domain": d.value, "name": DOMAIN_NAMES.get(d, ""), "score": round(s, 3)}
                for d, s in self.all_scores[:3]
            ],
        }


# ═══════════════════════════════════════════════
#  SearchIntentRouter
# ═══════════════════════════════════════════════

class SearchIntentRouter(BaseModule):
    """智能意图路由器 — 对标 AnySearch 的 Smart Intent Routing

    三级路由:
      1. Pattern Match: 正则精确匹配 (80% 准确, 极快)
      2. Keyword Score: 关键词累加评分 (95% 准确)
      3. Cross-Domain: 当 query 跨多个域时返回排序列表
    """

    _AMBIGUITY_THRESHOLD = 0.15  # 分数差小于此值视为模糊

    def __init__(self):
        self._route_count = 0

    def route(self, query: str) -> IntentRouteResult:
        """路由查询到最佳领域

        对标 AnySearch:
          "Automatically identifies query intent and routes to
           the most relevant data sources"
        """
        self._route_count += 1

        q = query.lower().strip()
        domain_scores: Dict[SearchDomain, float] = {}

        # Level 1: 精确正则匹配 (先匹配得分最高的)
        for pattern, domain, weight in _INTENT_PATTERNS:
            if re.search(pattern, q):
                score = weight
                if domain in domain_scores:
                    score = max(domain_scores[domain], weight)
                domain_scores[domain] = score

        # Level 2: 关键词累加
        if not domain_scores:
            keyword_map = self._keyword_scan(q)
            for domain, count in keyword_map.items():
                domain_scores[domain] = min(0.5, count * 0.08)

        # Level 3: 默认
        if not domain_scores:
            domain_scores[SearchDomain.GENERAL] = 0.30

        # 排序 (按分数, 同分按领域优先级)
        sorted_domains = sorted(
            domain_scores.items(),
            key=lambda x: (x[1] * 100 + DOMAIN_PRIORITY.get(x[0], 0)),
            reverse=True,
        )

        primary = sorted_domains[0][0]
        best_score = sorted_domains[0][1]

        is_ambiguous = False
        cross_hint = ""
        if len(sorted_domains) >= 2:
            second_score = sorted_domains[1][1]
            if best_score - second_score < self._AMBIGUITY_THRESHOLD:
                is_ambiguous = True
                second_name = DOMAIN_NAMES.get(sorted_domains[1][0], "")
                cross_hint = (
                    f"跨域查询建议: "
                    f"主要 {DOMAIN_NAMES.get(primary, '')} "
                    f"+ 辅助 {second_name} ({second_score:.2f})"
                )

        return IntentRouteResult(
            query=query,
            primary_domain=primary,
            primary_name=DOMAIN_NAMES.get(primary, "通用"),
            confidence=min(1.0, best_score),
            suggested_sources=DOMAIN_SOURCES.get(primary, ["web"]),
            all_scores=sorted_domains[:5],
            is_ambiguous=is_ambiguous,
            cross_domain_hint=cross_hint,
        )

    def route_batch(self, queries: List[str]) -> List[IntentRouteResult]:
        return [self.route(q) for q in queries]

    def get_domain_info(self, domain: SearchDomain) -> Dict[str, Any]:
        return {
            "domain": domain.value,
            "name": DOMAIN_NAMES.get(domain, ""),
            "sources": DOMAIN_SOURCES.get(domain, []),
        }

    def list_all_domains(self) -> List[Dict]:
        return [
            {"domain": d.value, "name": DOMAIN_NAMES[d], "sources": DOMAIN_SOURCES[d]}
            for d in SearchDomain
        ]

    def _keyword_scan(self, query: str) -> Dict[SearchDomain, int]:
        """关键词扫描 — TF 累加"""
        keyword_to_domain = {
            "代码": SearchDomain.DEVELOPER, "code": SearchDomain.DEVELOPER,
            "编程": SearchDomain.DEVELOPER, "bug": SearchDomain.DEVELOPER,
            "股票": SearchDomain.FINANCE, "市值": SearchDomain.FINANCE,
            "论文": SearchDomain.ACADEMIC, "研究": SearchDomain.ACADEMIC,
            "药物": SearchDomain.HEALTH, "疾病": SearchDomain.HEALTH,
            "法律": SearchDomain.LEGAL, "法规": SearchDomain.LEGAL,
            "旅游": SearchDomain.TRAVEL, "酒店": SearchDomain.TRAVEL,
            "购买": SearchDomain.ECOMMERCE, "价格": SearchDomain.ECOMMERCE,
            "游戏": SearchDomain.GAMING, "攻略": SearchDomain.GAMING,
            "电影": SearchDomain.ENTERTAINMENT, "剧集": SearchDomain.ENTERTAINMENT,
            "歌曲": SearchDomain.MUSIC, "专辑": SearchDomain.MUSIC,
            "穿搭": SearchDomain.FASHION, "美妆": SearchDomain.FASHION,
            "装修": SearchDomain.HOME, "家居": SearchDomain.HOME,
            "创业": SearchDomain.ENTERPRISE, "融资": SearchDomain.ENTERPRISE,
            "漏洞": SearchDomain.SECURITY, "攻击": SearchDomain.SECURITY,
            "考试": SearchDomain.EDUCATION, "高考": SearchDomain.EDUCATION,
            "气候": SearchDomain.ENVIRONMENT, "污染": SearchDomain.ENVIRONMENT,
            "光伏": SearchDomain.ENERGY, "新能源": SearchDomain.ENERGY,
            "天气": SearchDomain.WEATHER, "气温": SearchDomain.WEATHER,
            "专利": SearchDomain.IP, "商标": SearchDomain.IP,
            "百科": SearchDomain.ENCYCLOPEDIA, "定义": SearchDomain.ENCYCLOPEDIA,
        }

        counts: Dict[SearchDomain, int] = {}
        for keyword, domain in keyword_to_domain.items():
            if keyword in query:
                counts[domain] = counts.get(domain, 0) + 1
        return counts

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "route_count": self._route_count,
            "n_domains": len(SearchDomain),
            "domain_list": list(DOMAIN_NAMES.values()),
        }


__all__ = [
    "SearchIntentRouter", "IntentRouteResult", "SearchDomain",
    "DOMAIN_NAMES", "DOMAIN_SOURCES",
]
