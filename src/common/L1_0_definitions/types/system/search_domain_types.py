# -*- coding: utf-8 -*-
"""搜索意图路由 — 类型定义（L1 定义层）

从 L5_2_services.search.intent.router 下沉的纯数据类型，包含：
  - SearchDomain: 搜索领域枚举
"""
from __future__ import annotations

from enum import Enum


class SearchDomain(Enum):
    GENERAL = "general"
    DEVELOPER = "developer"
    TECH = "tech"
    FINANCE = "finance"
    ACADEMIC = "academic"
    NEWS = "news"
    HEALTH = "health"
    LEGAL = "legal"
    TRAVEL = "travel"
    ECOMMERCE = "ecommerce"
    GAMING = "gaming"
    ENTERTAINMENT = "entertainment"
    MUSIC = "music"
    FASHION = "fashion"
    HOME = "home"
    ENTERPRISE = "enterprise"
    SECURITY = "security"
    EDUCATION = "education"
    ENVIRONMENT = "environment"
    ENERGY = "energy"
    WEATHER = "weather"
    IP = "intellectual_property"
    ENCYCLOPEDIA = "encyclopedia"
    CODE = 'CODE'
    RESOURCE = 'RESOURCE'
