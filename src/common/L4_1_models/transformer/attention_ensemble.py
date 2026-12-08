# -*- coding: utf-8 -*-
"""多头注意力集成 — 从 attention.yaml 配置驱动"""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import torch
import torch.nn as nn
import yaml

from common.L4_1_models.transformer.variants.ensemble import MultiHeadAttentionEnsemble
