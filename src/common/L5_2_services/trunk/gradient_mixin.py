# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from common.L5_0_core.trunk_types import TrunkStepResult

_log = get_logger("trunk")


from common.L3_0_base.mixins.trunk.gradient.mixin import GradientMixin
