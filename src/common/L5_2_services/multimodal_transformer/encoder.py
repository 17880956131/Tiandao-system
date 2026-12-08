# -*- coding: utf-8 -*-
"""多模态 Transformer 编码器"""

import torch
import torch.nn as nn
import torch.nn.functional as F


from common.L4_0_engines.language.multimodal.transformer import AudioTransformerEncoder


from common.L4_0_engines.language.multimodal.transformer import VisualCNNTransformer


from common.L4_0_engines.language.multimodal.transformer import LanguageProjector
