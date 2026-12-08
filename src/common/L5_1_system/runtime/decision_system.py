from common.L3_0_base import BaseModule
from common.L3_0_base.models_cognitive.decision.layer import IntegratedDecisionLayer

from common.L3_0_base.models_cognitive.decision.layer import DecisionPipeline

class DecisionValidator(BaseModule):
    def __init__(self, config=None):
        self.config = config or {}

def create_decision_system(config=None):
    layer = IntegratedDecisionLayer(config)
    validator = DecisionValidator(config)
    return layer, validator

def create_decision_pipeline(decision_layer=None, config=None):
    layer = decision_layer or IntegratedDecisionLayer(config)
    return DecisionPipeline(layer, config)
