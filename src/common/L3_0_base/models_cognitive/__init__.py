# -*- coding: utf-8 -*-
"""models_cognitive 包 — 金字塔沉积架构聚合入口。

子目录通过 __getattr__ 懒加载聚合，新增子模块无需修改本文件。
"""

# 符号 -> 子目录映射（聚合所有子目录的公开符号）
_SYM_TO_SUBPKG = {
    "Action": "embodied",
    "ActionType": "embodied",
    "ActiveLearningSystem": None,  # root-level
    "ActuatorType": "embodied",
    "AgentBus": None,  # root-level
    "AgentToolRegistry": None,  # root-level
    "ArbitrationResult": "kg",
    "ArbitrationStrategy": "kg",
    "AutoLearningOrchestrator": "learning",
    "AutoSlicePolicy": "slice",
    "AutonomousEvaluationSystem": "evaluation",
    "AvatarState": "self",
    "BacktrackResult": None,  # root-level
    "BaseJEPAEncoder": "jepa",
    "BaseMetaCognition": "meta",
    "BodySchema": "embodied",
    "BrainstormMethod": "cognitive",
    "BranchHistoryBuffer": "cognitive",
    "BranchOutcome": "cognitive",
    "BranchTargetBuffer": "cognitive",
    "BreakthroughType": None,  # root-level
    "BubbleSeverity": "monitoring",
    "CameraFrame": None,  # root-level
    "CameraIntegration": None,  # root-level
    "CapabilityDomain": "embodied",
    "CarrierIdentity": "embodied",
    "CarrierType": "embodied",
    "CausalDiscoveryEngine": None,  # root-level
    "CausalEdge": None,  # root-level
    "CausalGraph": None,  # root-level
    "CausalRelationType": None,  # root-level
    "CausalityGraph": None,  # root-level
    "CausalityLink": None,  # root-level
    "ChainReflector": None,  # root-level
    "CitationRef": None,  # root-level
    "CodeSandbox": "self",
    "CognitiveBrainstorm": "cognitive",
    "CognitiveBranchPredictor": "cognitive",
    "CognitiveConsciousnessMatrix": "cognitive",
    "CognitiveCore": "recursive_cognition",
    "CognitiveExecutionSystem": "cognitive",
    "CognitiveInertiaSystem": "cognitive",
    "CognitiveInsight": "cognitive",
    "CognitiveLLMGenerator": "cognitive",
    "CognitiveMatrixIIT": None,  # root-level
    "CognitivePromptBuilder": "cognitive",
    "CognitiveSystemInterface": "functional",
    "CognitiveVulnerability": "cognitive",
    "ComposedResponse": None,  # root-level
    "CompositeAnalysis": "slice",
    "ConceptProvenance": "kg",
    "ConfidenceLevel": None,  # root-level
    "ConflictStatus": "kg",
    "ConsistencyCheck": "verification",
    "ConversationMemory": "intent",
    "ConversationTurn": "intent",
    "CoreFunctionalModule": "functional",
    "CuriosityState": None,  # root-level
    "DecisionMaker": "embodied",
    "DecisionPipeline": "decision",
    "DeepThinkingEngine": "thinking",
    "Demand": "emergent",
    "DemandPriority": "emergent",
    "DemandScheduler": "emergent",
    "DemandSource": "emergent",
    "DimensionalEvolution": None,  # root-level
    "DimensionalState": None,  # root-level
    "DiversityDimension": "monitoring",
    "DiversityReport": "monitoring",
    "DrawingEnvironment": "embodied",
    "DrawingEvaluator": "embodied",
    "DriveCore": "recursive_cognition",
    "EmbodiedCore": "recursive_cognition",
    "EmbodiedExecutionSystem": "embodied",
    "EmbodiedInstance": "embodied",
    "EmergentCognitiveSystem": "emergent",
    "EmergentConsciousnessMatrix": "emergent",
    "EmergentDemandDetector": "emergent",
    "Environment": "embodied",
    "EpisodicMemory": "spatial",
    "EpisodicRecord": "spatial",
    "ErrorRecord": None,  # root-level
    "ErrorType": None,  # root-level
    "Evaluation": "embodied",
    "EvaluationMetrics": "evaluation",
    "EvaluationState": "evaluation",
    "Evaluator": "embodied",
    "EvolutionPhase": None,  # root-level
    "ExecutionStep": None,  # root-level
    "ExperienceSharingProtocol": "embodied",
    "ExplorationGoal": None,  # root-level
    "FILLER_WORDS": "intent",
    "FactRecord": "kg",
    "FastWorldModel": "world_model",
    "FeatureIntegralDynamics": "feature",
    "FeatureSlice": "slice",
    "FeatureTimeGradient": "feature",
    "FeedbackLoop": "embodied",
    "FixStrategy": "cognitive",
    "FuzzyIntentEngine": "intent",
    "FuzzyIntentResult": "intent",
    "FuzzyNgramMatcher": "intent",
    "GNNPhiEstimator": None,  # root-level
    "GradientState": "feature",
    "HardwareActuator": "embodied",
    "HardwareDetector": "learning",
    "HardwareModulatedCognition": "embodied",
    "HardwareSensor": "embodied",
    "HardwareStateSnapshot": "embodied",
    "HardwareStress": "embodied",
    "HermesAgent": None,  # root-level
    "HeuristicDecisionMaker": "embodied",
    "Hypothesis": "thinking",
    "IITPartition": None,  # root-level
    "IITState": None,  # root-level
    "ImageModality": "lightweight",
    "InertiaHealth": "cognitive",
    "InertiaProfile": "cognitive",
    "InertiaSource": "cognitive",
    "InferenceResult": "kg",
    "InferenceStep": "kg",
    "InferenceType": "kg",
    "InformationDiversityMonitor": "monitoring",
    "InsightStatus": "cognitive",
    "IntegralState": "feature",
    "IntegratedDecisionLayer": "decision",
    "IntegratedVerificationResult": "verification",
    "InteractionSystemInterface": "functional",
    "Intervention": None,  # root-level
    "IntrinsicMotivationSystem": None,  # root-level
    "KGConflictArbiter": "kg",
    "KGInferenceChain": "kg",
    "KGSlice": "kg",
    "KGSliceManager": "kg",
    "KGSliceOverlayQuery": "kg",
    "KGSliceStatus": "kg",
    "KGSourceLayerRegistry": "kg",
    "KnowledgeGraph": "kg",
    "KnowledgeSource": "web_learning",
    "KnowledgeTracer": "kg",
    "KnowledgeTriple": "web_learning",
    "LearningSession": None,  # root-level
    "LearningStrategy": None,  # root-level
    "LightweightCognitiveSystem": "lightweight",
    "LightweightKnowledgeBase": "lightweight",
    "LlamaCppEngine": "llama",
    "LlamaEngineStatus": "llama",
    "LlamaModelInfo": "llama",
    "MCTSNode": "thinking",
    "MCTSSearchResult": "thinking",
    "MIPSearcher": None,  # root-level
    "MarkovChainIntegration": None,  # root-level
    "MarkovChainManager": None,  # root-level
    "MarkovChainModel": None,  # root-level
    "MatrixTrackingCore": "tracker",
    "MemorySystem": "recursive_cognition",
    "MemorySystemInterface": "functional",
    "MetaCore": "recursive_cognition",
    "MetaLearningModulator": "meta",
    "MetaLearningState": "meta",
    "ModelIntegrationFlow": "integration",
    "ModuleManager": "functional",
    "MotivationType": None,  # root-level
    "NaturalLanguageDecoder": "cognitive",
    "Observation": "embodied",
    "OnlineLearner": "lightweight",
    "OpticalFlow": "lightweight",
    "OverlayResult": "kg",
    "PartitionSearchMethod": None,  # root-level
    "PerceptionLayer": "functional",
    "PhiComputer": None,  # root-level
    "PhysicalState": None,  # root-level
    "PhysicsConstraint": None,  # root-level
    "PhysicsLaw": None,  # root-level
    "PhysicsPriorSystem": None,  # root-level
    "PredictionConfidence": "cognitive",
    "PrincetonNatureAnalyzer": None,  # root-level
    "ProcessingResult": "lightweight",
    "QueryCandidate": None,  # root-level
    "QueryMode": "kg",
    "RealWebFetcher": "web_fetcher",
    "ReasoningChain": "thinking",
    "ReasoningStep": "thinking",
    "ReasoningType": "thinking",
    "Reflection": None,  # root-level
    "ReflectionEngine": None,  # root-level
    "ReflectionSignature": "cognitive",
    "CrossLayerSignatureComparator": "cognitive",
    "ResearchBreakthrough": None,  # root-level
    "ResearchCategory": "research",
    "ResearchFinding": "research",
    "ResearchIntegrationEngine": "research",
    "ResponseComposer": None,  # root-level
    "ResponseTone": None,  # root-level
    "RestorePoint": "time",
    "RootCauseAnalysis": None,  # root-level
    "RootCauseType": None,  # root-level
    "ScriptGenerationEngine": "cognitive",
    "ScriptGenerator": "self",
    "SelfGeneratedAvatar": "self",
    "SelfObservationBridge": "self",
    "SelfProgrammingExecutor": "self",
    "SelfProgrammingModule": "self",
    "SelfReflectingExecutor": None,  # root-level
    "SelfSupervisedTrainer": "lightweight",
    "SemanticIntentMatcher": "intent",
    "SensorType": "embodied",
    "Severity": "cognitive",
    "SharedExperience": "embodied",
    "SimplifiedWorldModel": "world_model",
    "SimulatedPerception": "emergent",
    "SliceComposer": "slice",
    "SliceManager": "slice",
    "SliceManagerState": "slice",
    "SliceStorage": "slice",
    "SliceType": "slice",
    "SnapDiffMode": "weight",
    "SnapshotTier": "weight",
    "SourceLayer": "kg",
    "SourceTrust": "kg",
    "SourceType": "kg",
    "SpatialAxisManager": "spatial",
    "SpatialGrid": "spatial",
    "SpatiotemporalCognitiveAxis": "spatial",
    "SyntheticDataGenerator": "lightweight",
    "SystemModule": "research",
    "TYPO_MAP": "intent",
    "TaskScheduler": None,  # root-level
    "TextNormalizer": "intent",
    "TieredMemory": None,  # root-level
    "TimeAxis": "spatial",
    "TimeAxisManager": "time",
    "TimeCoordinateEngine": "time",
    "TimeExpression": None,  # root-level
    "TimeSlot": "spatial",
    "TimeTravelEngine": "time",
    "TimeValidity": "time",
    "TimedKnowledge": "time",
    "ToolSignature": None,  # root-level
    "TrackerInitializer": "tracker",
    "TraditionalVision": "lightweight",
    "TransformerPaintingClosedLoop": "painting",
    "TravelMode": "time",
    "TravelRecord": "time",
    "UnifiedWorldModelEnhanced": "world_model",
    "ValueSystemInterface": "functional",
    "VerificationCognitiveState": "verification",
    "VerificationIntegrationMode": "verification",
    "VerificationIntegrator": "verification",
    "VerificationLineType": "verification",
    "VerificationResult": "verification",
    "VideoSourceDiscovery": "learning",
    "VulnerabilityReport": "cognitive",
    "VulnerabilityType": "cognitive",
    "WebLearningEngine": "web_learning",
    "WebLearningEvent": "web_learning",
    "WebLearningStatus": "web_learning",
    "WebLearningStorage": "web_learning",
    "WeightSnapshot": "weight",
    "WeightSnapshotManager": "weight",
    "WorldModelInterface": "functional",
    "create_autonomous_evaluation_system": "evaluation",
    "create_cognitive_branch_predictor": "cognitive",
    "create_config": "world_model",
    "create_decision_pipeline": "decision",
    "create_integrated_cognition_system": "verification",
    "create_integrated_decision_layer": "decision",
    "create_model_integration_flow": "integration",
    "create_observation": "world_model",
    "create_prediction": "world_model",
    "create_spatial_grid": "spatial",
    "create_time_axis": "time",
    "create_verification_result": "verification",
    "demo_spatiotemporal": "spatial",
    "get_module_manager": "functional",
    "get_spatial_grid": "spatial",
    "get_time_axis": "time",
    "prev_slice_end": "kg",
    "random_offset": "self",
    "active_learning": "learning",
    "simple_demo": "embodied",
    "test_lightweight_system": "lightweight",
}

def __getattr__(name):
    if name in _SYM_TO_SUBPKG:
        import importlib
        sub = _SYM_TO_SUBPKG[name]
        if sub is None:
            # root-level: 需要搜索各根模块文件
            import glob, os
            here = os.path.dirname(__file__)
            for fname in os.listdir(here):
                if fname.endswith(".py") and fname != "__init__.py":
                    mod_name = fname[:-3]
                    try:
                        mod = importlib.import_module(f".{mod_name}", __name__)
                        if hasattr(mod, name):
                            val = getattr(mod, name)
                            globals()[name] = val
                            return val
                    except Exception:
                        continue
            raise AttributeError(f"module {__name__} has no attribute {name}")
        mod = importlib.import_module(f".{sub}", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__} has no attribute {name}")

__all__ = list(_SYM_TO_SUBPKG.keys())
