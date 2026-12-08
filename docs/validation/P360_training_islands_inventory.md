# P360 — L4_1_models 训练孤岛清单

> 生成时间：2026-09-22
> 总文件数：58
> 有 Trainer 类：6
> 已标记 deprecated：6

## 一、有独立 Trainer 类的文件（P0 优先迁移）

| 文件 | backward | optimizer.step | zero_grad | 合计 | 已deprecated |
|------|----------|----------------|-----------|------|-------------|
| `src/common/L4_1_models/snn/learning/trainer.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/transformer/complete/training/system.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/transformer/main/lm/trainer.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/cognitive/painting/imagination_trainer.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/cognitive/avatar/evolution/trainer.py` | 0 | 0 | 0 | 0 | ❌ |
| `src/common/L4_1_models/components/cognitive/self/supervised/trainer.py` | 0 | 0 | 0 | 0 | ✅ |

## 二、有独立训练循环但无 Trainer 类的文件（P1 迁移）

| 文件 | backward | optimizer.step | zero_grad | 合计 | 已deprecated |
|------|----------|----------------|-----------|------|-------------|
| `src/common/L4_1_models/neural/brain_core.py` | 4 | 4 | 5 | 13 | ❌ |
| `src/common/L4_1_models/multimodal/alignment_engine.py` | 2 | 2 | 2 | 6 | ❌ |
| `src/common/L4_1_models/vision/generative/vision/encoder.py` | 3 | 1 | 1 | 5 | ❌ |
| `src/common/L4_1_models/hilbert/consciousness_space.py` | 2 | 1 | 1 | 4 | ❌ |
| `src/common/L4_1_models/matrix/variants/multimodal.py` | 2 | 1 | 1 | 4 | ❌ |
| `src/common/L4_1_models/sensory/encoder_alignment.py` | 2 | 1 | 1 | 4 | ❌ |
| `src/common/L4_1_models/snn/architectures/spiking_cnn.py` | 2 | 1 | 1 | 4 | ❌ |
| `src/common/L4_1_models/cerebellum/cmac.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/decision/execution/loop.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/dream/core.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/hilbert/extended.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/knowledge/local_store/local_knowledge_store.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/liquid/variants/coordination.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/liquid/variants/horizontal.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/liquid/variants/neurons.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/liquid/variants/vertical.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/matrix/matrix_consciousness_mixin.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/matrix/matrix_e2e_train_mixin.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/matrix/train_mixin.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/neural/cerebellum.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/neural/network.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/reinforcement_learning/unified_rl.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/sensory/auditory_attention_gate.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/sensory/prosody_intent.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/sensory/speaker_embedding.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/snn/processor.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/transformer/cognitive/world/transformer.py` | 1 | 1 | 1 | 3 | ❌ |
| `src/common/L4_1_models/vision/adapter_dual_camera_learner.py` | 1 | 1 | 1 | 3 | ✅ |
| `src/common/L4_1_models/world_model/core/base_model.py` | 1 | 1 | 1 | 3 | ✅ |
| `src/common/L4_1_models/cognitive/vla/core.py` | 2 | 0 | 0 | 2 | ❌ |
| `src/common/L4_1_models/emotion/amygdala.py` | 0 | 1 | 1 | 2 | ❌ |
| `src/common/L4_1_models/neural/unified_neural_network.py` | 2 | 0 | 0 | 2 | ❌ |
| `src/common/L4_1_models/neural/learning/distillation.py` | 2 | 0 | 0 | 2 | ❌ |
| `src/common/L4_1_models/sensory/vision_encoder.py` | 2 | 0 | 0 | 2 | ❌ |
| `src/common/L4_1_models/transformer/variants/hermes.py` | 2 | 0 | 0 | 2 | ❌ |
| `src/common/L4_1_models/vision/dual_camera_learner.py` | 0 | 1 | 1 | 2 | ✅ |
| `src/common/L4_1_models/cognitive/engine/graph.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/cognitive/language/generator.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/hilbert/matrix_bridge.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/matrix/matrix_multimodal_mixin.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/multimodal/fusion/multimodal_real_data_trainable_component.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/neural/neurotransmitter_systems.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/neural/special/motor_cortex.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/neural/subspace/universal.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/snn/architectures/spiking_rnn.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/snn/learning/synaptic_plasticity.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/transformer/four/head/compat.py` | 1 | 0 | 0 | 1 | ✅ |
| `src/common/L4_1_models/transformer/variants/deep_stack.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/transformer/variants/language_hub.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/transformer/variants/modular_attention.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/world_model/models/unified.py` | 1 | 0 | 0 | 1 | ❌ |
| `src/common/L4_1_models/world_model/models/lecun/world/model.py` | 1 | 0 | 0 | 1 | ✅ |
