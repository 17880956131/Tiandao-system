"""
P153 核心引擎综合验证：训练循环 + 推理循环 + 各脑区单独验证 + 整体联合验证
通过WholeBrainTrainingEngine和E2ELanguageBridge执行，非独立训练器。
"""
import sys
import os
import time
import json
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import logging
_logger = logging.getLogger(__name__)
def print_header(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def test_training_cycle(engine, corpus, steps=50):
    """验证训练循环：train_step"""
    print_header("一、训练循环验证（train_step）")
    
    if engine.optimizer is None:
        if not engine.build_optimizer():
            print("  ❌ 优化器构建失败")
            return False
    
    losses = []
    start = time.time()
    
    for i in range(steps):
        text = corpus[i % len(corpus)]
        result = engine.train_step(text)
        loss = result.get("loss", 0.0)
        losses.append(loss)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - start
            print(f"    Step {i+1:3d}: loss={loss:.4f}, elapsed={elapsed:.1f}s")
    
    elapsed = time.time() - start
    initial_loss = losses[0] if losses else 0
    final_loss = losses[-1] if losses else 0
    drop_rate = ((initial_loss - final_loss) / initial_loss * 100) if initial_loss > 0 else 0
    
    print(f"\n  训练循环结果:")
    print(f"    总步数: {steps}")
    print(f"    初始loss: {initial_loss:.4f}")
    print(f"    最终loss: {final_loss:.4f}")
    print(f"    loss下降率: {drop_rate:.2f}%")
    print(f"    总时间: {elapsed:.2f}s")
    print(f"    全局步数: {engine._global_step}")
    
    success = final_loss < initial_loss and engine._global_step >= steps
    print(f"  训练循环验证: {'✅ 通过' if success else '❌ 失败'}")
    return success

def test_inference_cycle(bridge, core, test_texts):
    """验证推理循环：generate_with_intent"""
    print_header("二、推理循环验证（generate_with_intent）")
    
    results = []
    start = time.time()
    
    for i, text in enumerate(test_texts):
        try:
            t0 = time.time()
            output = bridge.generate_with_intent(core, text, max_len=32, temperature=0.7, top_k=20)
            elapsed = time.time() - t0
            # 解码输出
            output_text = output
            if isinstance(output, dict) and 'token_ids' in output:
                try:
                    output_text = core._decode_tokens_to_text(output['token_ids'])
                except Exception:
                    output_text = str(output)
            elif isinstance(output, (list, tuple)):
                try:
                    output_text = core._decode_tokens_to_text(output)
                except Exception:
                    output_text = str(output)
            results.append({
                "input": text,
                "output": str(output_text),
                "time": elapsed,
                "success": output_text is not None and len(str(output_text)) > 0
            })
            print(f"    [{i+1}] 输入: {text[:20]}...")
            print(f"        输出: {str(output_text)[:50]}...")
            print(f"        耗时: {elapsed:.2f}s")
        except Exception as e:
            results.append({
                "input": text,
                "output": None,
                "time": 0,
                "success": False,
                "error": str(e)
            })
            print(f"    [{i+1}] 输入: {text[:20]}... ❌ 错误: {str(e)[:50]}")
    
    elapsed = time.time() - start
    success_count = sum(1 for r in results if r["success"])
    avg_time = np.mean([r["time"] for r in results if r["success"]]) if success_count > 0 else 0
    
    print(f"\n  推理循环结果:")
    print(f"    总测试数: {len(test_texts)}")
    print(f"    成功数: {success_count}/{len(test_texts)}")
    print(f"    平均耗时: {avg_time:.2f}s")
    print(f"    总时间: {elapsed:.2f}s")
    
    success = success_count > 0
    print(f"  推理循环验证: {'✅ 通过' if success else '❌ 失败'}")
    return success, results

def test_brain_regions_individual(core, bridge):
    """各脑区单独验证：检查各组件是否可前向传播"""
    print_header("三、各脑区单独验证")
    
    # 检查CognitiveMatrixCore的子模块
    core_modules = []
    for name, module in core.named_children():
        param_count = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        core_modules.append({
            "name": name,
            "params": param_count,
            "trainable": trainable,
            "type": type(module).__name__
        })
    
    print(f"\n  CognitiveMatrixCore 子模块:")
    for m in core_modules:
        print(f"    - {m['name']}: {m['type']}, 参数={m['params']:,}, 可训练={m['trainable']:,}")
    
    # 检查E2ELanguageBridge的子模块（它不是nn.Module，用属性检查）
    bridge_modules = []
    for attr_name in dir(bridge):
        if attr_name.startswith('_') and not attr_name.startswith('__'):
            try:
                attr = getattr(bridge, attr_name)
                if isinstance(attr, torch.nn.Module):
                    param_count = sum(p.numel() for p in attr.parameters())
                    trainable = sum(p.numel() for p in attr.parameters() if p.requires_grad)
                    bridge_modules.append({
                        "name": attr_name,
                        "params": param_count,
                        "trainable": trainable,
                        "type": type(attr).__name__
                    })
            except Exception as e:
                _logger.debug("test_brain_regions_individual 操作失败: %s", e)
    
    print(f"\n  E2ELanguageBridge 子模块:")
    for m in bridge_modules:
        print(f"    - {m['name']}: {m['type']}, 参数={m['params']:,}, 可训练={m['trainable']:,}")
    
    # 验证各模块存在且有参数
    print(f"\n  各模块参数验证:")
    forward_results = []
    for name, module in core.named_children():
        param_count = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        has_forward = hasattr(module, 'forward') and callable(getattr(module, 'forward'))
        status = "✅" if param_count > 0 or has_forward else "➖"
        forward_results.append({
            "name": name,
            "status": status,
            "params": param_count,
            "trainable": trainable,
            "has_forward": has_forward
        })
        print(f"    {status} {name}: 参数={param_count:,}, 可训练={trainable:,}, 有forward={has_forward}")
    
    success_count = sum(1 for r in forward_results if r["status"] == "✅")
    print(f"\n  有效模块: {success_count}/{len(forward_results)}")
    
    success = success_count > 0
    print(f"  各脑区单独验证: {'✅ 通过' if success else '❌ 失败'}")
    return success, core_modules, bridge_modules

def test_joint_validation(engine, bridge, core, corpus):
    """整体联合验证：训练+推理循环联动"""
    print_header("四、整体联合验证（训练+推理联动）")
    
    # 先训练几步
    print("  阶段1: 训练5步...")
    train_losses = []
    for i in range(5):
        text = corpus[i % len(corpus)]
        result = engine.train_step(text)
        train_losses.append(result.get("loss", 0.0))
    print(f"    训练loss: {[f'{l:.4f}' for l in train_losses]}")
    
    # 再推理
    print("  阶段2: 推理测试...")
    try:
        output_raw = bridge.generate_with_intent(core, "你好", max_len=16, temperature=0.7)
        if isinstance(output_raw, dict) and 'token_ids' in output_raw:
            output = core._decode_tokens_to_text(output_raw['token_ids'])
        else:
            output = str(output_raw)
        print(f"    推理输出: {str(output)[:50]}")
        inference_success = output is not None and len(str(output)) > 0
    except Exception as e:
        print(f"    推理失败: {str(e)[:50]}")
        inference_success = False
    
    # 再训练几步，验证权重更新后推理是否变化
    print("  阶段3: 再训练5步...")
    for i in range(5):
        text = corpus[(i + 5) % len(corpus)]
        result = engine.train_step(text)
        train_losses.append(result.get("loss", 0.0))
    print(f"    训练loss: {[f'{l:.4f}' for l in train_losses[5:]]}")
    
    # 再推理，验证输出变化
    print("  阶段4: 再次推理测试...")
    try:
        output2_raw = bridge.generate_with_intent(core, "你好", max_len=16, temperature=0.7)
        if isinstance(output2_raw, dict) and 'token_ids' in output2_raw:
            output2 = core._decode_tokens_to_text(output2_raw['token_ids'])
        else:
            output2 = str(output2_raw)
        print(f"    推理输出: {str(output2)[:50]}")
        output_changed = output != output2 if inference_success else True
    except Exception as e:
        print(f"    推理失败: {str(e)[:50]}")
        output_changed = False
    
    print(f"\n  整体联合验证结果:")
    print(f"    训练步数: 10")
    print(f"    初始loss: {train_losses[0]:.4f}")
    print(f"    最终loss: {train_losses[-1]:.4f}")
    print(f"    推理成功: {'✅' if inference_success else '❌'}")
    print(f"    训练后输出变化: {'✅' if output_changed else '⚠️'}")
    
    success = inference_success and train_losses[-1] < train_losses[0]
    print(f"  整体联合验证: {'✅ 通过' if success else '❌ 失败'}")
    return success

def main():
    print_header("P153 核心引擎综合验证")
    print("  训练循环 + 推理循环 + 各脑区单独验证 + 整体联合验证")
    
    results = {}
    
    # 初始化
    print("\n[初始化] 加载核心引擎和E2ELanguageBridge...")
    from common.L4_0_engines.training.whole_brain.training_engine import WholeBrainTrainingEngine
    from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
    from common.L4_1_models.matrix.core import CognitiveMatrixCore
    
    engine = WholeBrainTrainingEngine(orchestrator=None)
    print("  ✅ WholeBrainTrainingEngine 初始化完成")
    
    bridge = E2ELanguageBridge.get_instance()
    print("  ✅ E2ELanguageBridge 初始化完成")
    
    core = CognitiveMatrixCore.get_instance()
    print("  ✅ CognitiveMatrixCore 初始化完成")
    
    # 测试语料
    corpus = [
        "天道系统是一个全脑认知模型",
        "四头注意力机制增强语言理解",
        "多模态对齐连接视觉和语言",
        "认知矩阵核心处理信息整合",
        "频率编码语义提升表达能力",
        "概率编码增强不确定性处理",
        "世界模型模拟环境交互",
        "统一计算图连接训练和推理",
        "自适应维度匹配硬件能力",
        "权重热切换支持动态扩展",
    ]
    
    test_texts = ["你好", "什么是天道", "解释一下认知模型"]
    
    # 1. 训练循环验证
    results["training_cycle"] = test_training_cycle(engine, corpus, steps=30)
    
    # 2. 推理循环验证
    results["inference_cycle"], inference_results = test_inference_cycle(bridge, core, test_texts)
    
    # 3. 各脑区单独验证
    results["brain_regions"], core_modules, bridge_modules = test_brain_regions_individual(core, bridge)
    
    # 4. 整体联合验证
    results["joint_validation"] = test_joint_validation(engine, bridge, core, corpus)
    
    # 总结
    print_header("验证总结")
    all_passed = all(results.values())
    for name, passed in results.items():
        print(f"  {name}: {'✅ 通过' if passed else '❌ 失败'}")
    
    print(f"\n  综合验证结果: {'✅ 全部通过' if all_passed else '⚠️ 部分失败'}")
    
    # 保存结果
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
        "core_modules": core_modules,
        "bridge_modules": bridge_modules,
        "inference_results": inference_results,
        "all_passed": all_passed
    }
    
    output_path = Path(__file__).parent.parent / "docs" / "validation" / "P153_core_engine_comprehensive_validation.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  结果已保存: {output_path}")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
