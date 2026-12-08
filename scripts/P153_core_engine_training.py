"""P153: 使用核心引擎WholeBrainTrainingEngine进行训练验证
只调用核心引擎API，不重复实现训练逻辑（P145合规）
"""
import sys
sys.path.insert(0, 'src')
import torch
import time
import json

print("=" * 60)
print("P153 核心引擎训练验证（WholeBrainTrainingEngine）")
print("=" * 60)

# 1. 初始化核心引擎
print("\n[1/6] 初始化核心引擎...")
from common.L4_0_engines.training.whole_brain.training_engine import WholeBrainTrainingEngine

# P327: 配置路径优先走配置路由，路由不可用时降级为项目内相对路径
try:
    from common.L3_0_base.config.config_router import get_config_path
    _cfg_path = get_config_path("unified_training", required=False) \
        or "configs/services/training/unified_training.yaml"
except Exception:  # noqa: BLE001 — L8
    _cfg_path = "configs/services/training/unified_training.yaml"

engine = WholeBrainTrainingEngine(
    orchestrator=None,  # 薄入口模式
    config_path=_cfg_path,
    device="xpu"
)
print("  ✅ 核心引擎初始化完成")

# 2. 构建统一优化器
print("\n[2/6] 构建统一优化器...")
success = engine.build_optimizer()
print(f"  优化器构建: {'成功' if success else '失败'}")

# 3. 准备语料
print("\n[3/6] 准备语料...")
corpus = [
    "天道系统是一个具身全脑认知意识模型",
    "它运行在笔记本电脑和手机等终端设备上",
    "模型包含二十二个脑区协同工作",
    "语言区域使用四头Transformer架构",
    "全脑训练需要统一的计算图",
    "梯度流动是训练有效的关键",
    "多模态对齐让概念语义图像声音统一",
    "意识是神经网络动态聚合的体现",
    "学习是推理和训练的循环过程",
    "传感器数据从系统层传递到模型",
    "视觉区域处理摄像头传入的画面",
    "听觉区域处理麦克风传入的声音",
    "全脑模型最终训练出一份完整权重",
    "人工智能是计算机科学的分支",
    "机器学习是实现人工智能的方法",
    "深度学习是机器学习的子集",
    "神经网络是深度学习的基础",
    "Transformer是当前主流架构",
    "注意力机制是Transformer的核心",
    "卷积神经网络提取图像特征",
]
print(f"  语料句子数: {len(corpus)}")

# 4. 运行核心引擎训练
print("\n[4/6] 运行核心引擎训练（100步）...")
losses = []
start_time = time.time()

for step in range(100):
    text = corpus[step % len(corpus)]
    result = engine.train_step(text=text)
    loss = result.get("loss", 0.0)
    losses.append(loss)
    
    if (step + 1) % 20 == 0:
        elapsed = time.time() - start_time
        print(f"    Step {step+1:3d}: loss={loss:.4f}, elapsed={elapsed:.1f}s")

total_time = time.time() - start_time

# 5. 结果分析
print("\n[5/6] 结果分析...")
valid_losses = [l for l in losses if l > 0]
print(f"  总时间: {total_time:.2f}s ({total_time/60:.1f}分钟)")
print(f"  有效步数: {len(valid_losses)}/{len(losses)}")
if valid_losses:
    print(f"  初始loss: {valid_losses[0]:.4f}")
    print(f"  最终loss: {valid_losses[-1]:.4f}")
    if valid_losses[0] > 0:
        print(f"  loss下降率: {(valid_losses[0]-valid_losses[-1])/valid_losses[0]*100:.2f}%")
    print(f"  平均loss: {sum(valid_losses)/len(valid_losses):.4f}")

# 6. 检查核心引擎状态
print("\n[6/6] 检查核心引擎状态...")
print(f"  当前阶段: {engine._current_phase}")
print(f"  全局步数: {engine._global_step}")
print(f"  优化器: {'已构建' if engine.optimizer else '未构建'}")
print(f"  全脑隔离: {engine._wb_quarantined}")
print(f"  全脑失败连续: {engine._wb_fail_streak}")

# 保存结果
results = {
    "engine": "WholeBrainTrainingEngine",
    "training_losses": losses,
    "valid_steps": len(valid_losses),
    "total_time": total_time,
    "initial_loss": valid_losses[0] if valid_losses else None,
    "final_loss": valid_losses[-1] if valid_losses else None,
    "loss_drop_rate": (valid_losses[0]-valid_losses[-1])/valid_losses[0]*100 if valid_losses and valid_losses[0] > 0 else None,
    "current_phase": engine._current_phase,
    "global_step": engine._global_step,
    "wb_quarantined": engine._wb_quarantined,
    "wb_fail_streak": engine._wb_fail_streak,
}

with open("docs/validation/P153_core_engine_training.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n  结果已保存: docs/validation/P153_core_engine_training.json")

print("\n" + "=" * 60)
print("核心引擎训练验证完成")
print("=" * 60)
