# -*- coding: utf-8 -*-
"""
# ⚠️ [P360] DEPRECATED — 训练孤岛，已废弃
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 组件只需实现 TrainableComponent.train_step() 接口
# 本文件仅保留用于历史参考，将在后续版本删除

complete_training_system.py
完整训练和验证系统：整合所有优化进行端到端验证

[P1043 §4.3.4 批次三静态复核] 本文件 26 处 print 分布（生产 train_step 路径零 print）：
  - 8 处位于文件尾 `if __name__ == "__main__":` 块（脚本入口验证，import 下不触发）；
  - 8 处位于 CompleteTrainer.fit()（离线消融 epoch 循环；生产只调 train_step，
    fit/train_epoch 真实调用方仅 AblationStudy.run()，见 P908 §十九 / P1041:1269）；
  - 10 处位于 AblationStudy.run()/print_results()（脚本侧类，仅 main 块实例化）。
  全部不在生产调用链；本批不删除/不迁移（归档孤岛，类被 registry 条目与回落实例化引用）。
"""
from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # [P494] CompleteTrainer 继承但未导入→NameError
from common.L1_0_definitions.trainer_types import TrainStepResult  # [P494] train_step 注解引用但未导入→NameError

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
_logger = logging.getLogger(__name__)

# 导入优化版四头注意力
try:
    from common.L4_1_models.transformer.final.optimized.attention import (
        FinalOptimizedFourHeadAttention,
        IntentTrainingConfig,
        WeightBalancingConfig,
        WeightBalancingStrategy,
        ImprovedReflectionEngine
    )
except ImportError as e:
    _logger.debug("system 执行失败: %s", e)
    try:
        from .final.optimized.final_optimized_attention import (
            FinalOptimizedFourHeadAttention,
            IntentTrainingConfig,
            WeightBalancingConfig,
            WeightBalancingStrategy,
            ImprovedReflectionEngine
        )
    except ImportError as e:
        _logger.debug("system 执行失败: %s", e)
        from common.L4_1_models.transformer.final.optimized.attention import ImprovedReflectionEngine
        FinalOptimizedFourHeadAttention = None
        IntentTrainingConfig = None
        WeightBalancingConfig = None
        WeightBalancingStrategy = None


# 设备智能分配：按硬件设施自动选择，不再固定 CPU/GPU
try:
    from common.L2_0_tools.hardware.device_role import resolve_device_default
except Exception as e:  # pragma: no cover — L8
    _logger.warning("system 执行失败: %s", e)
    def resolve_device_default(explicit, role_path, default="cpu"):  # type: ignore
        return explicit if explicit is not None else default


# 简单的数据集生成器（用于演示）
class CausalReasoningDataset(BaseModule):
    def __init__(self, num_samples=100, seq_len=15, vocab_size=500):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.samples = self._generate_samples()
    
    def _generate_samples(self):
        samples = []
        for i in range(self.num_samples):
            # 模拟因果句子对
            premise = torch.randint(0, self.vocab_size, (self.seq_len,))
            hypothesis = torch.randint(0, self.vocab_size, (self.seq_len,))
            
            # 随机标签（0=非因果，1=因果）
            label = 1 if i % 2 == 0 else 0
            
            samples.append({
                'premise': premise,
                'hypothesis': hypothesis,
                'label': torch.tensor(label),
                'causal_pairs': [(3, 7), (8, 12)] if label == 1 else []
            })
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]
    
    def collate_fn(self, batch):
        premises = torch.stack([item['premise'] for item in batch])
        hypotheses = torch.stack([item['hypothesis'] for item in batch])
        labels = torch.stack([item['label'] for item in batch])
        
        # 拼接
        x = torch.cat([premises, hypotheses], dim=1)
        return x, labels


# 简单的分类头部
class CausalReasoningModel(nn.Module):
    def __init__(self, attention_model, vocab_size=500, d_model=128):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.attention_model = attention_model
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, 2)
        )
    
    def forward(self, x, consciousness_state=None, reflection_bias=None, return_loss=False):
        batch_size, seq_len = x.size()
        
        emb = self.embedding(x)
        
        attn_out, info = self.attention_model(
            emb,
            consciousness_state=consciousness_state,
            reflection_bias=reflection_bias,
            return_loss=return_loss
        )
        
        # 取 [CLS] 或者平均
        cls_out = attn_out.mean(dim=1)
        
        logits = self.classifier(cls_out)
        
        return logits, info


# 完整的训练器
class CompleteTrainer(BaseTrainableComponent, BaseModule):
    """[P297 定位] 验证阶段消融实验训练器（持外部 model + 自建 Adam + train_epoch 循环）。
    本文件是 __main__ 验证脚本（AblationStudy），CompleteTrainer 仅供端到端验证使用。
    [P346 改造] 新增 train_step() 统一训练接口，消融实验逻辑保留为过渡期方法。
    全脑统一训练由 WholeBrainTrainingEngine 负责。
    """

    def get_component_name(self) -> str:
        return "complete_transformer"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：Transformer 语言建模损失

        batch 键名：
          - input_ids: 输入 token [B, T]
          - labels: 目标 token [B, T]
        """
        input_ids = batch.get("input_ids")
        labels = batch.get("labels")
        if input_ids is None or labels is None:
            return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})

        # 前向计算
        outputs = self.model(input_ids)
        loss = F.cross_entropy(outputs.view(-1, outputs.size(-1)), labels.view(-1))

        return TrainStepResult(loss=loss, metrics={"lm_loss": float(loss.item())})
    def __init__(
        self,
        model,
        learning_rate=5e-4,
        device=None,
        name: str = None,
    ):
        # [P494 三十七轮] 必须先调 super().__init__()（nn.Module/BaseTrainableComponent 初始化），
        # 否则 L168 self.model=... 报 "cannot assign module before Module.__init__() call"
        super().__init__()
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self.device = resolve_device_default(device, "training.complete_trainer")
        self.model = model.to(self.device)
        
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 'max', patience=3, factor=0.5
        )
        
        self.reflection_engine = ImprovedReflectionEngine()
        self.train_history = []
        self.val_history = []
    
    def train_epoch(self, train_loader, consciousness_state=None):
        # [P360] 训练孤岛废弃警告：此方法含独立backward/optimizer.step
        # 所有训练应通过 WholeBrainTrainingEngine 统一计算图
        # 迁移方案：实现 TrainableComponent.train_step(batch, global_step) -> TrainStepResult
        import warnings as _w
        _w.warn(f"[P360] {self.__class__.__name__}.{__import__('sys')._getframe().f_code.co_name}() 是训练孤岛（含独立backward），应迁移到 WholeBrainTrainingEngine 统一训练", DeprecationWarning, stacklevel=2)
        self.model.train()
        total_loss = 0
        total_acc = 0
        total_count = 0
        
        for x, y in train_loader:
            x = x.to(self.device)
            y = y.to(self.device)
            
            self.optimizer.zero_grad()
            
            logits, info = self.model(
                x,
                consciousness_state=consciousness_state,
                return_loss=True
            )
            
            classification_loss = F.cross_entropy(logits, y)
            total_loss_val = classification_loss
            
            # 加入对比损失
            if 'intent_loss' in info:
                total_loss_val += info['intent_loss']
            
            total_loss_val.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            preds = logits.argmax(dim=-1)
            acc = (preds == y).float().mean()
            
            total_loss += total_loss_val.item() * len(y)
            total_acc += acc.item() * len(y)
            total_count += len(y)
        
        avg_loss = total_loss / total_count if total_count > 0 else 0
        avg_acc = total_acc / total_count if total_count > 0 else 0
        
        return avg_loss, avg_acc
    
    def validate(self, val_loader, consciousness_state=None, use_reflection=False):
        self.model.eval()
        total_acc = 0
        total_count = 0
        
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                
                reflection_bias = None
                if use_reflection and self.reflection_engine.reflection_history:
                    # 使用最近的反思
                    last_reflection = self.reflection_engine.reflection_history[-1]
                    reflection_bias = last_reflection.get('reflection_bias')
                
                logits, _ = self.model(
                    x,
                    consciousness_state=consciousness_state,
                    reflection_bias=reflection_bias
                )
                
                preds = logits.argmax(dim=-1)
                acc = (preds == y).float().mean()
                
                total_acc += acc.item() * len(y)
                total_count += len(y)
        
        avg_acc = total_acc / total_count if total_count > 0 else 0
        return avg_acc
    
    def fit(
        self,
        train_loader,
        val_loader,
        epochs=10,
        consciousness_state=None
    ):
        """[P908] 端到端 epoch 训练循环。

        历史命名冲突：本方法原名 ``train``，覆盖了 ``nn.Module.train(mode=True)``
        的 PyTorch 标准语义。统一编排器 ``TrainerRegistry.train()`` 按惯例无参
        调用每个注册组件的 ``.train()`` 以切换训练/评估模式，撞上本方法的
        ``(train_loader, val_loader)`` 必填签名 → ``TypeError: missing 2 required
        positional arguments`` → unified_forward 全程短路、loss=None、backward
        跳过、mode 降级 engine_placeholder。改名为 ``fit`` 后，nn.Module.train
        恢复默认行为（切训练模式），端到端训练循环逻辑保留于此。
        """
        print("="*70)
        print("🚀 开始完整训练")
        print("="*70)
        
        best_acc = 0
        
        for epoch in range(epochs):
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, consciousness_state)
            
            # 验证
            val_acc_no_reflection = self.validate(val_loader, consciousness_state, use_reflection=False)
            val_acc_with_reflection = self.validate(val_loader, consciousness_state, use_reflection=True)
            
            # 更新历史
            self.train_history.append({'epoch': epoch, 'loss': train_loss, 'acc': train_acc})
            self.val_history.append({
                'epoch': epoch,
                'acc_no_reflection': val_acc_no_reflection,
                'acc_with_reflection': val_acc_with_reflection
            })
            
            # 学习率调度
            self.scheduler.step(val_acc_no_reflection)
            
            # 保存最佳
            if val_acc_no_reflection > best_acc:
                best_acc = val_acc_no_reflection
            
            # 打印
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"   Train Loss: {train_loss:.4f}, Acc: {train_acc:.2%}")
            print(f"   Val Acc (no reflection): {val_acc_no_reflection:.2%}")
            print(f"   Val Acc (with reflection): {val_acc_with_reflection:.2%}")
        
        print(f"\n✅ 训练完成！最佳准确率: {best_acc:.2%}")
        return best_acc


# 消融实验比较
class AblationStudy(BaseModule):
    def __init__(self, device=None):
        self.device = resolve_device_default(device, "training.complete_trainer")
        self.results = {}
    
    def create_configs(self):
        configs = [
            {
                'name': 'Baseline (only QKV)',
                'use_intent': False,
                'use_reflection': False,
                'use_entropy': False,
                'intent_weight': 0.0
            },
            {
                'name': 'Only Reflection',
                'use_intent': False,
                'use_reflection': True,
                'use_entropy': False,
                'intent_weight': 0.0
            },
            {
                'name': 'Only Intent (no balance)',
                'use_intent': True,
                'use_reflection': False,
                'use_entropy': False,
                'intent_weight': 0.1
            },
            {
                'name': 'Final Optimized (complete)',
                'use_intent': True,
                'use_reflection': True,
                'use_entropy': True,
                'intent_weight': 0.3
            }
        ]
        return configs
    
    def run(self, num_epochs=5):
        print("="*70)
        print("🔬 开始消融实验")
        print("="*70)
        
        configs = self.create_configs()
        
        dataset = CausalReasoningDataset(num_samples=100)
        train_size = int(0.8 * len(dataset))
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, len(dataset) - train_size]
        )
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=8, shuffle=True, collate_fn=dataset.collate_fn
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=8, shuffle=False, collate_fn=dataset.collate_fn
        )
        
        for config in configs:
            print(f"\n{'='*60}")
            print(f"实验: {config['name']}")
            print('='*60)
            
            intent_config = IntentTrainingConfig(
                lambda_intent=0.2 if config['use_intent'] else 0.0,  # 降低对比损失权重以提高稳定性
                temperature=0.1,  # 提高温度以避免梯度爆炸
                margin=0.3,  # 降低 margin
                use_entropy=config['use_entropy']
            )

            weight_config = WeightBalancingConfig(
                strategy=WeightBalancingStrategy.HYBRID if config['use_intent'] else WeightBalancingStrategy.FIXED,
                base_intent_weight=config['intent_weight'],
                min_intent_weight=0.05,  # 降低最小权重
                max_intent_weight=0.5   # 降低最大权重
            )
            
            attention_model = FinalOptimizedFourHeadAttention(
                d_model=128, d_k=16, num_heads=8,
                intent_config=intent_config,
                weight_config=weight_config
            )
            
            model = CausalReasoningModel(attention_model)
            trainer = CompleteTrainer(model, device=self.device)
            
            best_acc = trainer.fit(
                train_loader, val_loader,
                epochs=num_epochs,
                consciousness_state=torch.tensor([[0.7, 0.3, 0.7]])
            )
            
            self.results[config['name']] = best_acc
        
        # 打印最终结果
        self.print_results()
        return self.results
    
    def print_results(self):
        print("\n" + "="*70)
        print("📊 消融实验结果汇总")
        print("="*70)
        
        for name, acc in self.results.items():
            print(f"{name:<45} {acc:.2%}")


if __name__ == "__main__":
    print("="*70)
    print("🏗️ 完整训练和验证系统")
    print("="*70)
    
    # 1. 简单的模型测试
    print("\n🧪 1. 快速测试最终优化版...")
    intent_config = IntentTrainingConfig(
        lambda_intent=0.5,
        use_entropy=True
    )
    weight_config = WeightBalancingConfig(
        strategy=WeightBalancingStrategy.HYBRID,
        base_intent_weight=0.3
    )
    attention_model = FinalOptimizedFourHeadAttention(
        d_model=128, d_k=16, num_heads=8,
        intent_config=intent_config, weight_config=weight_config
    )
    
    x = torch.randn(2, 15, 128)
    cs = torch.tensor([[0.7, 0.3, 0.7]])
    output, info = attention_model(x, consciousness_state=cs, return_loss=True)
    print("✅ 快速测试通过！")
    
    # 2. 消融实验
    print("\n" + "="*70)
    print("🔬 运行消融实验...")
    study = AblationStudy(device='cpu')
    results = study.run(num_epochs=3)
    
    print("\n🎉 完整训练和验证系统执行完成！")
