# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
[P155 多模态对齐]
用语言作为桥梁的三模态对齐模块
实现视觉→语言→听觉的对齐流程，统一多模态自监督损失函数

核心思想：
  视觉图像 → 视觉特征 → 共享语义空间 ← 语言特征 ← 文本
                    ↓
              听觉特征 ← 声音

语言是连接视觉和听觉的语义桥梁：
  - 看到猫 → 生成文本"猫" → 关联到猫叫的声音
  - 不同模态通过语言在共享语义空间中对齐
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

_logger = logging.getLogger(__name__)


def _stable_hard_target_ce(z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """数值稳定 hard-target CE（arXiv 2610.31642 式(5)(6)）。

    每样本 loss = log(1 + Σ_{j≠t} exp(z_j - z_t)) = softplus(LSE_{j≠t}(z_j - z_t))，
    log 空间用 torch.logsumexp（内部显式减 max），目标槽排除出 LSE。
    避免原生 softmax 路径在 margin ≳ 16.6 时 1+e^{-m} 舍入为 1.0、目标梯度归零
    （Softmax Collapse）。语义与 F.cross_entropy(hard label, mean) 一致；
    N==1（无负样本）时退化 0，与 F.cross_entropy 一致。
    """
    z = z.float()
    idx = torch.arange(z.shape[0], device=z.device)
    shifted = z - z[idx, labels].unsqueeze(-1)
    mask = torch.ones_like(shifted, dtype=torch.bool)
    mask[idx, labels] = False
    lse = torch.logsumexp(shifted.masked_fill(~mask, float("-inf")), dim=-1)
    return F.softplus(lse).mean()


class SharedSemanticSpace(nn.Module):
    """
    共享语义空间
    将视觉、语言、听觉特征投影到同一个语义空间
    """
    
    def __init__(self, visual_dim=128, language_dim=256, audio_dim=256, semantic_dim=256):
        """
        初始化共享语义空间
        
        Args:
            visual_dim: 视觉特征维度
            language_dim: 语言特征维度
            audio_dim: 听觉特征维度
            semantic_dim: 共享语义空间维度
        """
        super().__init__()
        
        self.semantic_dim = semantic_dim
        
        # 视觉特征投影到语义空间
        self.visual_projection = nn.Sequential(
            nn.Linear(visual_dim, semantic_dim),
            nn.LayerNorm(semantic_dim),
            nn.ReLU(),
            nn.Linear(semantic_dim, semantic_dim),
            nn.LayerNorm(semantic_dim)
        )
        
        # 语言特征投影到语义空间
        self.language_projection = nn.Sequential(
            nn.Linear(language_dim, semantic_dim),
            nn.LayerNorm(semantic_dim),
            nn.ReLU(),
            nn.Linear(semantic_dim, semantic_dim),
            nn.LayerNorm(semantic_dim)
        )
        
        # 听觉特征投影到语义空间
        self.audio_projection = nn.Sequential(
            nn.Linear(audio_dim, semantic_dim),
            nn.LayerNorm(semantic_dim),
            nn.ReLU(),
            nn.Linear(semantic_dim, semantic_dim),
            nn.LayerNorm(semantic_dim)
        )
        
        _logger.info("[多模态对齐] 共享语义空间初始化: visual_dim=%d, language_dim=%d, audio_dim=%d, semantic_dim=%d",
                    visual_dim, language_dim, audio_dim, semantic_dim)
    
    def project_visual(self, visual_features):
        """将视觉特征投影到语义空间"""
        return self.visual_projection(visual_features)
    
    def project_language(self, language_features):
        """将语言特征投影到语义空间"""
        return self.language_projection(language_features)
    
    def project_audio(self, audio_features):
        """将听觉特征投影到语义空间"""
        return self.audio_projection(audio_features)
    
    def forward(self, visual_features=None, language_features=None, audio_features=None):
        """
        前向传播：将各模态特征投影到语义空间
        
        Returns:
            dict: 包含各模态在语义空间中的特征
        """
        result = {}
        
        if visual_features is not None:
            result['visual_semantic'] = self.project_visual(visual_features)
        
        if language_features is not None:
            result['language_semantic'] = self.project_language(language_features)
        
        if audio_features is not None:
            result['audio_semantic'] = self.project_audio(audio_features)
        
        return result


class MultimodalAlignmentLoss(nn.Module):
    """
    多模态对齐损失
    用语言作为桥梁，实现视觉→语言→听觉的对齐
    """
    
    def __init__(self, temperature=0.07, alignment_weight=1.0):
        """
        初始化多模态对齐损失
        
        Args:
            temperature: 对比学习温度参数
            alignment_weight: 对齐损失权重
        """
        super().__init__()
        self.temperature = temperature
        self.alignment_weight = alignment_weight
    
    def contrastive_loss(self, features1, features2):
        """
        对比学习损失（InfoNCE）
        
        Args:
            features1: 模态1的特征 (batch_size, semantic_dim)
            features2: 模态2的特征 (batch_size, semantic_dim)
            
        Returns:
            torch.Tensor: 对比损失
        """
        batch_size = features1.shape[0]
        
        # 归一化特征
        features1 = F.normalize(features1, dim=-1)
        features2 = F.normalize(features2, dim=-1)
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features1, features2.T) / self.temperature
        
        # 正样本对：对角线元素
        # 负样本对：非对角线元素
        labels = torch.arange(batch_size, device=features1.device)
        
        # 双向对比损失
        # [arXiv 2610.31642 式(5)(6)] 数值稳定 CE，替代裸 F.cross_entropy
        loss_1to2 = _stable_hard_target_ce(similarity_matrix, labels)
        loss_2to1 = _stable_hard_target_ce(similarity_matrix.T, labels)
        
        return (loss_1to2 + loss_2to1) / 2
    
    def forward(self, visual_semantic=None, language_semantic=None, audio_semantic=None):
        """
        计算多模态对齐损失
        
        用语言作为桥梁：
        - 视觉-语言对齐
        - 语言-听觉对齐
        - 视觉-听觉对齐（通过语言间接对齐）
        
        Args:
            visual_semantic: 视觉语义特征
            language_semantic: 语言语义特征
            audio_semantic: 听觉语义特征
            
        Returns:
            dict: 包含各对齐损失和总损失
        """
        result = {
            'visual_language_loss': 0.0,
            'language_audio_loss': 0.0,
            'visual_audio_loss': 0.0,
            'total_alignment_loss': 0.0
        }
        
        losses = []
        
        # 视觉-语言对齐（语言作为桥梁的第一部分）
        if visual_semantic is not None and language_semantic is not None:
            vl_loss = self.contrastive_loss(visual_semantic, language_semantic)
            result['visual_language_loss'] = vl_loss.item()
            losses.append(vl_loss)
        
        # 语言-听觉对齐（语言作为桥梁的第二部分）
        if language_semantic is not None and audio_semantic is not None:
            la_loss = self.contrastive_loss(language_semantic, audio_semantic)
            result['language_audio_loss'] = la_loss.item()
            losses.append(la_loss)
        
        # 视觉-听觉对齐（通过语言间接对齐，可选）
        if visual_semantic is not None and audio_semantic is not None:
            va_loss = self.contrastive_loss(visual_semantic, audio_semantic)
            result['visual_audio_loss'] = va_loss.item()
            losses.append(va_loss * 0.5)  # 权重减半，因为主要通过语言对齐
        
        # 总对齐损失
        if losses:
            total_loss = sum(losses) / len(losses)
            result['total_alignment_loss'] = total_loss.item()
            result['loss'] = total_loss * self.alignment_weight
        else:
            result['loss'] = torch.tensor(0.0)
        
        return result


class MultimodalAlignmentEngine:
    """
    多模态对齐引擎
    整合共享语义空间和对齐损失，实现完整的三模态对齐流程
    """
    
    def __init__(self, visual_dim=128, language_dim=256, audio_dim=256, 
                 semantic_dim=256, temperature=0.07, alignment_weight=1.0,
                 device='cpu'):
        """
        初始化多模态对齐引擎
        
        Args:
            visual_dim: 视觉特征维度
            language_dim: 语言特征维度
            audio_dim: 听觉特征维度
            semantic_dim: 共享语义空间维度
            temperature: 对比学习温度
            alignment_weight: 对齐损失权重
            device: 设备
        """
        self.device = device
        
        # 共享语义空间
        self.semantic_space = SharedSemanticSpace(
            visual_dim=visual_dim,
            language_dim=language_dim,
            audio_dim=audio_dim,
            semantic_dim=semantic_dim
        ).to(device)
        
        # 对齐损失
        self.alignment_loss = MultimodalAlignmentLoss(
            temperature=temperature,
            alignment_weight=alignment_weight
        )
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            self.semantic_space.parameters(),
            lr=1e-3
        )
        
        # 训练统计
        self.stats = {
            'alignment_steps': 0,
            'visual_language_losses': [],
            'language_audio_losses': [],
            'visual_audio_losses': [],
            'total_alignment_losses': []
        }
        
        _logger.info("[多模态对齐] 多模态对齐引擎初始化完成")
    
    def align(self, visual_features=None, language_features=None, audio_features=None, 
              train=True):
        """
        执行多模态对齐
        
        Args:
            visual_features: 视觉特征 (batch_size, visual_dim)
            language_features: 语言特征 (batch_size, language_dim)
            audio_features: 听觉特征 (batch_size, audio_dim)
            train: 是否训练模式
            
        Returns:
            dict: 对齐结果
        """
        if train:
            self.semantic_space.train()
            self.optimizer.zero_grad()
        else:
            self.semantic_space.eval()
        
        # 投影到共享语义空间
        semantic_result = self.semantic_space(
            visual_features=visual_features,
            language_features=language_features,
            audio_features=audio_features
        )
        
        # 计算对齐损失
        loss_result = self.alignment_loss(
            visual_semantic=semantic_result.get('visual_semantic'),
            language_semantic=semantic_result.get('language_semantic'),
            audio_semantic=semantic_result.get('audio_semantic')
        )
        
        # 反向传播
        if train and loss_result['loss'].requires_grad:
            loss_result['loss'].backward()
            torch.nn.utils.clip_grad_norm_(self.semantic_space.parameters(), max_norm=1.0)
            self.optimizer.step()
        
        # 更新统计
        self.stats['alignment_steps'] += 1
        if loss_result['visual_language_loss'] > 0:
            self.stats['visual_language_losses'].append(loss_result['visual_language_loss'])
        if loss_result['language_audio_loss'] > 0:
            self.stats['language_audio_losses'].append(loss_result['language_audio_loss'])
        if loss_result['visual_audio_loss'] > 0:
            self.stats['visual_audio_losses'].append(loss_result['visual_audio_loss'])
        if loss_result['total_alignment_loss'] > 0:
            self.stats['total_alignment_losses'].append(loss_result['total_alignment_loss'])
        
        return {
            'semantic_features': semantic_result,
            'losses': loss_result,
            'stats': self.get_stats_summary()
        }
    
    def align_e2e(self, visual_features=None, language_features=None, audio_features=None,
                  external_params=None, lr=1e-4):
        """
        执行端到端多模态对齐训练
        
        与align()的区别：
        - 不使用torch.no_grad()，允许梯度回传到外部编码器
        - 优化器包含语义空间和外部编码器的参数
        - 支持端到端训练
        
        Args:
            visual_features: 视觉特征 (batch_size, visual_dim)，需要requires_grad=True
            language_features: 语言特征 (batch_size, language_dim)，需要requires_grad=True
            audio_features: 听觉特征 (batch_size, audio_dim)，需要requires_grad=True
            external_params: 外部编码器的参数列表（用于端到端训练）
            lr: 学习率
            
        Returns:
            dict: 对齐结果
        """
        self.semantic_space.train()
        
        # 收集所有可训练参数
        all_params = list(self.semantic_space.parameters())
        if external_params is not None:
            all_params.extend(external_params)
        
        # 创建优化器
        optimizer = torch.optim.Adam(all_params, lr=lr)
        optimizer.zero_grad()
        
        # 投影到共享语义空间（不使用no_grad，允许梯度回传）
        semantic_result = self.semantic_space(
            visual_features=visual_features,
            language_features=language_features,
            audio_features=audio_features
        )
        
        # 计算对齐损失
        loss_result = self.alignment_loss(
            visual_semantic=semantic_result.get('visual_semantic'),
            language_semantic=semantic_result.get('language_semantic'),
            audio_semantic=semantic_result.get('audio_semantic')
        )
        
        # 反向传播（更新语义空间和外部编码器的参数）
        if loss_result['loss'].requires_grad:
            loss_result['loss'].backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            optimizer.step()
        
        # 更新统计
        self.stats['alignment_steps'] += 1
        if loss_result['visual_language_loss'] > 0:
            self.stats['visual_language_losses'].append(loss_result['visual_language_loss'])
        if loss_result['language_audio_loss'] > 0:
            self.stats['language_audio_losses'].append(loss_result['language_audio_loss'])
        if loss_result['visual_audio_loss'] > 0:
            self.stats['visual_audio_losses'].append(loss_result['visual_audio_loss'])
        if loss_result['total_alignment_loss'] > 0:
            self.stats['total_alignment_losses'].append(loss_result['total_alignment_loss'])
        
        return {
            'semantic_features': semantic_result,
            'losses': loss_result,
            'stats': self.get_stats_summary()
        }
    
    def get_stats_summary(self):
        """获取统计摘要"""
        summary = {
            'alignment_steps': self.stats['alignment_steps']
        }
        
        for key in ['visual_language_losses', 'language_audio_losses', 
                     'visual_audio_losses', 'total_alignment_losses']:
            losses = self.stats[key]
            if losses:
                summary[f'{key}_avg'] = sum(losses[-100:]) / min(len(losses), 100)
                summary[f'{key}_latest'] = losses[-1]
            else:
                summary[f'{key}_avg'] = 0.0
                summary[f'{key}_latest'] = 0.0
        
        return summary
    
    def get_trainable_params(self):
        """获取可训练参数"""
        return self.semantic_space.parameters()
    
    def get_parameter_count(self):
        """获取参数数量"""
        return sum(p.numel() for p in self.semantic_space.parameters())


# 便捷函数：创建多模态对齐引擎
def create_alignment_engine(config=None, device='cpu'):
    """
    从配置创建多模态对齐引擎
    
    Args:
        config: 配置字典
        device: 设备
        
    Returns:
        MultimodalAlignmentEngine: 多模态对齐引擎
    """
    if config is None:
        config = {}
    
    return MultimodalAlignmentEngine(
        visual_dim=config.get('visual_dim', 128),
        language_dim=config.get('language_dim', 256),
        audio_dim=config.get('audio_dim', 256),
        semantic_dim=config.get('semantic_dim', 256),
        temperature=config.get('temperature', 0.07),
        alignment_weight=config.get('alignment_weight', 1.0),
        device=device
    )


if __name__ == "__main__":
    # 测试多模态对齐
    print("测试多模态对齐引擎...")
    
    engine = create_alignment_engine(device='cpu')
    print(f"参数数量: {engine.get_parameter_count():,}")
    
    # 模拟数据
    batch_size = 8
    visual_features = torch.randn(batch_size, 128)
    language_features = torch.randn(batch_size, 256)
    audio_features = torch.randn(batch_size, 256)
    
    # 训练对齐
    print("\n训练对齐...")
    for step in range(10):
        result = engine.align(
            visual_features=visual_features,
            language_features=language_features,
            audio_features=audio_features,
            train=True
        )
        losses = result['losses']
        print(f"Step {step+1}: VL={losses['visual_language_loss']:.4f}, "
              f"LA={losses['language_audio_loss']:.4f}, "
              f"VA={losses['visual_audio_loss']:.4f}, "
              f"Total={losses['total_alignment_loss']:.4f}")
    
    print("\n测试完成!")
