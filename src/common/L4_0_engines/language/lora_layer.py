"""
LoRA (Low-Rank Adaptation) 低秩适配层
参考QLoRA论文：https://arxiv.org/abs/2305.14314

核心原理：
- 冻结原始Linear层权重W，不参与训练
- 新增两个低秩矩阵A (r×in_features) 和 B (out_features×r)
- 前向：output = x @ W^T + scaling * (x @ A^T) @ B^T
- 只训练A和B，参数量从 out×in 减少到 r×(in+out)

使用场景：
1. 四头Transformer的LoRA适配（多任务/持续学习）
2. 第三方大模型加载时的微调（冻结基座，只训练LoRA）
3. 全脑模型各脑区的低秩适配（减少训练参数量）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LoRALinear(nn.Module):
    """
    LoRA低秩适配Linear层
    
    用法：
        # 替换原始Linear层
        original = nn.Linear(512, 256)
        lora_layer = LoRALinear.from_linear(original, r=16)
        
        # 冻结主干，只训练LoRA参数
        lora_layer.freeze_base()
        # 训练时只有lora_A和lora_B有梯度
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.0,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        """
        Args:
            in_features: 输入维度
            out_features: 输出维度
            r: LoRA秩（rank），越小参数量越少，通常8-64
            lora_alpha: LoRA缩放因子，scaling = alpha / r
            lora_dropout: LoRA输入dropout率
            bias: 是否有bias
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        
        # 原始Linear层（主干，可冻结）
        self.base = nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
        
        # LoRA低秩矩阵
        # A: (r, in_features), 用Kaiming均匀初始化
        self.lora_A = nn.Parameter(torch.empty(r, in_features, device=device, dtype=dtype))
        # B: (out_features, r), 初始化为0，确保训练初期LoRA不影响输出
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, device=device, dtype=dtype))
        
        # LoRA dropout
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()
        
        # 初始化
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        # lora_B已初始化为0
        
        # 标记主干是否冻结
        self._base_frozen = False
    
    @classmethod
    def from_linear(cls, linear: nn.Linear, r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.0):
        """从现有Linear层创建LoRALinear，复制权重"""
        lora_layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=linear.bias is not None,
        )
        # 复制原始权重
        lora_layer.base.weight.data.copy_(linear.weight.data)
        if linear.bias is not None:
            lora_layer.base.bias.data.copy_(linear.bias.data)
        return lora_layer
    
    def freeze_base(self):
        """冻结主干权重，只训练LoRA参数"""
        for param in self.base.parameters():
            param.requires_grad = False
        self._base_frozen = True
    
    def unfreeze_base(self):
        """解冻主干权重，全部参数参与训练"""
        for param in self.base.parameters():
            param.requires_grad = True
        self._base_frozen = False
    
    def get_lora_params(self):
        """获取只需要训练的LoRA参数（A和B）"""
        return [self.lora_A, self.lora_B]
    
    def get_trainable_params(self):
        """获取所有可训练参数"""
        if self._base_frozen:
            return self.get_lora_params()
        return list(self.parameters())
    
    def count_parameters(self):
        """统计参数量"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lora_params = self.lora_A.numel() + self.lora_B.numel()
        base_params = sum(p.numel() for p in self.base.parameters())
        return {
            'total': total,
            'trainable': trainable,
            'base': base_params,
            'lora': lora_params,
            'lora_ratio': lora_params / max(total, 1),
        }
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向计算：output = base(x) + scaling * dropout(x) @ A^T @ B^T
        """
        # 主干输出
        base_out = self.base(x)
        
        # LoRA输出
        lora_out = self.lora_dropout(x) @ self.lora_A.T  # (..., r)
        lora_out = lora_out @ self.lora_B.T  # (..., out_features)
        lora_out = lora_out * self.scaling
        
        return base_out + lora_out
    
    def merge_lora(self):
        """
        将LoRA权重合并到主干权重中（推理加速）
        合并后可以删除LoRA参数，推理速度和原始Linear一样
        """
        with torch.no_grad():
            # W_merged = W + scaling * B @ A
            merged_weight = self.base.weight.data + self.scaling * (self.lora_B @ self.lora_A)
            self.base.weight.data.copy_(merged_weight)
            # 重置LoRA B为0，这样forward时LoRA部分为0
            self.lora_B.data.zero_()
    
    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'r={self.r}, alpha={self.lora_alpha}, scaling={self.scaling:.2f}, '
                f'base_frozen={self._base_frozen}')


def apply_lora_to_model(model: nn.Module, r: int = 16, lora_alpha: int = 32, 
                         target_modules: Optional[list] = None, 
                         freeze_base: bool = True) -> nn.Module:
    """
    将模型中的指定Linear层替换为LoRALinear
    
    Args:
        model: 目标模型
        r: LoRA秩
        lora_alpha: LoRA缩放因子
        target_modules: 要替换的模块名关键词列表，如['q_proj', 'v_proj', 'fc']
                       None则替换所有Linear层
        freeze_base: 是否冻结主干权重
    
    Returns:
        修改后的模型
    """
    replaced_count = 0
    
    for name, module in model.named_modules():
        # 检查是否是目标模块
        if target_modules is not None:
            if not any(key in name for key in target_modules):
                continue
        
        # 检查是否是Linear层（且不是LoRALinear）
        if isinstance(module, nn.Linear) and not isinstance(module, LoRALinear):
            # 找到父模块
            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            
            # 替换为LoRALinear
            lora_layer = LoRALinear.from_linear(module, r=r, lora_alpha=lora_alpha)
            if freeze_base:
                lora_layer.freeze_base()
            
            setattr(parent, child_name, lora_layer)
            replaced_count += 1
    
    return model, replaced_count


def get_lora_trainable_params(model: nn.Module):
    """获取模型中所有LoRA层的可训练参数"""
    params = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            params.extend(module.get_lora_params())
    return params
