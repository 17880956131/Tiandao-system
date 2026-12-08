# P879-5 AudioEncoder batch=1 BN 结构性趋零治理（BatchNorm1d → GroupNorm，旧权重 strict 兼容）

> 生成日期：2026-10-23 | 作者：天道系统 AI 治理线（AI 代理执行；生成模型版本不可见，不编造模型名） | 工具来源：本地代码只读实查 / 主日志 logs/tiandao.log（PID 86168）/ data/weights/audio_encoder.pt 只读解剖 / tmp 轻量 CPU 探针（验证后删除，不提交）
> 关联：P563（数据驱动轻量单组件训练）、P558（系统听觉编码器装配 mel 80→256）、P878-2（音频帧取数修复，真实音频已入池）
> 范围：仅改 `src/common/L4_1_models/sensory/variants/audio_models.py` 内 AudioEncoder 的归一化层；不动 P874 训练主线、世代注册、serve_train_coordinator*.py，不动在途文件（sandbox.py / fusion_weight.py / quantum_neuron.py / _features.py 等）。

---

## 一、根因：为什么听觉 loss 显示 0.0000（先证真伪，再决定修什么）

### 1.1 结论先行

`0.0000` **不是四位小数截断的显示假象，而是 train() 模式下编码器输出结构性趋零的真实结果**：batch=1 时 BatchNorm1d 把每通道批均值压成 0，尾部 AdaptiveAvgPool1d 在时间维上平均读到的正是这个被归零的批均值 → 池化特征退化为一个与输入无关的近零常量 → L2 正则 loss ≈ 3.9e-8，四位小数恒显 `0.0000`。已用真实 mel 路径实测证明：**换两种差别很大的输入，train() 输出特征 RMS 逐位相同（0.00622），编码器对音频无响应（死）**。

### 1.2 实锤 A：活日志（PID 86168，logs/tiandao.log）

`[P563] 听觉训练步: step=130…370 loss=0.0000 (真实环境音)`，连续 240 步（step 130→370）恒为 0.0000，期间 P878-2 已证明音频帧真实入池（`[audio-real] worker 音频泵已推池 2800 次 len=4800——真实`，噪底 RMS=3.78e-4 非静音）。即：**数据是真的，loss 恒零不是没喂到数据**。

### 1.3 实锤 B：checkpoint 解剖（排除"老权重 BN 冻结趋零"假说）

只读解剖 `data/weights/audio_encoder.pt`（5.24MB，2026-10-07），`encoder` 段 21 键：

| BN 层 | running_var 均值 | 死通道(var≤1e-5) | running_mean |
|---|---|---|---|
| conv_layers.2 (512) | 0.0784 | 12/512 | 健康 |
| conv_layers.5 (512) | 1.8690 | 0/512 | 健康 |
| conv_layers.8 (256) | 2.4969 | 0/256 | 健康 |

**已存权重的 BN running stats 健康、未冻结未趋零**，排除"权重本身死了"。问题在 train() 前向的批统计路径，不在存档。

### 1.4 实锤 C：真实 mel 路径前后向探针（CPU，真实 `_waveform_to_mel`，RMS=3.78e-4 噪底 vs 语音包络）

修复前（原始 BN，batch=1，mel=(1,80,97)）：

| 模式 | 输入 | feat_rms | raw L2 loss | 四位显示 | 是否随输入变 |
|---|---|---|---|---|---|
| **train()** | 噪底 3.78e-4 | 0.00622 | **3.872e-08** | **0.0000** | **否（与语音逐位相同）** |
| **train()** | 语音包络 | 0.00622 | **3.872e-08** | **0.0000** | **否（与噪底逐位相同）** |
| eval() | 噪底 | 0.99419 | 9.884e-04 | 0.0010 | 是 |
| eval() | 语音 | 0.67455 | 4.550e-04 | 0.0005 | 是 |

train() 下两种输入 raw loss 完全相等（3.872e-08）、feat_rms 完全相等（0.00622）= **输出退化为与输入无关的常量**；同一权重切到 eval() 即恢复量级并随输入变化。这是结构性死锁，不是数值小。

### 1.5 机制链（为什么 batch=1 BN 会被池化归零）

```
P563 tick (training_step_mixin.py L2176-2195)
  enc = self.audio_encoder            # P558 装配后默认 train()，tick 从不调 .eval()
  mel = enc._waveform_to_mel(wav)     # (1,80,97) 真实 log-mel
  enc.train_step({"audio": mel})
    └─ decoder=None → loss = features.pow(2).mean() * 0.001   # mixin L112，L2 特征正则
       features = self(mel)                                       # train() 模式前向
         Conv→ReLU→BatchNorm1d ×3 → AdaptiveAvgPool1d(1) → squeeze
```

1. **train() BatchNorm1d 按 (N=1, L=T) 区域统计**：对每通道减去批均值，使**归一化后该通道批均值恒等于 0**（注意：此处并非"样本太少方差退化"，T=97 有 97 个时间位置；致命点是均值被强制清零）。
2. **尾部 AdaptiveAvgPool1d(1) 在时间维 L 上取平均**：batch=1 时这个平均 ≈ BN 刚刚压成 0 的那个批均值 → 池化后每通道输出 ≈ 0。
3. 三层叠加后，256 维特征退化为近零常量，与输入无关；L2 正则 `mean(f²)×0.001` ≈ 3.9e-8。
4. `%.4f` 打印 → 0.0000。**即使把打印精度提到 8 位，也只会暴露一个不随输入变化的 3.9e-08 死值，不是健康损失。**

### 1.6 为什么排除案 b（仅调打印精度）与案 c（维持现状）

- **案 b 禁止**：判据明确"禁止用打印精度掩盖真实趋零"。实测真实值 3.87e-08 且输入无关，调精度只会显示死值，编码器依旧不学习。
- **案 c 不成立**：train() 是 P563 实际运行模式，维持现状 = 听觉通道在训练中惰性、无梯度信号流入特征。
- 故选 **案 a：换 GroupNorm（与 batch 大小无关的归一化）**，并满足权重兼容。

---

## 二、三案比较与决策

| 案 | 做法 | 实测/可行性 | 采纳 |
|---|---|---|---|
| a 换 LayerNorm/GroupNorm | BN→GN，去 batch 依赖 | train batch=1 raw 非零(9.6e-4/2.3e-4)且随输入变；旧权重 strict 可装 | ✅ |
| b 调 loss 打印精度 | `%.4f`→`%.8f` | 真实值 3.9e-08 死值，调精度=掩盖趋零，违反判据 | ❌ |
| c 维持现状 | 不动 | train 编码器惰性，听觉无学习信号 | ❌ |

**a 内部分支比较（探针实测，strict=True 均通过）**：

| 分支 | train 噪底 raw | train 语音 raw | 评估 |
|---|---|---|---|
| 仅末层 BN→GN | 4.23e-05（仍显 0.0000） | 1.30e-04（0.0001） | 噪底仍零，上游两层 BN 仍依赖 batch，残留脆弱 |
| **三层全换 GN（采纳）** | **9.63e-04（0.0010）** | **2.28e-04（0.0002）** | 全部去 batch 依赖，量级健康且随输入变 |

---

## 三、实施 diff（仅 1 个文件：audio_models.py）

### 3.1 新增 `_CompatGroupNorm`（BN 替代 + 旧 checkpoint 兼容）

```python
class _CompatGroupNorm(nn.GroupNorm):
    """[P879-5] GroupNorm 兼容层：替代 BatchNorm1d，消除 batch=1 时 BN 批均值归零、
    经 AdaptiveAvgPool1d 池化后特征趋零的结构性死锁。
    - 归一化按单样本内部通道组进行，与 batch 大小无关，batch=1 同样稳定；
    - 注册旧 BN 的 running_mean/running_var/num_batches_tracked 仅作 checkpoint
      键承载（不参与归一化），保证部署端 strict=True load_state_dict 不丢键；
    - 补 num_features 别名（GroupNorm 原生只有 num_channels），兼容旧调用方读取。
    """
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5):
        super().__init__(num_groups, num_channels, eps=eps, affine=True)
        self.num_features = num_channels
        self.register_buffer("running_mean", torch.zeros(num_channels))
        self.register_buffer("running_var", torch.ones(num_channels))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
```

### 3.2 conv_layers 三处 BatchNorm1d → _CompatGroupNorm(8, C)

```python
# 修改前
nn.BatchNorm1d(hidden_dim),   # ×2
nn.BatchNorm1d(output_dim)

# 修改后
_CompatGroupNorm(8, hidden_dim),   # ×2，512/8=64 通道/组
_CompatGroupNorm(8, output_dim)   # 256/8=32 通道/组
```

### 3.3 grow_output_dim 末层重建同步为 CompatGN（避免引用 BN 专属缓冲）

```python
# 修改前：new_bn = nn.BatchNorm1d(new_output_dim).to(device)
# 修改后：
new_bn = _CompatGroupNorm(8, new_output_dim).to(device)
```

> 说明：`AudioDecoder`（同文件 L527 起，独立解码器、非 P563 路径）的 BN **不在本线范围，未改动**。

---

## 四、权重加载兼容性验证（案 a 强制项）

部署端 `ensure_systems_mixin.py` L73 为 **strict=True** `a.load_state_dict(ckpt["encoder"])`。探针以严格模式复现：

```
[strict=True] 旧 checkpoint 21 键全部装载成功（无 missing/unexpected）
```

- BN 的可训练 `weight/bias` 与 GN 的仿射 `weight/bias` 逐通道一一对应，**全部迁移**；
- BN 的 `running_mean/running_var/num_batches_tracked` 由 `_CompatGroupNorm` 同名缓冲承载，strict 不丢键、不报错，仅不参与 GN 归一化；
- 全仓排查：`audio_encoder.pt` 的 `encoder` 段唯一 strict 消费方即 L73；其余 `ckpt["encoder"]`（consciousness/audio_core.pt、WiFiCsiComponent）为各自独立权重，不受影响。

---

## 五、验证方式与结果（可复现，CPU 轻量）

探针（tmp，验证后删）复现部署装载 + P563 train_step：

| 项 | 结果 |
|---|---|
| py_compile audio_models.py | **OK** |
| strict=True 装载旧 ckpt | 21 键全中，无 missing/unexpected |
| train batch=1 噪底 raw | 9.631e-04 → 四位 **0.0010**，grad_fn 有，feature_norm=15.70 |
| train batch=1 语音 raw | 2.281e-04 → 四位 **0.0002**，grad_fn 有，feature_norm=7.64（随输入变） |
| eval batch=1 | 9.592e-04 / 2.276e-04，健康（GN 无 train/eval 差，模式不再敏感） |
| feature_dim 读取（encode 路径） | 256 正常 |
| encode() 全链路烟测 | 返回 audio_features/energy/feature_dim，error=None |
| 架构架构审查 | 本文件无新增 WARNING（现存 4 ERROR/11 WARNING 均为无关存量文件） |

**下次启动（下实例）应看到的日志**：
`[P563] 听觉训练步: step=N loss=0.001x / 0.000x (真实环境音)` —— 非零、且随 tick 上下波动，**不再冻结在 0.0000**。

---

## 六、遗留边界（不在本线处理）

1. `train_step` 在 `decoder=None` 时用的是 L2 特征正则 `features.pow(2).mean()*0.001`（mixin L112），本身是弱目标、非重构/判别损失；本次只解决"输出趋零导致该目标恒零"，**未更换训练目标**，是否启用重构解码器属后续独立议题。
2. `AudioDecoder`（同文件）内部 BN 未动；其在 batch=1 的行为另案评估。
3. 未触碰 P874 训练主线、世代注册、serve_train_coordinator*.py 及一切在途文件。
4. tmp 探针为只读取证脚本，验证后已删除，不提交、不进 module_registry。
