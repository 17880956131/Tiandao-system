# P730 amygdala 真实值验证（P726 后真实输入响应核查）

> 用户"根据建议执行"：P726 后真实屏幕帧/操作文本已进批次——验证 amygdala 在真实输入下是否真正响应；若输入源未接真实管道则如实标注断点。

## 〇、结论先行

**amygdala 输入 = 与真实感知完全断开的自循环噪声/慢变量；P726 屏幕帧与操作文本均未接通（6 断点）。** "输入近常量待真实值"的机制根因：**不是 x 逐位不变，而是 tgt=x 的分布统计派生 [tanh(mean)/sigmoid(std)/tanh(range)] 在噪声分布稳定下趋于常量 [~0,~0.73,~1.0] → loss 恒定 0.0463（P669 三次逐位一致吻合）**。

## 一、静态链路核查（只读，每跳证据）

### amygdala 消费端（amygdala_trainable_mixin.py:93-101）

```python
x = batch.get("cognitive_input") → batch.get("state") → brain_state/hidden_state/latent_state/uls_representation
```

### batch["cognitive_input"] 填写点穷举

| 填写点 | 位置 | 性质 |
|--------|------|------|
| B1 合成回退 | whole_brain_data_buffer.py:267 `torch.randn(batch_size, 128)` | 启动期高斯噪声 |
| B2 buffer 采样 | whole_brain_data_buffer.py:148-164 | 行带键才出现 |
| B3 写回自循环 | training_step_mixin.py:718-724 | 训完 batch 整行回灌（噪声无限回收） |
| B4 装配器真实值 | joint_batch_assembler_mixin.py:720,806 `visual_obs[:,64:192]` | **有真实帧统计切片——但被 B5 丢弃** |
| B5 P367 key_map | training_step_mixin.py:277-284 | **无 cognitive_input/visual_obs 键——B4 永不进训练 batch** |

### 断点清单（6 个）

| 断点 | 位置 | 性质 | 接通条件 |
|------|------|------|----------|
| BP-1 | training_step_mixin.py:277-284 key_map | 装配器真实认知切片被白名单漏配 | key_map 增 cognitive_input 键+形状对齐 |
| BP-2 | training_step_mixin.py:344 后 | P726 帧到 batch["images"] 为止，无 _encode_vision 编码 | L344 后加 vision 编码→visual_features |
| BP-3 | 语言 CE 下游 | 操作文本只喂语言 CE，无文本→认知表示桥 | 新增语言 hidden→cognitive_input 注入 |
| BP-4 | training_step_mixin.py:718-724 写回环 | 噪声自循环，无真实写者 | BP-1/2 接通后写回环才有真实内容 |
| BP-5 | amygdala L219-220 P649 | 退化态兜底=(1,5) 意识慢变量 avg_pool→128 | BP-1/2 接通后回退链不触发 |
| BP-6 | joint_batch_assembler_mixin.py:115-165 | 即使接通 BP-1，cognitive_input 是 numpy 手工统计量（~39% 恒零），非编码器特征 | 如需语义级输入须改 vision encoder 输出投影 |

### 模态通断判定

| 模态 | 状态 |
|------|------|
| P726 屏幕帧 → amygdala | **断**（帧到 images 为止，BP-2） |
| 操作文本 RTD → amygdala | **断**（文本到语言 CE 为止，BP-3） |
| 装配器真实帧统计 → amygdala | **断**（key_map 漏配，BP-1） |
| 认知表示 → amygdala | **断**（无认知写者，纯噪声自循环 BP-4） |

## 二、动态实证（决定性——双路闭合）

### A. 受控对比探针（tmp/p730_controlled_probe.py，模拟接通：机制响应证明）

同一 AmygdalaEmotionModule 实例（24843 参数，权重跨批不变），仅换 batch["cognitive_input"]：

| 批次 | x 统计 (mean/std/range) | tgt [V,A,D] | loss | 梯度非零 |
|------|------------------------|-------------|------|----------|
| noise（现状模拟） | −0.139 / 1.012 / 5.60 | **[−0.138, 0.734, 1.000]** | 0.288368 | 22184/22184 (100%) |
| frameA（真实屏截图） | +0.065 / 0.057 / 0.226 | **[+0.065, 0.513, 0.210]** | 0.026701 | 100% |
| frameB（5s 后第二帧） | +0.053 / 0.055 / 0.279 | **[+0.053, 0.513, 0.252]** | 0.026813 | 100% |
| text（操作文本） | +0.147 / 0.429 / 4.00 | **[+0.146, 0.605, 0.973]** | 0.226536 | 100% |

**批内内容敏感度直证**：frameA 四个屏幕象限 → 4 个不同 vad_pred 行（valence 0.043~0.107 散开）——forward 对真实屏幕区域差异即时响应。梯度分布逐批不同（`_slow_path.4.bias` L2：noise 0.310/frameA 0.095/text 0.272）。

**三判定**：
- ① **真实内容输入下 amygdala 响应：是**——tgt 三通道按内容类型三系分离（噪声 [−0.14,0.73,1.00] / 屏幕 [+0.06,0.51,0.21~0.25] / 文本 [+0.15,0.60,0.97]）；100% 参数梯度非零
- ② **现状常量批与 P669 吻合：是**——噪声批 tgt=[−0.138,0.734,1.000]≈[~0,~0.73,~1.0] 逐位一致；**补充复现**（每步新鲜噪声=自循环真实场景，tmp/p730_fresh_noise_plateau.py）loss 轨迹 0.384→0.275→0.143→**0.0461（step25，命中 P669 0.0463 量级）**→~0.001，而 tgt 永远停 [~0,0.73,1.0]——**根因实锤：目标不含内容信息，模型只能学会输出无条件常量**
- ③ **文本批响应：是**——tgt/loss 与帧批、噪声批均不同

### B. 现状 x 探针（受控替代——boot 进程启动失败，诚实标注）

| 调用 | x_shape | x_mean | x_std | 判定 |
|------|---------|--------|-------|------|
| 1 | (1,64) | −0.1485 | 1.0110 | ✅ 高斯噪声 |
| 2 | (1,64) | 0.3058 | 1.0777 | ✅ 高斯噪声 |
| 3 | (1,64) | 0.0397 | 0.9574 | ✅ 高斯噪声 |

- **现状 x=高斯噪声回收实锤**（std≈1 逐行不同，来源 randn 非真实感知——静态 B1/B3 双证）
- **未接通实锤**：[P726] 屏幕帧=images 键（09:19:47），amygdala 读 cognitive_input 键——两键不连通

### C. 不回归（R2 boot 09:14 时段）

注册 80 / [P726] 屏幕帧 step=0 (1,3,64,64) / perception loss=0.0159 / 生产配置 60/32——全保持 ✅

## 三、诚实边界

1. amygdala 输入源未接真实管道——**如实标注**：P726 屏幕帧/操作文本的接通链路各断 2 处（BP-2/BP-3 主断），装配器真实帧统计被 key_map 丢弃（BP-1）
2. "loss 降了"≠链路证据——本线以 x 统计/tgt/loss/梯度四类直接对比为证据（受控对比+静态代码双证）
3. boot 探针进程启动失败（系统 boot 未成），现状 x 用受控构造替代+静态代码证据闭合——诚实标注
4. 接通方案（BP 清单接通条件）已给出——实现与否待用户拍板
5. 附带观察（仅记录）：ModuleBuilder 默认层（emotion_encoder/hidden_layer/vad_head）梯度恒 None——forward 走 _slow_path+锚点通路，该层为既有死代码，非本次引入

## 四、提交链

P730 文档本文件（静态核查 3 路 Subagent 结果+双路实证）——待提交（无代码改动——本线纯验证）
