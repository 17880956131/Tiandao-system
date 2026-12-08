# P507 多时代迭代加载与世代 MoE 专项

> **状态**：🔵 方案定稿 + 部分落地（2026-10-05）
> **主线**：语言模型树（多时代多品牌 5 语言模型）从"配置齐备、默认不激活"→ 模型切片 + 世代 MoE 真正进运行时。

---

## 一、背景（诚实现状）

| 层 | 现状 |
|---|---|
| 配置 | `language_model_tree.yaml` 12 模型：语言模型 5 个（qwen2.5/3/3.5 + laya×2）+ deepseek，路径曾断裂（配置指 `gguf\qwen\` 空目录，实际在 `llm\qwen_gguf\`）——**已修（提交 `45b7251`）**，验证 11/12 路径存在 |
| 认知统筹 | `cognitive_orchestration.enabled: true`（yaml 已开，代码 `language_model_tree.py:310/360` 读它）——但 `load_language_model_weights`（选代入口）**无调用方**（training_step_mixin 只调扩散引擎 `_diffusion_engine`）→ **认知损失实际未计算** |
| 树构建 | `build_language_model_tree` 需 `import_mode=="hybrid"` + 种子扫描；**tmp 验证 PASS**：4 模型合并 → model_spec d_model=1024/n_layers=6/vocab=50000/branches=4 |
| 装配 | 全脑实际装配仍走单模型（DeepSeek-Qwen1.5B）+ 区域缓存（P505）——多时代未进运行时 |

## 二、根因链（诚实）

1. **路径断裂**：配置指向空目录 → 树节点文件缺失 → 多代模型无法加载。
2. **认知统筹无调用环**：`load_language_model_weights(loss_dict=...)` 无调用方；且训练循环 `component_losses` 是**组件 loss**（cognitive_matrix 等），非**模型节点 loss**（qwen2.5-0.5b 等）——**多模型无独立 loss → 统筹无数据**。
3. **单模型装配**：standard_language 装配只装 1 模型（显存 16GB 限制 `max_loaded_models: 1`）——多时代并行装不下。

## 三、方案（模型切片 + 世代 MoE）

### 3.1 模型切片（多模型区域切片）
复用 P505 v3 区域切片机制，扩展**模型维度**：
- 缓存目录：`data/weights/assembly_cache/<model_name>/lang_layer_assembly.pt.<region>.pt`（每模型独立区域切片）。
- 按需加载：lazy_load（配置已有）——选中模型才加载切片，用完可释放（显存预算内）。

### 3.2 世代 MoE（世代专家路由）
新组件 `EraMoEGate`（语言模型树 5 语言模型 → 5 世代专家）：
- **专家注册**：树节点（weights_path + 切片缓存 + fingerprint）注册为专家。
- **路由**：输入 hidden → gate（线性 + softmax）→ 选 top-k 世代专家。
- **按需装配**：选中专家 → 加载其模型切片 → 前向 → 释放（显存 16GB 内一次驻留 1 专家为主）。
- **认知统筹激活**：训练时各专家独立 loss → 喂 `cognitive_orchestration`（dominant 选代）→ `load_language_model_weights` 调用环补上（loss_dict 缺省 None 零回归）。

## 四、落地清单

- [x] 路径对齐（`45b7251`）：qwen 2.5/3/3.5 → `llm\qwen_gguf\`
- [x] 树构建验证（`tmp/verify_model_tree.py` PASS：4 模型合并）
- [x] P507 文档登记（本文档）
- [x] 世代 MoE 路由门 `EraMoEGate`（`a320cb8`）：4 世代专家注册（qwen2.5/3/3.5+deepseek，laya bridge 排除）+ gate 路由（线性+softmax top-k）+ 专家区域切片按需加载（model 维度 `load_expert_regions`，无切片不抛错待装配）+ 认知统筹（dominant 选代，loss_dict 空零回归）；配置化注册 module_registry+quick_reference；验证 PASS（`tmp/verify_era_moe.py`）
- [x] 模型切片**写侧**（`2f876c8`）：`generate_expert_regions` 专家按自身 model_spec 完整构建（28 层不截断，MoE 专家独立前向）+ inject（反量化+适配）+ 区域切片落盘（bf16）；4 专家切片全生成：qwen2.5-0.5b 27 / qwen3-0.6b 31 / qwen3.5-0.8b 28 / deepseek-r1-1.5b 31 区域
- [x] 认知统筹**训练循环接入**（`c84b4a9`）：单例惰性补注册（幂等）+ training_step_mixin 可选接入（loss_dict 含专家键才选 dominant，零回归）；验证 PASS（单例 0→补注册 4 专家 / deepseek 切片加载 31 区域 / 统筹 dominant）
- [x] **第三方模型多品牌多时代循环加载**（`132d46a`）：spec.json 完整落盘（裁剪 core 键致重建架构不一致实测修复）+ `expert_forward`（按 spec 重建 SelfAssemblingModel → 切片加载 → 前向 logits/hidden；层数 24/28/25/28、维度 896/1024/768 各异）+ `project_expert_hidden`（跨维度投影统一 1024，同维度零开销）；验证 PASS（`tmp/verify_expert_forward.py`：3 专家循环加载 + 投影统一）
- [x] **MoE 融合前向 + 驻留缓存**（`f57e0c4`）：`forward_moe`（gate 路由选 top-k 专家 → 专家前向 → hidden 投影统一 → 路由权重加权融合；logits 取 dominant——跨专家 vocab 适配不同无语义加权）+ `_get_expert_model` 驻留缓存（预算 max_resident 默认 2，释放最久未用，内存安全）+ gate 输入维度投影（实测修复 mat 形状不匹配）；验证 PASS（`tmp/verify_forward_moe.py`：路由选中 / 融合 hidden(1,4,1024) / 第二次零重建 / 预算释放）
- [ ] **gate 训练**（随机初始 gate 路由偏差单专家——需训练才有意义路由；专家前向 grad 路径 + 优化器参数注册）——P507 后续专项
- [ ] 全脑运行验证（gate 选专家 + 切片加载 + 统筹选代进真实训练路径）
- [x] **gate 监督训练**（`a33cae7`）：`train_gate_step`（目标 softmax(-loss/temp) 低 loss 专家概率高 + KL 只更新 gate_proj，专家冻结只读，维度不匹配跳过）；验证 PASS（20 步：初始随机偏 qwen3.5 → 收敛 dominant=deepseek）；KL 塌缩 one-hot 概率质量欠佳 → 熵正则可优化登记
- [x] **多专家前向集成训练**（`36ebce2`）：`expert_batch_losses`（批次→各专家前向→自回归 CE，数据源闭环不再手工构造）+ `train_gate_from_batch`；训练循环接入（每 diffusion_interval 步+批次含 input_ids，低频零回归，记录 era_moe_gate_train/era_moe_best_expert）；验证 PASS（4 专家真实前向 loss deepseek 8.64 最低 → gate 3 步收敛 dominant=deepseek）
- [x] **全脑运行验证 PASS**（v9，决定性）：gate 训练在真实训练周期触发——Phase4a 训练步 4/8（`[P507] 循环加载专家/区域切片按需加载/前向完成/驻留预算换出`——4 专家真实前向，步 4 比步 2 晚 27s=前向耗时）；era_moe_gate_train/era_moe_best_expert 记录进 losses；**接入点三次对齐**（TrainingStepMixin=WholeBrainSystem 系统层不被训练循环调用 → engine.train_step:291 移植版被覆盖 → **最终 WholeBrainTrainer.train_step（whole_brain/training/__init__.py:236，MRO 确认 Phase4a 真实路径）**，`a01dfdf`）
- [ ] **启动不稳定**（登记，独立问题）：v5/v7/v8/v9 启动后 Phase4a 完成前后进程消失（无崩溃日志——疑似资源/环境抖动——多轮重启内存残留）；GPU 恢复+gate 验证均在成功轮次完成

## 六、GPU 诊断实证（2026-10-06）

- **现状**：Intel Arc 130T 驱动 32.0.101.9033 Status OK；torch 2.13.0+xpu 后端可用（`torch.xpu.is_available()=True`）；2048×2048 matmul 实测 PASS；2 步 backward 训练路径实测无 0xc06d007f。
- **为什么系统没用 GPU**：`scripts/start.py:68` 无条件 `TIANDAO_NO_GPU=1`——历史"P-崩溃根治"：PATH 注入 sycl9/mkl_sycl 加载成功，但系统全链+首次训练仍周期性 0xc06d007f（KERNELBASE.dll 延迟加载失败）→ 强制 CPU 稳定（实测 13+ 分钟 0 崩溃）。OpenVINO 推理（NPU>GPU>CPU）独立于该开关仍可用。
- **加速实测**：2048 matmul CPU 47ms → XPU 36ms（1.3x）；专家前向（qwen3-0.6b, 64tok）CPU 热 0.27s → XPU 热 0.16s（**1.7x**，首次含显存转移 8s）——Arc 130T 入门级，小 batch 收益有限。
- **落地**：`EraMoEGate(device="xpu")` 可选（默认 cpu 零回归，`3602fb4`）；**全链开关（start.py TIANDAO_NO_GPU 条件化）待全链实测**（历史崩溃场景，需验证稳定性后启用）。
- **全链实测（2026-10-06，决定性通过）**：临时环境变量空串覆盖 → 系统全链 + 首次训练（GPU/xpu）连续 19 步 `loss=15410→13869` **无 0xc06d007f**（历史崩溃场景未复现）；P502 调度器生效实证 `[P502] GPU 组队登记: 60 组件, 驻留3 排队57 使用41/10136MB`（显存预算+组队上限双门控，非一股脑冲 GPU）；`[Compute-Cohort] 算力调度器就绪: 设备池=['gpu','cpu','npu']`（通用算力调度，不只 GPU）。
- **恢复落地（`f77283d`）**：`scripts/start.py` 条件化——`setdefault("TIANDAO_NO_GPU","")` 默认开启 GPU（设 `=1` 显式关回退）；重启验证：`主设备: gpu | 训练: 启用` + 调度器驻留/排队正常 + API 200 + 无崩溃。

## 五、提交记录

- `45b7251` fix(model_tree): 语言模型树路径对齐
- `a320cb8` feat: EraMoEGate 世代专家路由组件 + 配置化注册
- `2f876c8` feat: generate_expert_regions 写侧切片装配（4 专家区域切片落盘）
- `c84b4a9` feat: 单例惰性补注册 + 训练循环认知统筹接入点
- `132d46a` feat: 循环加载（spec 完整落盘修复 + expert_forward + 维度投影统一）
- `f57e0c4` feat: MoE 融合前向（forward_moe）+ 专家驻留缓存

## 六、待立项/边界（诚实）

- 世代 MoE 完整前向（专家计算 + gate 训练）为大实现，分步落地（先切片 + gate 框架，再训练路由）。
- laya 决策模型走 bridge 模式（P415 外挂桥接），不参与 direct_inject 世代专家合并（同架构 qwen 系 4 专家为主）。
- minimax 为视频世界模型（待适配），yolo/sd/vctrl/piper 为桥接模型，均不参与语言世代专家。
