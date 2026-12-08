> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# Engines 层合并方案

> 生成时间：2026-06-26 02:27  
> 当前状态：engines/ 下 175 个子目录、2724 个文件，功能域碎片化严重  
> 目标：归并到 18 个功能域，消除同名变体、单文件薄目录、旧架构残留

---

## 一、现状诊断

### 1.1 规模
- 子目录数：175
- 文件总数：2724
- 最大单目录：models/（950 文件，占 35%）
- 第二大：core_legacy/（406 文件，旧架构残留）
- 单文件/薄目录（≤4 文件）：约 90 个

### 1.2 核心问题
1. **同名变体**：同一功能域被拆成多个目录，各自独立发展
2. **单功能薄目录**：大量目录只有 2-4 个文件，增加认知负担
3. **core_legacy 残留**：406 个文件待归位或删除
4. **models/ 膨胀**：950 个文件未按功能域拆分

---

## 二、合并映射表（175 → 18）

### 域 1：modeling（模型定义与管理）
**合并来源（7 → 1）：** models(950) + model(18) + parameters(4) + weights(24) + weight_management(2) + checkpoint(2) + predictor(16)
**合并后预估：** ~1016 文件
**说明：** 模型结构定义、权重管理、参数配置、预测器统一归入 modeling/。models/ 下的 950 文件按子功能域建子目录（如 modeling/architectures/、modeling/weights/、modeling/predictors/）。

### 域 2：training（训练与优化）
**合并来源（6 → 1）：** training(46) + train_system(12) + optimization(8) + reinforcement(2) + teaching(6) + evaluation(4)
**合并后预估：** ~78 文件
**说明：** 所有训练相关：训练循环、优化器、强化学习、教学策略、评估。

### 域 3：data（数据管道）
**合并来源（6 → 1）：** data(13) + datasets(6) + data_collection(2) + data_core(2) + data_management(2) + preprocessing(2)
**合并后预估：** ~27 文件
**说明：** 数据采集、数据集管理、预处理统一。

### 域 4：knowledge（知识系统）
**合并来源（4 → 1）：** knowledge(2) + knowledge_graph(20) + knowledge_management(2) + semantic(2)
**合并后预估：** ~26 文件
**说明：** 知识表示、知识图谱、语义索引。

### 域 5：inference（推理引擎）
**合并来源（3 → 1）：** inference(4) + inference_engine(2) + search(4)
**合并后预估：** ~10 文件
**说明：** 推理、搜索统一。

### 域 6：cognitive（认知架构）
**合并来源（8 → 1）：** cognitive(34) + consciousness(12) + attention(4) + memory(16) + context(4) + perception(30) + introspection(2) + concepts(6)
**合并后预估：** ~108 文件
**说明：** 认知核心：意识、注意力、记忆、上下文、感知、内省、概念。

### 域 7：evolution（演化与学习）
**合并来源（5 → 1）：** evolution(22) + self_evolving(6) + self_improve(10) + continuous(6) + continuous_learning(2)
**合并后预估：** ~46 文件
**说明：** 自我演化、持续学习统一。self_evolving 和 self_improve 是同一功能域的两个名字。

### 域 8：vision（视觉系统）
**合并来源（4 → 1）：** vision(54) + visual(28) + visualization(40) + video(2)
**合并后预估：** ~124 文件
**说明：** 视觉感知（vision 底层算法 + visual 上层管道）+ 可视化 + 视频。vision 和 visual 之前各自独立发展，合并后需整合接口。

### 域 9：language（语言系统）
**合并来源（5 → 1）：** language(8) + chinese(10) + tokenizer(2) + tts(2) + multimodal(8)
**合并后预估：** ~30 文件
**说明：** 语言处理、中文专项、分词、语音合成、多模态。

### 域 10：agents（智能体）
**合并来源（2 → 1）：** agents(22) + strategy(4)
**合并后预估：** ~26 文件
**说明：** Agent 框架与策略。

### 域 11：world（世界模型）
**合并来源（5 → 1）：** world_model(60) + physics(2) + simulation(6) + environment(4) + spacetime(2)
**合并后预估：** ~74 文件
**说明：** 世界模型、物理、模拟、环境、时空。

### 域 12：safety（安全与对齐）
**合并来源（5 → 1）：** safety(6) + alignment(2) + guard(8) + permissions(4) + security(10)
**合并后预估：** ~30 文件
**说明：** 安全、对齐、护栏、权限。

### 域 13：infra（基础设施）
**合并来源（15 → 1）：** logging(4) + monitoring(4) + storage(12) + recovery(2) + resilience(2) + health(2) + heartbeat(2) + hot_reload(6) + initialization(2) + registry(2) + updates(2) + patching(2) + resources(2) + backup(46) + sandbox(14)
**合并后预估：** ~104 文件
**说明：** 日志、监控、存储、恢复、热重载、初始化、注册、沙盒等运维基础设施。backup/ 的 46 个文件需先筛一遍——大部分可能是旧备份。

### 域 14：communication（通信与网络）
**合并来源（5 → 1）：** communication(2) + messaging(2) + networking(6) + distributed(6) + federated(2)
**合并后预估：** ~18 文件
**说明：** 通信、消息、网络、分布式、联邦学习通信。

### 域 15：pipelines（管道与编排）
**合并来源（4 → 1）：** pipelines(42) + execution(4) + tasks(4) + streaming(2)
**合并后预估：** ~52 文件
**说明：** 管道编排、任务执行、流处理。

### 域 16：hardware（硬件与设备）
**合并来源（5 → 1）：** hardware(6) + hardware_core(2) + device(2) + compute(10) + sensors(2)
**合并后预估：** ~22 文件
**说明：** 硬件抽象、设备管理、计算资源、传感器。

### 域 17：plugins（插件与扩展）
**合并来源（4 → 1）：** plugins(18) + plugin_system(2) + sdk(2) + packages(40)
**合并后预估：** ~62 文件
**说明：** 插件系统、SDK、包管理。

### 域 18：research（实验与研究）
**合并来源（20+ → 1）：** research(4) + 以下薄目录全部归入 research/experiments/ 子目录：
action(4), annotation(6), autoglm(4), claw(4), color_block(2), curiosity(2), demand(2), dream(2), edge(2), embodied(2), field_energy(2), game_theory(2), genetics(6), godel(8), grid_color(2), healing(2), hilbert(2), hyperframes(2), imagination(4), ising(2), liquid(10), llama(2), manas(2), mano(4), meditation(4), memetics(18), micro(2), minicpm(2), mirror_mind(2), moss(4), msa(2), mythos(4), odysseus(4), oma(4), omni(4), quantum(2), robotics(2), rsi(2), sana(14), shannon(16), spatialclaw(6), tesseract(4), thor(2), trellis2(8), ttt(4), turboquant(6), vibe(2), virtual_screen(2), waves(2)
**合并后预估：** ~250 文件
**说明：** 实验性模块、探索性算法、一次性原型。这些模块功能独立但尚未成熟到独立成域，统一放在 research/experiments/ 下按原名保留子目录。

---

## 三、特殊处理

### 3.1 core_legacy/（406 文件）
**处理方式：** 不归入上述任何域。先执行以下步骤：
1. 扫描 core_legacy/ 下所有 import 语句，画出依赖图
2. 仍在被其他模块引用的文件 → 移到对应功能域
3. 只引用自身且无外部调用者的文件 → 删除
4. 完成后删除 core_legacy/ 目录

### 3.2 以下目录直接删除（空壳或纯旧残留）
- dependency(2) + dependency_resolver(2) → 旧架构依赖解析工具，已被新架构替代
- tianlao_modules(6) → 拼音命名，违反命名规范
- llm_core(2) → 已被 modeling 域覆盖
- opencli(10) → 已被 communication 域覆盖
- stc(97) → 需确认是否为旧架构残留
- command(2) + shell(2) → 已被 infra 域覆盖
- response(2) + output(2) → 已被 pipelines 域覆盖
- desktop(4) → 已被 infra 域覆盖
- detect(10) → 已被 vision 域覆盖
- extraction(10) → 已被 data 域覆盖
- refine(10) → 已被 training 域覆盖
- validation(4) → 已被 safety 域覆盖
- quality(2) → 已被 training 域覆盖
- control(2) → 已被 infra 域覆盖
- topology(4) → 已被 infra 域覆盖
- indexing(2) → 已被 knowledge 域覆盖
- values(2) → 已被 safety 域覆盖
- neural(2) → 已被 modeling 域覆盖
- diffusion(4) → 已被 research 域覆盖
- services(34) → 需确认，可能归入 communication 或 infra
- components(2) → 已被 infra 域覆盖
- architecture(8) → 已被 infra 域覆盖
- modules(6) → 已被 infra 域覆盖
- integration(6) → 已被 pipelines 域覆盖
- deployment(2) → 已被 infra 域覆盖
- runtime(4) → 已被 infra 域覆盖
- code(12) → 需确认，可能归入 research

---

## 四、执行步骤（按顺序）

### 第 1 步：创建 18 个目标域目录
在 engines/ 下创建：modeling, training, data, knowledge, inference, cognitive, evolution, vision, language, agents, world, safety, infra, communication, pipelines, hardware, plugins, research

### 第 2 步：处理 core_legacy
扫描依赖 → 归位或删除 → 删除 core_legacy/ 目录

### 第 3 步：按合并映射表移动文件
按域 1-18 的顺序，逐个将来源目录的文件移到目标域目录。移动规则：
- 来源目录整体移到目标域下作为子目录（保留内部结构）
- 同名变体合并时，若文件名冲突，保留较新版本，旧版本加 `_legacy` 后缀

### 第 4 步：删除空目录和明确废弃目录
删除第三节列出的废弃目录

### 第 5 步：批量更新 import 路径
全量扫描 engines/ 下所有 .py 文件，将旧 import 路径替换为新路径。例如：
- `from engines.models.xxx` → `from engines.modeling.xxx`
- `from engines.self_evolving.xxx` → `from engines.evolution.xxx`

### 第 6 步：验证
- 运行 `python -m tiandao` 确认启动不报 import 错误
- 检查 engines/ 下子目录数 ≤ 20

---

## 五、预期结果

| 指标 | 当前 | 目标 |
|------|------|------|
| 子目录数 | 175 | ≤ 20（18 功能域 + research 子目录） |
| 文件总数 | 2724 | ~2000（去重 + 删 core_legacy 废弃文件后） |
| 功能域碎片 | 5 个 data 目录、3 个 knowledge 目录等 | 每功能域 1 个目录 |
| 薄目录（≤4 文件） | ~90 个 | 0 |
| 拼音/数字命名 | tianlao_modules 等 | 0 |

---

## 六、注意事项

1. **不要手动逐个移动文件**——写一个 Python 脚本来做批量移动和 import 替换，避免遗漏
2. **先处理 core_legacy**——它是最大的不确定性来源，406 个文件里有多少还有用是未知数
3. **models/ 的 950 文件不要一次性平铺**——在 modeling/ 下保留原有子目录结构，后续再按架构类型细分
4. **移动前先 git commit**——确保可以回滚
5. **每完成一个域就验证一次 import**——不要等全部移完再验证，出错时难以定位
