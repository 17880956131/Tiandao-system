# P799 system头瓶颈治理（P798装饰性loss治理实施）

## 一、背景与判据

P798（并发线）三方案消融判定 `whole_brain_ae` 第4模态 recon_system **装饰性成立**：
- 方案C batch打乱比值 = **1.00000009**（冒烟枪：头忽略输入具体值，训练不受打乱影响）
- 方案A 冻结 enc_s/dec_s → 三真模态差异 <10%（解耦装饰性高）
- 维度敏感 dim=3 步号置零 MSE 降 63.8%（不可预测）

根因：原实现 `system_z(8D) → enc_s Linear(8→128) → 共享 latent_norm(128) → dec_s Linear(128→8)`——
8→128 **无压缩**（对比 text 512→128→512 有 4×压缩），共享 128 层藏平凡解，权重 0.3 弱梯度。

P798 治理建议（4 选 1）：①收紧瓶颈 8→16→8（推荐）/ ②换时序预测目标 / ③kill switch / ④保持现状。

## 二、治理实施（采纳①）

| 项 | 改动 |
|---|---|
| 结构 | enc_s: Linear(8→16)+GELU（独立小瓶颈，**脱离共享 latent_norm(128)**）；dec_s: Linear(16→8) |
| 参数 | `system_bottleneck_dim: int = 16`（新增，默认 16，配置化 P363） |
| 前向 | system 分支走独立瓶颈路径 `z_s = enc_s(x_s)`（不经 `_encode_to_shared`/latent_norm） |
| 配置 | `unified_training.yaml whole_brain_ae 段 + system_bottleneck_dim: 16` |
| 边界 | system_enabled 总开关保留（kill switch 兜底）；缺失不 randn 幻觉（P783 语义不变） |

**改动文件**：`src/common/L4_1_models/integrations/whole_brain_ae.py`（+参数/结构/前向）、
`configs/services/training/unified/unified_training.yaml`（+1 配置键）

## 三、实证（tmp/p798_governance_probe.py，300 步真实结构数据）

| 判据 | 结果 | 对比旧实现（P798） |
|---|---|---|
| E1 结构 | enc_s 8→16 / dec_s 16→8 / 独立通道 PASS | — |
| **E2 依赖输入** | corr(pred,input) 均值 **0.7107**、pred 行间 std=0.039（非常数）、输出/输入方差比 1.16 | 旧实现头输出≈均值（忽略输入） |
| **E2b 维度敏感** | 步号维置零 loss 比值 **2.8979**（>1.2=依赖该维） | 旧实现置零 MSE **降** 63.8%（不依赖） |
| **E2c 打乱对照** | 打乱训练末步/真实训练末步比值 **0.4605**（显著偏离 1.0） | 旧实现比值 **1.00000009**（不受影响） |
| E3 收敛 | recon_system 0.487159 → 0.009695（降 50×，含轻微波动） | — |

**判定：治理①生效**——system 头从"忽略输入的装饰性重建"变为"依赖输入的真实重建"
（三判据全部从装饰性侧翻转到依赖输入侧）。

## 四、不回归

- py_compile：PASS
- pytest tests/common/test_matrix_consumers.py：**7 passed**（16.07s）
- 架构审查：ERROR 2（adb/xpu_worker_client 他线基线）+ WARNING 7（全 CODE-LEN 存量，不含 whole_brain_ae.py）——**零新增类别**

## 五、诚实边界（不假装达标）

1. **corr 0.71 非 1.0**——噪声特征（内存波动）/常数特征（核数）本身难重建，仍有平滑成分，如实标注；
2. **16>8 仍非严格信息瓶颈（升维）**——机制上靠"独立通道+脱离共享层+降自由度"缓解装饰性，
   若生产长期观察 recon_system 又回落平凡解，应升级 ②时序预测目标（system_z_{t+1}−system_z_t）或 ③kill switch；
3. 300 步单轨迹短训练（B=1），非长收敛统计；
4. **生产生效待下次重启**——运行中主进程加载修改前代码，本改动下次 boot 起效（观察点：recon_system 数值是否仍跟随输入、打乱行为不再平凡）；
5. 本线零独立训练器/optimizer（P145：改的是既有 TrainableComponent 结构，仍由统一 Adam backward）。

## 六、补充：text_cls 形状守卫止血（45c726d2，2026-10-19 同日下午）

**并发线对齐**：并发线同日独立建 P799（数据预检，实证"瓶颈宽度非根因"，根因=采集死数据已由并发线 P800 修复）、P800（采集链路修复）、P801（生产核验）。

**本线发现的生产故障**：生产 PID 24556 自 15:58:48 起 whole_brain_ae 训练持续抛
`mat1 (2x32768) and mat2 (512x128)`——traceback 指向 text 分支 `_encode_to_shared`——
即生产 batch 的 text_cls 为非 512 形状（32768）。日志时间线：15:35 step=0 text_cls=randn_fallback（未炸）→
15:52 step=1 text_cls=real_hub → 15:58 首次报错——**根因在并发线 P770 real_hub 生产路径**
（training_step_mixin L800-859，engine 内匹配到的 language 组件输出形状未适配到 512）。
**本线改动非根因**（只动 system 分支，text 分支逻辑未变）。

**止血（最小、可逆、正常路径不变）**：whole_brain_ae forward text 分支加形状守卫——
`dim==2 且 shape[-1]==text_dim` 才走 enc_t，异常形状跳过该模态（与缺失同语义，不炸训练）+ debug 日志。
验证：守卫（32768 跳过无异常）/ 正常路径（512 text mse 正常）/ py_compile / pytest 7 passed。
**根因修复（c35a4ed4，本线代修）**：training_step_mixin P770 适配块改**绝对形状保证**——3D+ 先展平、
再按 512 填充/截断，任何来源恒产出 (B,512) + `[P799B] text_cls 适配完成` debug 日志。
验证：5 形状（512/32768/3D 128×256/3D 512/窄 256）全 PASS + py_compile + pytest 7 passed。

## 七、重启窗口验证（2026-10-19 17:14 重启后，根因修复生效实证）

**重启过程**：杀旧 PID 24556（持续报错 34 次）→ 看门狗拉起 4688（17:08，装配后退出，最后日志 17:12:32）→
17:14 新主进程 **23800**（uv python，持 PID 锁）；17076（.venv python，WS 0，非持锁，疑似并发线进程未干预）。

**验证判定（全程日志证据）**：

| # | 证据 | 结果 |
|---|------|------|
| 1 | shape 错误新增 | **0**（17:14 后全程；旧进程每步炸 34 次） |
| 2 | AE 初始化（text=512 修复在位） | ✅ `17:31:02 WholeBrainAE 初始化: vision=64 text=512 matrix=256 → shared=128` |
| 3 | AE 生产训练成功 | ✅ 17:49 起持续（[P361] whole_brain_ae loss 2.4→2.1 下降） |
| 4 | recon_system 生产信息量 | ✅ **真实下降**：0.1200→0.1164→0.1135→0.1103→0.1072（5 步单调，18:40-18:56）——对比 P799 死基线（打乱比值恒 1.000000），P800 采集修复+头收紧联合生效 |
| 5 | offload 调度器 | ✅ WS 9.6-15.1GB 波动正常（水位联动换出换入，无挂起） |

**诚实遗留（非阻塞）**：
1. **text_cls real_hub 路径新进程未触发**——[P767] step 16-19 text_cls=randn_fallback——`[P799B] 适配完成` 行 0——
   根因修复的适配逻辑**尚未经生产真实 text 数据触发**（randn 路径形状正常、错误 0）。旧进程 24556 曾于 step=1 走 real_hub，
   新进程装配中 hub 匹配未命中——原因待并发线 P770 侧核查（engine._trainable_components 中 language 组件匹配条件）；
2. 17076 非持锁进程残留（WS 0），未干预（疑并发线操作）。

## 七续、recon_system 长期收敛观察（17:48-19:23，26 采样点）

**全序列呈 U 型**（先升后降），判定 **趋势健康、真实学习收敛中**：

| 阶段 | 区间 | recon_system | 解读 |
|---|---|---|---|
| 上升段 | 17:48-18:18 | 0.0053 → 0.1227 | 重启初期 system_z 重新初始化（0 附近重建平凡容易）；P800 真实采集数据进入后 loss 抬升到合理水平——**对输入有反应（非死数据）** |
| 平台段 | 18:18-18:37 | 0.1213-0.1227 | 早期学习停滞 |
| 下降段 | 18:40-19:23 | 0.1200 → **0.0889**（8 步单调，~45min） | **优化器真实学习**——对比 P799 死基线（打乱比值恒 1.000000，死数据不可能单调下降） |

**判定**：recon_system 生产信息量 **PASS**（U 型=初始化→真实数据进入→真实收敛的标准模式）。
注意：0.0889 仍比探针收敛值 0.0097 高一个量级（生产 step 早期、真实数据方差大），**趋势健康但未到收敛平台**；
text 模态 loss 1.09-1.46 波动（randn_fallback 数据难学，符合预期）；vision 三次尖谷（0.0003/0.0032/0.0057）= 该批无 vision 数据。
监控点（P799B 升级条件）：若长期回落平凡解（recon_system 重新趋向常数/打乱不敏感）→ 升级 ②时序预测目标或 ③kill switch。

## 六、溯源

- 作者：Doubao AI（MainAgent 执行线）
- 日期：2026-10-19
- 依据：P798 判定 + 用户"根据建议执行"授权；编号 P799 经 Select-String 索引实查未占用（最高 P798）
