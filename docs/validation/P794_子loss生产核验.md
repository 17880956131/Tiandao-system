# P794 子loss生产核验

> **背景**：P793（子loss日志增强 + WeightSafety步级聚合EMA基线治理）探针4场景达标后，生产boot核验待做。本线只读观察，不改生产逻辑。
>
> **创建日期**：2026-10-19
> **作者**：AI助手（SubAgent）
> **生成模型**：豆包专业版
> **工具来源**：PowerShell + 生产日志只读分析

---

## 一、锁状态检查

### 1.1 任务预期 vs 实查

任务预期锁持有者为 PID 57972（P793记录的boot进程）。实查发现锁已被他线/看门狗更换：

| 项目 | 任务预期 | 实查结果 |
|------|---------|---------|
| PID文件持有者 | 57972 | **45208** |
| 进程状态 | 可能存活/已让出 | **45208存活**（05:48:02启动） |
| 启动命令 | main.py start | `python.exe main.py start --no-browser --port 5050` |
| CPU时间 | — | 39314.7s（~10.9h CPU） |
| 内存占用 | — | 17092MB（WS） |

### 1.2 处理方式

- PID 45208为他线/看门狗拉起的生产进程，**不杀不强占**，纯只读观察。
- 该进程启动时间（05:48:02）晚于P793代码提交时间（01:28:12），**已加载P793修复代码**。
- 核验窗口结束时（~08:17），PID 45208已退出，看门狗拉起新boot PID 45636（08:17:01启动），本线不干预新boot。

### 1.3 资源评估

- 系统总内存32189MB，已用29473MB，可用2716MB（8.4% free）。
- PID 45208单进程占用17092MB（53%系统内存）。
- 内存高水位但进程稳定运行2.5h+无OOM崩溃。
- CPU light模式（d_model=64/cpu），14核可用。

---

## 二、boot重启确认（含P793修复）

### 2.1 P793代码加载确认

WeightSafety启动行（05:57:29）直接证实P793参数已加载：

```
2026-10-19 05:57:29 [INFO] WeightSafety: [P356] 权重安全已启用: interval=50, threshold=1.50, max_bad=3, ema_alpha=0.10, warmup=3
```

- `ema_alpha=0.10` — P793新增EMA基线参数 ✅
- `warmup=3` — P793新增warmup_ticks参数 ✅
- `threshold=1.50` — 判据1.5×未削弱 ✅
- `max_bad=3` — 连续3次判退化 ✅

### 2.2 进程时间线

| 时间 | 事件 |
|------|------|
| 05:48:02 | PID 45208启动（main.py start --port 5050） |
| 05:50:25 | [P561] 退化监控装配 |
| 05:57:29 | WeightSafety启用（EMA参数确认） |
| 05:58:13 | step=0首条[P767]三柱接回键生产 |
| 06:25:37 | **[P793] whole_brain_ae子loss首条生产行** |
| 06:28:39 | step=1开始 |
| 08:13:08 | step=24最后观测 |
| ~08:17 | PID 45208退出，看门狗拉起新boot PID 45636 |

---

## 三、坐实逐项（生产日志证据）

### 3.1 recon_system子loss生产首见 — ✅坐实

**P793修复（[P793]子loss日志块）在生产生效，首条证据：**

```
2026-10-19 06:25:37 [P793] 组件 whole_brain_ae 子loss: recon_matrix=0.0061 recon_system=0.0034 recon_text=0.0650 recon_total=0.0743 recon_vision=0.0022 run_id=R0001
```

五键齐全（recon_matrix/recon_system/recon_text/recon_total/recon_vision），全部有限值，无nan/inf。

**完整时序（去重后15个数据点，跨R0001-R0005）：**

| 时间 | run_id | recon_system | recon_vision | recon_text | recon_matrix | recon_total |
|------|--------|--------------|--------------|------------|--------------|-------------|
| 06:25:37 | R0001 | 0.0034 | 0.0022 | 0.0650 | 0.0061 | 0.0743 |
| 06:31:33 | R0001 | 0.0087 | 1.1330 | 18.5150 | 0.0037 | 19.6544 |
| 06:35:30 | R0001 | 0.0048 | 1.3419 | 42.5010 | 0.0035 | 43.8479 |
| 06:39:45 | R0001 | 0.0047 | 1.2959 | 44.2744 | 0.0036 | 45.5754 |
| 06:43:48 | R0001 | 0.0047 | 1.2032 | 44.7918 | 0.0036 | 46.0001 |
| 06:48:56 | R0002 | 0.0043 | 1.3260 | 44.2318 | 0.0041 | 45.5632 |
| 07:06:10 | R0002 | 0.0059 | 1.2572 | 41.5532 | 0.0071 | 42.8193 |
| 07:11:34 | R0003 | 0.0063 | 0.0100 | 40.0865 | 0.0079 | 40.1063 |
| 07:35:49 | R0004 | 0.0084 | 1.0724 | 29.4672 | 0.0111 | 30.5532 |
| 07:58:25 | R0005 | 0.0117 | 0.0174 | 18.8424 | 0.0122 | 18.8755 |
| 08:11:42 | R0005 | 0.0057 | 1.3034 | 14.5517 | 0.0119 | 15.8687 |

**判定**：recon_system生产首见坐实。P792记录的"子loss值未被生产日志打印"问题在生产消除。recon_system值在0.0034~0.0117区间波动（有限正），recon_total从46.0持续下降至15.9（训练有效收敛趋势）。

### 3.2 step连续推进零回滚 — ✅坐实

**[P767]三柱接回键生产行完整step序列：**

```
step=0  05:58:13  matrix_compact=real  vision_z=real_visual_features_64d  text_cls=real_hub
step=1  06:28:39  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=2  06:32:38  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=3  06:36:36  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=4  06:41:06  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=5  06:46:09  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=6  06:50:24  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=7  06:54:40  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=8  06:59:13  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=9  07:03:25  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=10 07:08:46  matrix_compact=real  vision_z=real_visual_features_64d  text_cls=real_hub
step=11 07:13:12  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=12 07:18:06  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=13 07:22:41  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=14 07:27:12  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=15 07:32:34  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=16 07:37:09  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=17 07:41:22  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=18 07:45:43  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=19 07:50:13  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=20 07:55:38  matrix_compact=real  vision_z=real_visual_features_64d  text_cls=real_hub
step=21 08:00:01  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=22 08:04:28  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=23 08:08:41  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
step=24 08:13:08  matrix_compact=real  vision_z=randn_fallback             text_cls=real_hub
```

**判定**：step=0→24连续推进，25步无间断、无回滚打断。对比：
- P789：3次误回滚阻断step推进
- P792：step=1被1次真退化回滚打断（未达step=2+）
- **P794（本线）：step=0→24连续25步零回滚**，P793步级聚合+EMA修复消除了跨组件量纲误判。

### 3.3 WeightSafety真退化检测保持 — ⚠️部分坐实

**已坐实部分：**
- threshold=1.50加载确认（05:57:29启动行）
- EMA基线自适应跟踪生效（零误判回滚）
- warmup=3生效（首3步只积累不判退化）
- 16条[P430 A9]行为异常检测WARNING（grad_norm_spike/spike_loss）均为告警级别，**未触发实际回滚**
- 全日志搜索"回滚到/恢复快照/rollback/权重恢复/触发回滚"零命中

**未坐实部分：**
- 生产窗口内（05:48-08:17，2.5h）**未出现自然真退化事件**，无法观察WeightSafety在生产中正确回滚。
- P793探针已验证4场景（含真退化回滚1次判据未削弱），生产窗口内无真退化可观测。

**判定**：判据1.5×未削弱（启动行确认），EMA修复消除了误判回滚（零误判vs P789三次/P792七次），但真退化正面拦截在本生产窗口未自然出现，依赖P793探针验证。

### 3.4 四键real复核 — ✅坐实

| 键 | 状态 | 证据 |
|----|------|------|
| matrix_compact | real（全程25步） | [P767]所有step行 |
| text_cls | real_hub（全程25步） | [P767]所有step行 |
| system_state/system_z | real | [P780] `keys=['system_state','system_z']` mem_used=88-90% cpu_cores=14 |
| vision_z | 交替real/randn_fallback | step=0/10/20=real_visual_features_64d，其余=randn_fallback |

**判定**：四键中三键（matrix_compact/text_cls/system_z）全程real，vision_z在step=0/10/20为real（每10步一次真实视觉特征注入），其余步为randn_fallback——如实记录，非全real但与P792基线一致（P792记录step=1 vision_z退回randn_fallback）。

### 3.5 backward持续（[P711] grads>0）— ✅坐实

- WholeBrainTrainingEngine_45208.log中87条[P711]梯度诊断行
- 典型证据：
  - `comp=language_four_head grads=130/173 (backward真实发生)`
  - `comp=multimodal_perception grads=6/6`
  - `comp=causal_reasoning_network grads=25/25`
  - `comp=pet_avatar_brush grads=3/3`
- 少数组件grads=0/0（如sft）属正常零梯度组件，非bug

---

## 四、全链路稳定性

| 项目 | 结果 |
|------|------|
| 进程存活时长 | 2.5h+（05:48-08:17）无崩溃 |
| step推进 | 0→24连续25步，~5.4min/步 |
| loss收敛趋势 | recon_total从46.0→15.9持续下降（训练有效） |
| nan/inf激增 | 无（除下述vision_understander存量） |
| 记忆回放loss=nan | **P430 A8存量再现**：16条loss=nan行，全部来自vision_understander组件，每~5min一次 |
| CPU竞争 | 14核，mem_used=88-90%，step间隔~5min（76组件遍历） |
| WeightSafety异常告警 | 16条grad_norm_spike/spike_loss WARNING，均非致命 |

---

## 五、不回归

| 检查项 | 结果 |
|--------|------|
| pytest test_matrix_consumers | **7 passed**（12.39s） |
| 架构审查 ERROR | 2条（adb_sensor_bridge + xpu_worker_client，他线基线存量） |
| 架构审查 WARNING | 7条（全CODE-LEN-001文件行数存量，training_step_mixin 1778行本就在列） |
| 新增类别 | **零** |

---

## 六、诚实边界

1. **锁状态差异**：任务预期PID 57972，实查为PID 45208。57972已退出，45208为看门狗/他线在05:48拉起的新boot。本线不杀不强占，只读观察45208日志。

2. **真退化检测未生产观测**：2.5h生产窗口内未出现自然真退化事件，WeightSafety正确回滚行为依赖P793探针4场景验证，不假装生产观测到回滚。但判据1.5×启动行确认未削弱。

3. **vision_z非全程real**：25步中仅step=0/10/20为real_visual_features_64d，其余22步为randn_fallback。如实记录，与P792基线一致。

4. **vision_understander loss=nan**：16条nan全部来自该单组件，属P430 A8存量问题，非本线引入。

5. **step推进速度**：~5.4min/步（76组件CPU light模式），P789已证环境约束。P793修复消除的是"回滚打断连续性"，不是"加速单步遍历"。

6. **新boot已启动**：核验窗口结束时PID 45208退出，看门狗拉起PID 45636（08:17）。本线不干预新boot，证据全部来自45208日志（已捕获归档）。

7. **本线零代码改动**：纯只读核验，零独立训练器/优化器/验证脚本，P145合规。

---

## 七、核验结论

**全坐实（3/3核心项 + 不回归）：**

| 核验项 | 判定 |
|--------|------|
| recon_system子loss生产首见 | ✅坐实（06:25:37首条五键齐全有限值） |
| step连续推进零回滚 | ✅坐实（0→24连续25步，对比P789三次误回滚/P792七次） |
| WeightSafety判据未削弱 | ✅坐实（1.5×启动行确认，零误判回滚） |
| WeightSafety真退化正面拦截 | ⚠️部分坐实（生产无自然真退化，依赖探针） |
| 四键real | ✅坐实（三键全程real，vision_z交替如实） |
| backward持续 | ✅坐实（87条[P711] grads>0） |
| 不回归 | ✅坐实（pytest 7 passed，架构审查零新增类别） |

**P793双修复生产验证通过：**
- 修复①（[P793]子loss日志块）：生产生效，recon_system/vision/text/matrix/total五键首次在生产日志可见。
- 修复②（步级聚合+EMA基线+warmup）：生产生效，step=0→24连续25步零回滚，对比P789/P792的多次误回滚，跨组件量纲误判已消除。

---

## 八、编号冲突记录

Select-String索引实查P794零命中（最高P793），按闸门采用P794。
