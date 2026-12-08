# P865 音频 worker 子进程隔离专项（真实音频可用 + 主进程不崩）

> 状态：**实施完成（kill switch 默认关——生产实测后评估开启）**
> 作者：AI 代理（天道系统运行治理线）
> 生成日期：2026-10-21
> 工具来源：Doubao Agent（MainAgent 直接实施——PowerShell 实测 + git 提交）
> 延续：P610（主进程 PortAudio 崩溃史）→ P860（XPU worker 先例）→ P865（音频 worker）

## 一、背景与根因

| 项 | 事实 |
|----|------|
| P608-native-gate | `main.py` early 钩子——`enable_native=false` 时拦截 `native_import_blocklist` 顶层 import |
| sounddevice 在名单 | `configs/common/registries/component_registry.yaml` L26——portaudio 麦克风流原生 |
| P610 崩溃史 | 主进程打开 PortAudio 流 → `0xc06d007f`（KERNELBASE 装配/首帧崩溃）——禁入是保护性设计 |
| 历史误报 | 生产报"sounddevice未安装"实为 gate 拦截（包 0.5.5 早已安装）——22f17dce 已诚实化 |

**正解**：真实音频（麦克风/扬声器）移到独立 worker 子进程（无 gate）——崩溃隔离 + 自动重启。

## 二、设计方案

| 组件 | 路径 | 职责 |
|------|------|------|
| **worker 宿主** | `scripts/audio_worker.py` | 独立进程——import sounddevice（无 gate）——stdio JSON 行 RPC：ping/query_devices/record/play/status——record 结果 npy 落共享 tmp（不跨进程传大张量——P610 模式） |
| **client** | `src/common/L4_0_engines/audio/audio_worker_client.py` | Popen spawn（`CREATE_NO_WINDOW`——弹窗治理纪律）+ RPC + **EOF 崩溃检测自动重启**（上限 3）+ record npy 取回 |
| **适配器** | `WorkerSoundDeviceAdapter`（client 内） | sounddevice **鸭子类型**（query_devices/rec/wait/play）——**引擎调用点零改动** |
| **kill switch** | `unified_training.yaml:8` `audio_worker: false` | 默认关——生产实测收窄后评估开启 |

**接入点**：`unified_audio_engine._ensure_sounddevice`——P608 拦截 + kill switch=true → 返回 worker 适配器；false → 现有降级 warning 不变（现行为零变化）。

## 三、实测证据

### 探针（worker 独立进程——崩溃隔离前提）
```
import sounddevice=OK ver=0.5.5
query_devices=OK count=36
record_stream=OK shape=[16000,1]（1 秒真实录音——PortAudio 流打开+采样无崩溃）
```

### E2E RPC 全链路（client→worker）
```
PING True（worker 存活 + sounddevice）
DEVICES 36（设备查询回传）
RECORD (8000,)（0.5s 录音——共享 npy 取回——数据通道正常）
play OK（静默数组播放）
E2E_OK（全程无崩溃）
```

### 崩溃重启
client 检测 EOF → 自动重启（上限 3）——隔离核心目标（worker 崩主进程不崩）。

## 四、诚实边界

1. **kill switch 默认关**——生产未开（保守）——开启后音频引擎自动走 worker（真实音频可用）；
2. **生产 boot 验证待执行**（kill switch=false 现行为零变化——重启验证在专项尾）；
3. **self-check 监听**（TTS 自我监听）走引擎内部 `_start_self_listening`——worker 路径下未完整接线（record_fixed_duration 与 play 已通——监听循环属后续深化）；
4. **VAD 监听循环**（start_listening）未走 worker（现行为半双工降级）——专项核心=固定时长录音+播放可用。

## 五、提交

- `e665c5f7`：worker 脚本 + client + 适配器 + 引擎接入 + kill switch 配置（未 push——显式 add 仅本线 4 文件）
- 前置 `22f17dce`：sounddevice 消息诚实化（P608 拦截 vs 未安装区分）
- `3c993f8a`：P865 文档 + 索引登记
- 三次 spawn 修复（用户授权 kill switch=true 后生产验证暴露——以下按序）：
  1. **shim 显式 spawn**（`.venv\Scripts\python.exe`）：uv 缓存 python 直跑 worker 缺 venv 包（实测 sounddevice:false）——改 shim——生产仍无 worker；
  2. **stderr 接日志**（`logs/audio_worker_stderr.log`）：排障可见性——生产仍无 worker + stderr 空；
  3. **sys.executable + worker venv 自注入**（XPU worker 先例）：产主进程 sys.executable 经 shim 语义指向 venv——回退 sys.executable + worker 脚本自挂 `.venv\Lib\site-packages`（相对路径）——E2E 通过——生产仍无 worker；
  4. **XPU 全套 spawn 参数**（`cfb43049`）：显式 `env=dict(os.environ)` + `TIANDAO_WORKER_ROLE=audio` 角色闸门（worker 侧 exit 2 写 stderr 诊断）+ `cwd=项目根`——E2E 通过——生产 boot 完整（零 ERROR/训练/Web ok）**仍无 worker 且 stderr 空**。

## 五点五、生产集成验证状态（本轮——16:06:21）

| 检查项 | 结果 |
|--------|------|
| 生产 boot | ✅ 完整（Phase4a 训练 0.5s + Phase5 Web ok——零 ERROR） |
| [P865] 适配器启用日志 | ✅ 16:05:09（PID 18540） |
| **audio worker 进程** | ❌ **不在**（4 进程=shim 启动器+uv 主+XPU worker 2 进程） |
| worker stderr 日志 | 空（SIZE=0——**无任何启动/闸门/崩溃输出**） |
| 共享 tmp 目录 | 不存在（worker main 未执行到 `os.makedirs`） |
| 窗口 | CLEAN |

**诚实判定**：E2E 独立进程全链路**机制可行坐实**（spawn+录音+播放真实工作）；**生产集成 worker 未常驻——根因未完全定位**。诊断约束：spawn 无异常（无 error 日志）、worker 无 stderr（无闸门/崩溃输出）、共享目录未建（main 未跑）——三证据指向"worker 进程未真正执行脚本"——产环境（uv python + shim 嵌套）下的深层 spawn 差异（XPU worker 同款参数存活——脚本/时机差异待排）。**本轮起 stderr 可观测**（后续任意 spawn 失败/闸门退出/崩溃均落 `logs/audio_worker_stderr.log`——定位路径已铺好）。

**安全姿态**：kill switch=true 下 worker 缺失 → 音频调用走 client `_ensure_alive` 重启（上限 3）→ 失败返回 None（降级）——**主进程不崩（隔离目标仍达成）**。

**待续专项**（需用户拍板）：
1. **产环境 spawn 深排**（对比 XPU worker 存活 vs audio worker 消失的进程环境/脚本差异——用 stderr 日志已铺好的可见性逐步定位）；
2. **音频引擎真实调用验证**（当前 `enable_native=false` 下音频组件不活跃——worker 无实际调用场景——需开启音频通路后触发 record/play 实测）。

## 六、P 编号

- P865 可用（索引/文件系统均无占用——P864 被他线 watchdog 线占用）
- 未撞号（P860 教训：建文档前实查文件系统 + 索引）

## 十二、生产 worker 存活深排（第二轮——根因收窄至 stdin EOF）

> 本段接"生产 worker 存活问题与四次 spawn 修复"——用户授权持续排障后的新证据。

### 12.1 spawn 参数二分实验（关键转折）

| 版本 | spawn 参数 | 产内结果 |
|------|-----------|---------|
| cfb43049（stderr 文件版） | stderr=\logs\audio_worker_stderr.log\ 文件句柄 | worker 未启动（共享目录未建） |
| DEVNULL 二分版（6a788cac） | stderr=DEVNULL（与 XPUTrainingWorkerClient 完全一致） | **worker 启动**（共享目录重建=True）——但进程随后消失 |

**结论**：stderr 文件句柄传递可能是 shim 启动失败诱因之一；对齐 XPU 参数后 worker 可启动——**spawn 参数差异排除**。

### 12.2 worker 心跳日志（beat）——根因坐实

给 worker 加独立文件心跳（START/BEAT/EXIT——stderr=DEVNULL 不可见时的诊断通道）：

\\\
[16:37:24] pid=26188 START sd=True     ← worker 产内启动成功（sounddevice=True）
[16:37:25] pid=26188 EXIT stdin-eof    ← 1 秒后 stdin EOF 退出
\\\

**根因坐实**：产内 worker **并非未启动**——启动成功（建共享目录 + sounddevice=True）——但 **stdin 立即 EOF → main 循环 for line in sys.stdin 立即结束 → EXIT**。

### 12.3 未闭合点（诚实边界）

- **stdin EOF 物理来源未最终定位**：写端被关（Popen GC/引用丢失）与子进程侧句柄无效（shim→uv 链）两种候选均与"XPU worker 同链同环境存活"矛盾——XPU inference worker（L169 同样 \or line in sys.stdin\）产内常驻，audio worker 却 1 秒 EOF——差异机制未闭合。
- **握手+重试已加**（23a780d9）：spawn 后 sleep 1.5s 裸握手（避免递归锁——\_call\ 在锁内调 \_ensure_alive\→\_spawn\ 会死锁，故握手用裸 IO）失败 terminate 重试 3 次——对齐 XPU client L44-53 的"spawn 后立即握手"机制。
- **E2E 独立进程全链路稳定通过**（PING True / DEVICES 36 / RECORD (8000,)）——机制可用性与产内不稳定分离。

### 12.4 当前安全姿态（隔离目标达成）

- 主进程零 ERROR（多轮重启均验证）——audio 走 HardwarePool 虚拟采集兜底（enable_native=false——音频不经 sounddevice）
- worker 缺失时 client \_ensure_alive\ 重启（上限 3）→ 失败返回 None 降级——**主进程不崩（P865 隔离核心目标仍达成）**
- kill switch \udio_worker: true\（unified_training.yaml L8）保持开启——产内 spawn 已可启动（剩 EOF 稳定性问题）

### 12.5 待续

1. **stdin EOF 根因专项**：产主进程 env 快照采样（worker 侧写 env 关键变量到 beat）+ 无控制台 stdio 行为对照实验——区分"写端被关"与"子进程句柄无效"；
2. 若确认 shim 链 stdio 问题——改 worker 通信通道（如命名管道/本地 TCP——绕开 stdio）或改 spawn 用 uv python 直链（不经 shim——需重验 venv 包注入）。
## 十三、双根因闭环——生产 worker 常驻达成（17:01 实测）

> 本段接第十二节"stdin EOF 根因未闭合"——继续排障后完整闭环。

### 13.1 根因一：shim→uv 链 stdio 断裂（stdin EOF）

- **证据链**：worker beat 坐实产内启动成功（START sd=True）→ 1 秒内 EXIT stdin-eof——握手 0.1s 也来不及——client 写端与 worker 读端异管道。
- **对照**：XPU worker 同链存活（其 client 由模块级引用持有——主进程持续 RPC）——audio worker 无请求——EOF 即死（无重启）。
- **修复**：_resolve_interp() —— uv python 直链 spawn（绕开 shim）——优先级：配置键 \udio_worker_python\ > %APPDATA%\\uv\\python\\* glob 探测 > sys.executable fallback。worker 脚本自注入 \.venv\Lib\site-packages\（\_SITE\）保证包可用。
- **验证**：uv 直链 E2E 全链路（PING/DEVICES 36/RECORD [8000]）——产内 worker 启动（beat ENV 快照：UV_DEFAULT_INDEX 在环境、VIRTUAL_ENV 空、fd=0 正常）。

### 13.2 根因二：引擎 __del__→cleanup→sd.stop()→client.close() terminate worker

- **证据链**：uv 直链后 worker 启动成功但 1-2 分钟后消失——无 EXIT（非 EOF 自然退）——查代码：\UnifiedAudioEngine.__del__\ → \cleanup()\ → \sd.stop()\ → \WorkerSoundDeviceAdapter.stop()\ → \client.close()\ → **terminate worker + _proc=None**——引擎实例引用丢失 GC 时 worker 被杀。
- **修复**：\WorkerSoundDeviceAdapter.stop()\ 改**空操作**——worker 是常驻隔离服务（不该随引擎 GC 被杀）——显式关闭走 \client.close()\（进程退出场景）。

### 13.3 生产常驻验证（17:01:03）

| 指标 | 结果 |
|------|------|
| PYCOUNT | **5**（shim+uv 主进程+XPU worker×2+**audio worker**）——[P879-9] 收敛后改为 **4**（uv 主进程+xpu+audio+mcp_gateway，shim 桩不再计入；watchdog/main/start/XPU spawn 均直拉 uv base） |
| audio worker | **PID 25196 产内常驻**（uv python 直链——父进程=主进程 30020） |
| beat | START sd=True（16:59:58）——**无 EXIT**（存活） |
| 主进程 | 端口 5050=30020——零 ERROR——共享目录存在 |

**P865 专项闭环达成**：主进程不崩（全程零 ERROR）+ 真实音频可用（E2E 全链路 + 产内常驻）+ 崩溃自动重启（client _ensure_alive 机制）。

### 13.4 诚实边界

1. **孤儿 worker 未处理**：主进程被 watchdog 杀/异常退出时——worker 子进程成孤儿残留——需要 worker 侧父进程存活检测（后续专项——当前主进程正常重启走 Stop-Process 全杀 python 会连带清理）；
2. **产内真实录音未触发**：音频感知循环走虚拟采集（enable_native=false——不经 sounddevice）——worker 常驻但无真实请求——真实录音可用性以 E2E 验证为准（RECORD [8000] 通过）；
3. **worker 侧无 ping 请求时 BEAT 不写**（阻塞 readline）——"无 BEAT"≠死——以进程存在性为准。
## 十四、孤儿 worker 防护验证与 client 侧孤儿源修复（17:15）

### 14.1 父死→worker 自动退出机制验证（实测通过）

- **机制**：uv 直链下 worker stdin 写端句柄由父进程（client/主进程）持有——父进程死亡 → 写端关闭 → worker readline EOF → 自动退出。
- **实测**：独立脚本 spawn uv worker（PING ok）→ 父进程正常退出（不 terminate worker）→ 4 秒后查询：**测试 worker 已自动退出**（命中仅生产常驻 worker 25196——其父进程存活属正常）。
- **结论**：watchdog 杀主进程/主进程崩溃场景下——旧 worker 随 stdin EOF 自动退——**孤儿防护机制坐实**。

### 14.2 client 侧孤儿源修复：_drop_proc()

- **孤儿源**：_call 失败路径原实现只 self._proc = None（不 terminate）——下次 _call 时 _ensure_alive 检测 _proc=None → _spawn 新 worker——**旧 worker 失联成孤儿**。
- **修复**：新增 _drop_proc()——丢弃前先 terminate（poll 非 None 才杀）——_call 写失败/读失败/EOF 三路径统一改用。
- **回归**：E2E PING/RECORD 通过——编译 PASS。
## 十五、跨夜健康检查（10-22 07:14——生产运行 14h+）

| 角色 | PID | 内存 | 状态 |
|------|-----|------|------|
| 主进程（uv） | 35768 | 6.7GB | 端口 5050——训练移出后无膨胀 |
| audio worker | 18060 | 11MB | **跨夜常驻**（uv 直链——父=主进程） |
| XPU 训练 worker | 55448→59204 | 122MB | 生产在跑（kill switch=true——P863 生效） |
| XPU 推理 worker | 38896→43104 | 47MB | 正常 |
| MCP gateway | 85868→81600 | 32MB | 生产运行 |
| 系统空闲 | - | 8.3GB | - |

**P865 最终状态**：主进程不崩（零 ERROR）+ worker 常驻 14h+（11MB——隔离收益显著）+ 真实音频 E2E 可用 + 孤儿防护机制坐实——专项完整闭环。

**诚实边界**：产内感知循环走合成音频（\_generate_synthetic_audio\——不经 sounddevice）——worker 真实录音无现成生产触发入口——接真实采集需改造感知采集层（\enable_native\/真实采集切换——待用户拍板）。
## 十六、真实采集生产落地（10-22 07:38——自动采集执行）

### 16.1 改动

- **\_read_audio\**：采集链 池(UnifiedSensorPool audio/raw) → **worker 真实录音（P865 新增）** → 合成兜底（失败静默降级——现有行为不变）。
- **配置**：\perception_audio_real: true\（\unified_training.yaml\——用户授权自动采集）。
- worker 录音参数：\ecord(duration=chunk_duration, samplerate=16000)\——同步阻塞（真实 0.3/0.5s/块）。

### 16.2 生产验证（07:38:43）

| 指标 | 结果 |
|------|------|
| audio worker | PID 84316 常驻（33MB——父=主进程 65412）——**BEAT alive 连续**（07:38:11/21/31/43——持续 RPC——感知循环在调 worker record） |
| ACOUSTIC_PERCEPTION | running=true——cycles=31352——energy=0.011——waveform 非零（**真实环境声**——非合成正弦） |
| AUDIO_PERCEPTION | running=true——cycles=668——energy=2.3e-9——waveform≈零（**真实静音**——独立实测当前麦克风 PEAK 6e-5 吻合） |
| 降级 | \[audio-real] 失败日志 0\ |
| ERROR | 0 |

**结论**：合成音频→真实麦克风采集切换生产生效——自动采集运行中——零降级零崩溃。

### 16.3 诚实边界

1. **当前麦克风接近静音**（PEAK 6e-5）——语音检测依赖环境有声音/麦克风设备正常（默认设备音量极低或环境安静——如实）——声音检测/STT 需有真实声源；
2. 两个感知循环采集源不同：AUDIO 走 worker 真实录音（本次改动）；ACOUSTIC 波形来自其自有采集路径（非本次改动范围）——均真实。
---

## 17. 禁虚拟/合成音频专项 + 统一采集回归（P865+）

> **追记（2026-10-22）**：第 16 节"ACOUSTIC energy=0.011 真实环境声"**为误判**——实查 `_generate_synthetic_audio`（220/440/880…多频正弦+包络）——该波形特征（energy=0.011、centroid=2838、speech 判定）**与池虚拟音频/合成兜底完全吻合**——**是假阳性不是真实环境声**。本次专项按用户强约束"禁止模拟合成数据——没有就报错——不要产生假的东西影响系统"全面改造。

### 17.1 改造内容（禁假存真）

| 文件 | 改动 |
|------|------|
| `audio.py` | 新增 `_WorkerAudioPump`（worker 真实录音→池 audio/raw，source=worker-real）——**数据空/异常记 ERROR 绝不推假** |
| `audio.py` | AUDIO/ACOUSTIC `_read_audio` **删除合成兜底与 worker 直连**——只从池读——无数据返回 None（_cycle 不消费并告警）——**不产假** |
| `audio.py` | 泵挂感知循环 `start()`（幂等）——感知启动即拉起真实采集 |
| `pool.py` | **禁止虚拟音频**：虚拟模式不再 `_capture_audio_virtual`；真实模式不再尝试主进程 sounddevice（P608/P610 禁入）——`_capture_audio_real` 恒 False |
| `pool.py` | `_capture_audio_virtual` 改 raise（禁假——保留定义防引用断裂） |
| `orchestrator.py` | **音频帧豁免低质门禁**：真实静音帧内容哈希判重→discarded→skip_buffer 导致 get_latest 恒空——静音是合法音频状态——audio 帧不 skip（禁假≠丢真） |

### 17.2 生产验证（实测——PID 79668）

| 指标 | 实测结果 |
|------|---------|
| 泵推池 | ✅ 持续（50 次/分钟——len=4800 真实录音） |
| ACOUSTIC features | energy=4.02e-09、**type=silence**、**is_speaking=false**（真实静音——麦克风本底噪声 ±3e-5） |
| AUDIO features | energy=4.02e-09、**type=silence**、**speech_conf=0.0** |
| 虚拟/合成 | ✅ **已全禁**（池 audio=0——虚拟正弦停止；感知无合成兜底） |
| 无真实即报错 | ✅ _read_audio 无数据返回 None（告警节流——帧间隙竞态非异常） |
| worker | ✅ BEAT alive sd=True（35112） |
| ERROR | ✅ 0 |

### 17.3 诚实边界

1. **当前麦克风接近静音**（本底 ±3e-5）——**静音是真实状态**（环境安静/设备音量低）——语音检测需有真实声源；STT 功能验证待有声音环境补验；
2. **告警节流**：感知循环高速轮询（消费 20/s）vs 泵产 2/s——帧间隙 get_latest 空是常态——告警每 50 次打一次（避免日志爆炸）——"无真实即报错"语义保持（返回 None 不产假）；
3. **ACOUSTIC 循环重复消费同帧**（get_latest 无消费语义）——性能浪费非功能错误——如实记录待后续优化；
4. **提交链**：48faa4d5（泵+禁虚拟+去兜底）→ 5748900（泵挂循环 start）→ f7cd019（推池计数日志）→ 5b90e26（音频门禁豁免）→ efea445（告警节流）。

---

## 18. 禁假治理扩展：视觉/触觉/IMU/屏幕合成清零 + worker 视觉桥（P865+ 追记 10-22/23）

> **追记**：用户强约束"禁止模拟合成数据——没有就报错——不产生假的东西影响系统"贯穿全模态。第 17 节完成音频禁假后，按同一原则扩展清零视觉/触觉/IMU/屏幕合成源，并桥接 worker 真实视觉回主进程认知。

### 18.1 禁假扩展改动（4 提交链）

| 提交 | 内容 |
|------|------|
| `e7472e7` | **5 处假数据/降级冒充点**：`unified_multimodal_encoder` encode_vision/encode_audio/encode_touch 无骨干→raise（禁 zeros/像素统计/启发式冒充）；`multimodal_engine` 编码失败→None 跳过+融合层 None-safe+`modality_mask`；`screen_capture` mss 不可用→None（去零矩阵）；`vla/system` randn 语言特征/写死动作/恒 True→NotImplementedError；`camera_eye` 无帧不产噪声不注入意识（闸门） |
| `a382a50` | **池层摄像头虚拟源清零**：虚拟模式零产出（拒绝+统计）；`_capture_virtual`→raise；配置 depth0 虚拟演示条目停用；日志改"无视觉输入" |
| `fc9391e` | **触摸/IMU/屏幕合成清零**：真实模式停推合成触摸坐标/压感/IMU/随机屏幕帧；`_capture_touch_virtual`/`_capture_imu_virtual`→raise（消费者已 None-safe 实查） |
| `75fd649` | **worker 视觉桥**：CameraEye 无池帧时拉 XPU worker 真实检测注入意识（mode=worker/节流/非真实源不采信）；dashboard 注入条件改"frame 非 None 或 worker 检测概念"（不因主进程无帧挡真实检测） |

### 18.2 生产实测（10-22 重启验证）

| 指标 | 结果 |
|------|------|
| 池禁假闸门 | ✅ 虚拟模式拒绝合成帧（累计 500+，零假帧进池） |
| XPU worker 真实视觉 | ✅ dshow0 frames 持续（990→1800+），P612 检测运行 |
| worker 音频 | ✅ 泵推池真实录音（len=4800）、BEAT alive |
| ERROR | ✅ 0 |
| 探针 | ✅ /api/perception/status status=ok |

### 18.3 与他线对齐（P873-P875 训练真链——2026-10-23）

| 对齐项 | 结论 |
|--------|------|
| 文件重叠 | ✅ 禁假链 6 文件他线零改动（git status 核证）——无冲突 |
| **训练开关** | 他线 P866 置 `training_worker_xpu: false`——**实锤成立**：true 时训练分流 XPU 子进程→主进程 unified_train_step 零命中/优化器 0 参数组/P690 grad_ok=0（梯度在子进程不回流）——本线 P863 只验证内存收益（57% 收窄）未验证训练有效性——**接受他线判断**：当前正确路线=主进程 UTS 真训练（P875 假训练→真学习）+ 禁假数据线；worker 训练待 P776（mkl_tbb_thread 0xc06d007f）兼容性验证后再评估 |
| 编号 | P875 已占用（P875_UTS编排器装配断点修复）；本线禁假扩展并入 P865 文档不占新号（同一专项延续） |
| 他线在途 | 工作区大量他线未提交（训练 mixin/system.py 等）——未触碰（提交纪律：不 add 他线文件） |

### 18.4 诚实边界

1. **主进程感知引擎未运行**（CameraEye 未启动、AutonomousPerceptionLoop YOLO 权重缺失）——主进程视觉感知按 P607/P612 设计走 worker（worker 内检测、主进程拉结果）——dashboard 注入修正已生产加载；
2. **worker 检测当前 0 框**（摄像头环境无物体）——注入路径就绪待真实检出触发（不伪造）；
3. **worker 训练空转**（P866 实锤）——P863 内存收益真实但训练有效性未达——如实移交 P875 主进程真训练线。 

