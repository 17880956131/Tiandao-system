# P971 learn_orchestrator 挂载接线

> 作者：天道系统 AI 助手（SubAgent，完全访问模式；用户授权实施）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P968 边界（缺 system_mount 挂载扩展点）。

## 挂载点定位尝试
- P903 先例 `_ensure_worker_pump` 在 src/ 全库未命中（挂载点文件/函数名与 P903 文档记录不一致）。
- 未在未确证挂载扩展点的情况下硬编启动调用（延续 P968 纪律，避免破坏 P484 启动进程拓扑）。

## 结论（边界登记，零代码改动）
- get_learn_orchestrator() 已惰性触发 9 步 bootstrap（幂等 fail-soft）；主动挂载需先精确定位 boot 挂载扩展点（main.py boot 顺序/同类 orchestrator 挂载范式）。
- 本项不硬编；登记待"精确定位挂载点专项"。

## 回退
- 零改动=无需回退。

---

## 补轮：追溯 _ensure_worker_pump

### P903 文档上下文
- L44-46：P903 称在 `phase1_init_mixin.py` Phase1 新增幂等 `_ensure_worker_pump()`（try/except fail-soft）。

### 换策略实查
- 语义搜 `WorkerAudioPump/_WORKER_PUMP`：真实实体在 `cognitive/perception/loops/audio.py` + `hardware/.../pool.py`（音频采集 loop 存在）。
- 但 `src/common/L5_1_system`（phase1/boot 层）grep `audio_pump/ensure_worker/init_audio/WorkerAudio` **0 匹配**——P903 描述的 phase1 挂载调用当前代码树不存在。

### 结论（doc/code 不符登记）
- P903 文档所记 phase1 挂载改动未在当前代码落地（或已回退）；与 P965 CognitiveWeightStack 同类"文档名≠代码真名"情况一致。
- learn_orchestrator 挂载扩展点仍待专项定位；本项不硬编。
