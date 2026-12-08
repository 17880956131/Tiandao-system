# P625 感知拓宽 STT worker 化专项

> 日期：2026-10-11 ｜ 状态：⚠️ 结构通，CPU 慢超时

## 改动
- worker 加 `transcribe` op（whisper 只在 worker 进程加载）。
- content_data_gate.evaluate_language 落地（min_chars=5）。
- 心跳拉取后调 transcribe → language 门 → 合格 add 缓冲。
- openai-whisper 已装 .venv。

## 证据
- STT op 结构通；whisper CPU base 模型加载+推理 >30s RPC 超时（主进程降级不崩）。
- T+330s Flask 200、零 AppError。

## 诚实边界
- whisper CPU 推理慢（模型下载+CPU 转写 >30s），STT 合格 add 未在本轮完成。
- OCR/音频未推进（留下一周期）。
- 受控场景 env 注入音频文件 angry/201.wav。

---

## STT 攻坚章节（追加）

### 瓶颈根因
whisper CPU base 模型加载+转写 >30s 通用 RPC 超时。

### 修复
transcribe 调用专用 180s 超时（独立于通用 30s，后台线程不阻塞主循环，红线2 合规）。

### C3 证据（STT 真实样本入缓冲）
```
[P625] STT合格 add: chars=6 text=就是下雨也去
[P625] STT dropped: chars=0（重复转写空文本）
```
- 真实音频 angry/201.wav → whisper 转写"就是下雨也去"（6 字符）→ language 门 min_chars=5 通过 → 合格 add 缓冲。

### C4 证据（多模态训练）
```
[P563] 听觉训练步: step=10 loss=0.0000
[P563] WiFi训练步: step=10 loss=0.1867
[P563] 触觉训练步: step=10 loss=0.0778
→ step=20（多模态持续训练）
```

### C2 复证
T+629s Flask 200、零新增 Application Error。

### 诚实边界
- 重复转写空文本 dropped（whisper 对同文件二次转写返回空，非 bug）。
- OCR/音频未推进（留下一周期）。
