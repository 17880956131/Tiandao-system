# P661 tokenizer 接线专项——语言模态真嵌入（消费层最后一块）

> 周期定位：P656-P659 OCR 文本存 lang_text、STT 转写存文本；input_ids 此前为 schema 对齐占位（randint，P636/P647 既定）。
> 本轮接真实 tokenizer：OCR/STT 真实文本 → QwenBPE encode → 真实 input_ids 入采样批次。
> ⚠️ 并行线 P662 production 观察在跑（pid 锁持有）——本周期只做代码+独立验证，系统级批证据错峰待 P662 结束后复跑。

---

## 一、tokenizer 勘察结论（入口/缓存）

- **同族 tokenizer**：std 语言编码器（DeepSeek-R1-Distill-Qwen-1.5B）配套 **QwenBPE**，实例挂在引擎 `_standard_language_tokenizer`（`whole_brain_standard_lang_mixin.py` L189 `QwenBPE.resolve`）。
- **缓存路径**：`data/vocab/qwen_bpe/tokenizer.json` + cache_dir；vocab_size=151936。
- **全局 accessor**：`whole_brain_standard_lang_mixin._STD_LANG_ASSEMBLED_INSTANCE`（装配成功的引擎实例），start.py 心跳经此取 tokenizer，不重复加载。
- **API**：`tok.encode(text, max_len=64) -> List[int]`；`tok.decode(ids) -> str`（qwen_bpe.py L87/L126）。

## 二、接线设计（start.py 心跳，已改）

- 心跳循环前新增 `_p661_encode(text)`：
  1. 读 `tokenizer_wiring.enabled`（默认 True）；关→raise→回退占位。
  2. 经 `_STD_LANG_ASSEMBLED_INSTANCE._standard_language_tokenizer` 取 tokenizer；None→raise→回退占位。
  3. `tok.encode(text, max_len=64)`，pad/truncate 到 64 → 真实 tensor。
  4. 异常 → `[P661] tokenizer 不可用，回退占位` 日志 + randint（仍由 P392 clamp 保护）。
- **替换两处占位**：STT（L917 原 randint）+ OCR（P659 块原 randint）→ `_p661_encode(真实文本)`。
- 配置开关新增 `tokenizer_wiring.enabled: true`（train_infer_loop.yaml，新可选键，不改既有值）。

## 三、独立验证（不 boot 系统，tmp 脚本已删）

- QwenBPE 独立加载 + encode/decode 可逆复核原文：
  - `tokenizer loaded: True / vocab_size: 151936`
  - TEXT "天道系统 P661 OCR 测试" → ids[0:8]=[35727,44793,72448,393,21,21,16,80577] → decode='天道系统 P661 OCR 测试' ✓ 可逆
  - TEXT "就是下雨也去" → ids=[99486,111926,74763,85336] → decode='就是下雨也去' ✓ 可逆
- 真实 ids 界内（max=111926 < 151936），天然不越 P652 embedding 词表；P392 clamp 仍作兜底。

## 四、工程闭环（代码部分）

- ruff All passed（start.py）；pytest test_p616 5 passed；py_compile OK。
- training_step_mixin.py 未改（仍 1000 行整）。
- 不塞假数据：真实文本→真实 token ids（可逆可复核）。
- tmp p661_ 脚本已删。

## 五、诚实边界

- **系统级批证据未取（P662 线在跑，pid 锁持有）**：采样批次 input_ids 非占位日志、language/bridge loss 非零 run_id 配对——错峰待 P662 结束（pid 锁清）后复跑补证。本周期交付=代码接线完成 + 独立 tokenizer 可逆验证。
- input_ids 仍为单样本 64 维（max_len=64，短文本 pad 0）；与既有采样器 flatten/pad 形状收敛兼容。
- 不自行 git 提交。

## 六、回滚

`git diff scripts/start.py`：撤销 `_p661_encode` helper + STT/OCR 两处 randint 替换；配置 `tokenizer_wiring.enabled: false` 即回退占位路径。

---

## 七、系统级批证据（补证轮，P662 结束后 boot）

> 注：P662 线 production 观察期间对工作树做了干净 checkout，P661 未提交的 start.py/yaml 编辑被回退；补证轮已**重新应用**全部 P661 改动（helper + STT/OCR 替换 + tokenizer_wiring 块）后 boot。

受控场景：env 注入 STT_AUDIO=201.wav（转写"就是下雨也去"）+ OCR 受控图（p656_ocr_sample.png）。

### input_ids 来源确认（真实 encode，非 randint 占位）
- OCR：`[P661] 真实编码: ids[0:6]=[35727, 44793, 72448, 393, 21, 20] text=天道系统 P656 OCR 测试`
- STT：`[P661] 真实编码: ids[0:6]=[99486, 111926, 74763, 85336, 0, 0] text=就是下雨也去`
- ids 与独立可逆验证完全一致（35727/44793/72448 OCR；99486/111926/74763/85336 STT），确认 input_ids=encode 输出非 randint。

### 采样批次 + loss 配对（run_id=R0001）
- `[P646] 触发 run_id=R0001 source=autonomous buf_writes=20`
- `[P627] 多模态批次采样: keys=['source','lang_text','touch_flat','wifi_csi','input_ids'] writes=24 run_id=R0001`（input_ids 真实编码在批次）
- `[P361] 组件 language_four_head 训练成功, loss=0.0349 run_id=R0001`
- `[P361] 组件 multimodal_language_bridge 训练成功, loss=2.1325 run_id=R0001`

### 工程闭环（补证轮）
ruff All passed；pytest test_p616 5 passed；audit CRITICAL=0/ERROR=2 存量/WARNING=2 存量；config_router 实读 interval=60 min=32 tw=True；15min 0 AppError；training_step_mixin 未改（1000 行）；tmp p661_ 已清。

**达标结论**：input_ids 真实编码（可逆可复核）+ language_four_head/bridge loss 非零 run_id 配对——P661 验收 ① 证据齐。

