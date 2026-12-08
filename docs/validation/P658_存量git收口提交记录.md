# P658 存量 git 收口提交记录

> **性质**：治理线 P608-P653 期间累积的 src/configs/main.py/scripts 改动 + 未跟踪文档/tests 统一提交。
> **日期**：2026-10-12。**项目根**：C:\Users\17880\Desktop\Tiandao-system。

---

## 一、提交信息

- **commit hash**：`6f4ee77c`
- **提交信息**：`P608-P653 治理线存量收口：依赖分层+崩溃定位+XPU子进程隔离+训练推理循环接线+内容级数据门+多模态采样+缓冲单例统一+bridge激活+物理设备端到端+OCR/音频worker化`
- **变更统计**：98 files changed, 5923 insertions(+), 388 deletions(-)
- **pre-commit 钩子**：全部 Passed（Duplicate Class / Import / Config Linkage / Change Impact / Layer Taxonomy / TrainableComponent Contract / Config Sync）

---

## 二、纳入文件清单（98 个）

### src/configs/main.py/scripts 治理线 M 文件（40 个）
- configs/ 9 个：component_registry.yaml、train_infer_loop.yaml、reasoner.yaml、wiring_rules.yaml、server_ports.yaml、dynamic_activation.yaml、_index.yaml、102_hardware.yaml、import_health.json
- main.py
- scripts/ci_health_check.py
- src/common/ 28 个：working_memory_types.py、laptop.py、trunk_utils.py、service_locator.py、capabilities.py、ollama_reasoner.py、unified_audio_engine.py、e2e_language_bridge.py、e2e_perception_mixin.py、perception_hud.py、sensory_motor_processor.py、streaming_voice_loop_vocal_mixin.py、pool.py、xpu_worker_client.py（新文件）、tier.py、language_bridge.py、component_registry.py、auto_trainable_adapter.py、train_inference_loop_engine.py、whole_brain_data_buffer.py、whole_brain_standard_lang_mixin.py、camera_eye.py、ensure_systems_mixin.py、post_init_mixin.py、whole_brain_status_mixin.py、dashboard.py、mobile_ws.py、system_orchestrator_phases.py
- src/whole_brain/assembler/dynamic.py

### docs/validation 文档（51 个）
P565、P593、P594、P598、P601、P603、P605、P606、P608-P651（含 P609-P651 全部验证文档）

### tests 治理线测试（7 个）
- tests/common/L3_0_base/hardware/test_probe_unified.py
- tests/common/L4_0_engines/infra/refine/test_remote_ingest.py
- tests/common/L4_0_engines/system/test_preload_verify_only.py
- tests/common/L4_0_engines/training/loop/test_continuous_batch_scheduler.py
- tests/common/L4_0_engines/training/test_auto_trainable_no_bulk.py
- tests/common/L5_2_services/orchestrators/test_assembly_liveness.py
- tests/test_p616_content_data_gate.py

---

## 三、排除文件清单（未纳入提交）

| 类别 | 路径示例 | 排除原因 |
|------|---------|---------|
| Flutter Android 构建产物 | client/mobile/third_party/flutter_whisper/android/.cxx/* | 编译缓存，非治理线产物 |
| 历史归档数据 | data/archive/logs_20260821/* | 运行时归档，非治理线产物 |
| 运行时审计数据 | data/audit/region_activity_shard_C.csv | 运行时数据，非治理线产物 |
| 运行时语音身份 | data/self/voice_identity.json | 运行时数据，非治理线产物 |
| 设计文档（不确定归属） | docs/设计补丁清单.md、文档总清单.md | 不确定是否治理线产物，保守排除 |

---

## 四、提交后工作树状态

- **剩余未提交文件**：1290 个（均为上述排除类别：Flutter 构建产物 + 历史归档数据 + 运行时数据）
- **治理线文件**：已全部提交，工作树治理线部分干净

---

## 五、红线遵守

- ✅ 不物理删除/还原任何文件（只 stage+commit）
- ✅ 不做 reset --hard
- ✅ 不改文件内容（只 stage+commit）
- ✅ pre-commit 钩子通过
- ✅ 不 push（本地提交）

---

## 六、诚实边界

1. **纳入判定依据**：基于 P608-P657 各专项文档声明的改动文件清单 + 历轮验证记忆 + git log 历史。不确定归属的 docs/design 文档保守排除。
2. **排除类别**：Flutter 构建产物（.cxx）、历史归档数据（data/archive）、运行时数据（data/audit、data/self）均非治理线产物。
3. **并发线 P659**：收口提交在对方改动落地前完成，未捕获对方在途改动。
4. **本次仅做这一次存量收口提交**，未额外提交其他文件。
