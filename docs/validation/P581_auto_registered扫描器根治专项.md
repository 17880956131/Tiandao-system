# P581 auto_registered 扫描器根治专项（项③）

> 真源：根目录 PROJECT_RULES.md（v3.2 活性链重构）。本专项治理扫描器"根"而非分片"果"。
> 日期：2026-10-09｜范围：仅扫描器源码，不集成第三方，不碰流式视觉架构并行任务文件。

## 一、问题定位（根因）

L4 层约 75%（1721 条 auto_registered）注册由运行时扫描器"每文件每类自动登记"产生。
历史分片是"重复类 121 组 / 死路径"的温床，且**手工改生成分片会被重扫回填整体覆盖**。

扫描器源码（绝对路径）：

| 文件 | 职责 |
|------|------|
| `C:\Users\17880\Desktop\Tiandao-system\src\common\L1_0_definitions\config\integrator_scan.py` | `_auto_scan_base_modules`（AST 扫描）、`auto_sync_registry`（增量登记） |
| `C:\Users\17880\Desktop\Tiandao-system\src\common\L1_0_definitions\config\integrator.py` | `backfill_registry_fields` / `_backfill_module_fields`（回填写回） |
| `C:\Users\17880\Desktop\Tiandao-system\src\common\L1_0_definitions\config\module_registry\sharding.py` | 切片追加/写回（`append_modules` / `write_shard`） |

## 二、改动清单（3 个文件，净增行，无删除）

1. **integrator_scan.py**
   - ② `__init__.py` 路径归一化：`module_path` 以 `.__init__` 结尾时去掉尾段，
     使包内定义的 BaseModule 子类登记到**可导入的包路径**（`common.xxx.pkg`），
     而非幽灵模块（`common.xxx.pkg.__init__`）。真组件不丢。
   - ① 防御：`auto_sync_registry` 跳过 `_UNAVAILABLE_*` 占位类，永不登记为真实模块。
2. **integrator.py**
   - ① `_backfill_module_fields`：`python_path` 以 `_UNAVAILABLE_` 开头的哨兵直接 return，
     禁止回填 brain_region/class_name/layer（根治"手写占位被自动值覆盖"）。
   - ③ `backfill_registry_fields`（切片分支 + 归档单文件分支）：写盘前用
     `sharding.protect_if_hand_edited(...)` 真源校验，手工改过的分片跳过整体写回并告警。
   - 文件行数压回 1000 行整（守规则 G 文件行数硬约束）。
3. **sharding.py**
   - 新增水印机制：`_modules_hash` / `stamp_auto_watermark` / `is_shard_hand_edited` /
     `protect_if_hand_edited`。自动追加路径（`_append_to_key` 新建/续页）写盘前打
     `_meta.auto_gen_watermark`（modules 内容哈希）；无水印或哈希漂移即判为人工真源。

## 三、复现步骤（tmp/ 临时脚本，验证后可清理）

```powershell
.\.venv\Scripts\python.exe tmp\baseline_registry_stats.py    # 基线统计
.\.venv\Scripts\python.exe tmp\reproduce_scan_dryrun.py    # dry-run 复现
.\.venv\Scripts\python.exe tmp\verify_backfill_guard.py      # 回填守卫验证
.\.venv\Scripts\python.exe tmp\test_watermark.py             # 水印检测单测
.\.venv\Scripts\python.exe scripts\architecture_audit.py     # 架构审查
```

## 四、diff 证据（前后对照）

| 指标 | 改前 | 改后 | 结论 |
|------|------|------|------|
| 扫描到的类数 `_scanned_classes` | 1424 | 1424 | 无增删 |
| 扫描结果中 `.__init__` 路径类 | 8 | 0 | 已归一化为包路径 |
| `would_register`（dry-run） | 0 | 0 | 不新增误登记 |
| 注册表总条数 | 2261 | 2261 | 变化 0 |
| `_UNAVAILABLE_` 哨兵数 | 18 | 18 | 不被回填污染 |
| backfill `updated_total` | （历史会覆写哨兵/手工分片） | 0（全保护） | 无分片被写回 |
| architecture_audit WARNING | 1（integrator.py 1014 行） | 0 | 无新增 WARNING |

水印单测 5 条断言全部 PASS：无水印→受保护；水印一致→可回填；modules 改动→检出手工；重打水印→恢复自动维护。

## 五、边界声明

- 只改扫描器源码 3 文件；**不删任何文件**，历史分片与 18 条哨兵原样保留（治理根，不治果）。
- 不集成第三方源码（P211）；不碰前端壳 / XPU 驱动。
- 不触碰并行任务（流式视觉架构）文件：trainers.py、vision/*、dashboard/*、data/audit 等均未改。
- 历史 250 个分片无自动水印 → 默认视为人工真源，backfill 一律跳过并告警（保守保护）；
  今后由扫描器新建/续页的分片会自动打水印，可被安全回填。
- 验证脚本均在 `tmp/`（P145 合规，可清理）；基线备份在 `backups/module_registry_baseline_20261009_230936/`。
