# 根目录与工具链优化专项记录

> **生效日期**：2026-08-27
> **状态**：✅ 已完成
> **关联规范**：[DIRECTORY_DESIGN.md](../../docs/design/DIRECTORY_DESIGN.md)、`.trae/rules/directory-naming.md`、[path_registry.yaml](../../configs/path_registry.yaml)

---

## 一、背景与目标

随着项目长期多会话演进，项目根目录、散落文件与构建配置出现若干不符合路径强规范的问题：

1. 根目录存在非白名单临时目录（`models_from_phone`、`tmp_20260821`）。
2. 若干诊断脚本散落在根目录，未归入 `scripts/`。
3. 大批诊断日志文件散落在根目录（`*.log`），虽已被 `.gitignore` 忽略，但仍污染根目录。
4. 存在 0 字节空文件。
5. `tox.ini` 的 lint 路径指向无 Python 代码的 `src/tiandao/`，导致 lint 目标失效。
6. 工具链行宽配置不统一，flake8 缺少显式配置。

**优化目标**：依据 `.trae/rules/directory-naming.md` 的根目录唯一命名白名单与"路径就是身份"原则，对根目录、散落文件与工具链配置做一次系统性收敛，使项目根目录干净、规范，且各工具配置口径一致。

---

## 二、治理依据

项目根目录仅允许 `configs/`、`data/`、`docs/`、`scripts/`、`tests/`、`src/`、`logs/`、`examples/`、`deployments/`、`launcher/`、`tmp/`、`bin/`、`backups/`、`services/`、`requirements/`、`client/`、`skills/`、`stc/` 等白名单名称。

关键约束：

- `scripts/` 为工具脚本的唯一归属（含原 `tools/`）。
- `logs/` 为运行日志与生成物的唯一归属（含 `logs/output/`），诊断日志应进入 `logs/diagnostics/`。
- `src/` 为源代码，`src/common/` 为 Tiandao 真实源码根（4413 个 `.py` 文件）；`src/tiandao/` 仅含 `_stubs/` 与 `plugins/`，**无任何 `.py` 文件**。
- `.gitignore` 已含 `*.log`、`data/logs/`、`logs/` 规则，日志不纳入版本管理。

---

## 三、优化阶段总览

| 阶段 | 内容 | 类型 | 状态 |
|------|------|------|------|
| 一 | `models_from_phone`、`tmp_20260821` 临时目录治理 | 目录 | ✅ 完成 |
| 二 | 根目录散落 Python 脚本归档到 `scripts/` | 文件 | ✅ 完成 |
| 三 | 根目录诊断日志归档到 `logs/diagnostics/`，删除空文件 | 文件 | ✅ 完成 |
| 四 | `tox.ini` lint 路径修正（`src/tiandao/` → `src/common/`） | 配置 | ✅ 完成 |
| 五 | flake8 配置统一（新增 `[flake8]`，行宽归一到 120） | 配置 | ✅ 完成 |

---

## 四、阶段一：临时目录治理

**问题**：根目录存在 `models_from_phone` 与 `tmp_20260821` 两个目录，不在根目录白名单内，也不在 `configs/path_registry.yaml` 登记。

**处理**：依据"临时目录只允许 `tmp/`"的规范，将此类会话产生的临时产物清理或归位，消除根目录非白名单目录。

**结果**：根目录临时目录清空，未再出现白名单外目录。

---

## 五、阶段二：根目录散落脚本归档

**问题**：根目录散落若干具诊断性质的 Python 脚本，违反"工具脚本唯一归属 `scripts/`"规范。

**处理**：按脚本性质归位到对应目录：

| 原始路径 | 归档后路径 | 说明 |
|----------|-----------|------|
| `diag_optimizer.py` | `scripts/diag_optimizer.py` | 优化器诊断脚本，归入脚本主目录 |
| `_diag_internal_model.py` | `scripts/verified/_diag_internal_model.py` | 已验证脚本，归入 `scripts/verified/` |
| `_smoke_tmp.py` | `scripts/verified/_smoke_tmp.py` | 冒烟临时脚本，归入 `scripts/verified/` |

**结果**：根目录散落脚本清理完毕，所有脚本均落入 `scripts/` 体系。

---

## 六、阶段三：日志归档与空文件清理

**问题**：根目录散落多个诊断日志（`*.log`），且存在 0 字节空文件 `pet_server_out.log`，污染根目录。

**处理**：

1. 将根目录散落的 10 个诊断日志统一移入 `logs/diagnostics/`：

   `diag_optimizer.log`、`e2e_run.log`、`additional_train_infer_run.log`、`diag_out.log`、`diag_out2.log`、`diag_out3.log`、`e2e_training_run.log`、`e2e_val_run.log`、`pet_server_err.log`、`test_e2e_run.log`

2. 删除 0 字节空文件 `pet_server_out.log`（无内容，无保留价值）。

**结果**：根目录下已无任何散落的 `.log` 文件（经 `*.log` 遍历验证），诊断日志全部收纳至 `logs/diagnostics/`；空文件移除。

---

## 七、阶段四：tox.ini lint 路径修正

**问题**：`tox.ini` 的 `[testenv:lint]` 中，flake8 与 pylint 检查路径指向 `src/tiandao/`。

**分析**：`src/tiandao/` 虽真实存在，但仅包含 `_stubs/` 与 `plugins/`，**不含任何 `.py` 文件**，因此 lint 目标实际为空，形同失效；真正的 Tiandao 源码位于 `src/common/`（4413 个 `.py`）。

**处理**：将 lint 路径由 `src/tiandao/` 修正为 `src/common/`。

**结果**：`tox.ini` 的 lint 目标指向真实源码根 `src/common/`，lint 检查恢复有效。修正后 `[testenv:lint]` 内容：

```ini
[testenv:lint]
deps =
    flake8
    pylint
    mypy
commands =
    python -m flake8 src/common/ || true
    python -m pylint src/common/ --rcfile=pyproject.toml || true
```

---

## 八、阶段五：flake8 配置统一

**问题**：其余工具链（black、isort、pylint、ruff）行宽均已统一为 `120`，但 flake8 缺少显式配置，行为不一致。

**过程与关键发现**：

1. **尝试在 `pyproject.toml` 中新增 `[tool.flake8]` 并让 tox 用 `--config=pyproject.toml`** —— 实测失败。
   - flake8 7.3.0 的 `--config` 读取文件时使用 INI 解析器（`configparser`），并不解析 TOML。
   - 直接运行 `python -m flake8 src/common/ --config=pyproject.toml` 触发 `configparser.ParsingError`。
   - 读取 flake8 源码确认：`_find_config_file` 仅探测 `setup.cfg`、`tox.ini`、`.flake8` 三个 INI 位置，不具备 TOML 支持。

2. **方案修正**：将 flake8 配置以原生 INI `[flake8]` 段写入 `tox.ini`，利用 flake8 对 `tox.ini` 的自动发现机制，并移除无效的 `--config=pyproject.toml` 参数；同时回退 `pyproject.toml` 中临时加入的 `[tool.flake8]`。

**结果**：`tox.ini` 新增 `[flake8]` 段，与 black/isort/pylint/ruff 行宽口径一致。最终配置：

```ini
[flake8]
max-line-length = 120
extend-ignore = E203, W503
exclude = .git,.mypy_cache,.tox,.venv,build,dist,node_modules,__pycache__,logs,data,cache,backups,archive,_legacy
```

---

## 九、验证结果

| 检查项 | 结果 |
|--------|------|
| 根目录散落 `.log` | 无（遍历确认） |
| 诊断日志收纳至 `logs/diagnostics/` | ✅ 10 个 |
| 根目录散落 Python 脚本 | 无，均已归位 `scripts/` |
| 空文件 `pet_server_out.log` | 已删除 |
| `tox.ini` lint 指向 `src/tiandao/` | 已修正为 `src/common/` |
| flake8 配置生效 | ✅ 行宽 120 已生效，`--max-line-length=79` 会触发 E501（4 处），证明配置可正确被发现 |
| `pyproject.toml` | ⚠️ 不含 `[tool.flake8]`（保持干净，未做无效改动） |

---

## 十、最终状态

1. **根目录**：干净、符合白名单规范，无散落脚本、日志与空文件。
2. **工具链配置**：black / flake8 / isort / pylint / ruff 统一采用 `line-length = 120`。
3. **flake8 配置位置**：位于 `tox.ini` 的 `[flake8]` 段（INI，兼容 flake8 7.3.0 自动发现），而非 `pyproject.toml`。
4. **tox.ini lint 目标**：指向真实源码根 `src/common/`，检查有效。

---

## 十一、经验与后续建议

- **flake8 不支持 `[tool.flake8]`/TOML**：在当前版本（7.3.0）下，flake8 仅支持 INI 配置（`setup.cfg` / `tox.ini` / `.flake8`），不要尝试用 `--config=pyproject.toml`，否则会因 INI 解析错误崩溃。
- **lint 目标需指向真实源码根**：`src/tiandao/` 无 `.py` 文件，导致 lint 空转；后续新增源码目录时应同步更新 `tox.ini` 的 lint 路径。
- **日志统一收纳**：后续诊断日志统一写入 `logs/diagnostics/`，避免重新在根目录累积。
- **建议补充**：可将本规范与"路径即身份"原则的变更写入 `CHANGELOG.md`，并在 `.trae/rules/directory-naming.md` 中标注 flake8 配置位置，防止后续会话重复踩坑。
