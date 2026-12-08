# 天洁数据清洁模块 (TianJie) 设计文档

> **版本**: 1.1.0
> **日期**: 2026-06-26
> **状态**: 已确认
>
> **⚠️ 概念澄清（v1.1）**：原"天洁子系统"实为天道系统**内部的数据清洁模块**（C3 级别），
> 不是独立系统（C4 级别）。真正的同级独立系统只有 3 个：天道、天网、天书。

---

## 一、定位与目标

天洁是天道系统的**数据清洁模块**，负责外部数据（数据集/权重）的标准化预处理，使其符合主模型动态加载的要求。三模块各司其职，共享启动流程和数据目录结构。

---

## 二、三模块分工

| 模块 | 原名 | 处理对象 | 输入目录 | 输出目录 | 状态 |
|------|------|---------|---------|---------|------|
| **天灾** | 拆分程序 | 数据集文件（>500MB） | 根目录外部大文件 | `data/datasets/` | 已有 |
| **天洗** | 清洗程序 | 权重文件（去架构纯权重） | `data/external_weights/raw/` | `data/weights/refined/` | **新建** |
| **天净** | 蒸馏程序 | 运行时记忆数据 | 内部记忆流 | `data/frequency_memories/` | 已有 |

---

## 三、数据目录结构

```
data/
├── external_weights/
│   ├── raw/                    # 天洗输入：原始权重（待清洗）
│   │   └── library/
│   │       └── yolo10n_layer0/
│   │           └── model_*_conv_weight.npy
│   └── processed/              # 天洗中间处理（可忽略）
│
├── weights/
│   ├── refined/                # 天洗输出：清洗后权重 ✅
│   │   └── {category}/         # 分类，如 core/model/library
│   │       └── {version}/      # 版本，如 2.1.0
│   │           ├── {name}_{version}_{timestamp}.wnpz  # 清洗后权重
│   │           └── manifest.json                        # 元数据清单
│   ├── current/                # 当前活动权重（运行时加载）
│   ├── deep/                   # 深度权重
│   └── versions/               # 历史版本快照
│
├── datasets/                   # 天灾输出：拆分后数据集 ✅
│   └── {name}.part001, ...     # 分片文件
│
└── frequency_memories/         # 天净输出：蒸馏记忆 ✅
```

---

## 四、天洗模块（WeightCleaner）— 核心新建模块

### 4.1 功能描述

将异构外部权重文件（PyTorch/HuggingFace/ONNX/NumPy）清洗为统一的、与源代码架构分离的纯权重数据集，供主模型学习使用。

### 4.2 处理流程

```
1. 扫描 data/external_weights/raw/ 下所有权重文件
2. 识别格式: .npy / .pt / .pth / .safetensors / .onnx / .bin
3. 提取纯 tensors（去除架构、配置、元数据、训练状态）
4. 统一转换为 .wnpz 格式（NumPy 压缩包，单文件单数组）
5. 按 name_version_timestamp 命名
6. 自动分片：单个文件 > 500MB 时拆分为 shard_XXX
7. 生成 manifest.json，记录每个权重的 shape/dtype/hash/compressed_ratio
8. 产出报告到 logs/output/cleansing_report.json
```

### 4.3 输出文件命名

```
{原文件名}_{版本}_{YYYYMMDD_HHmmss}.wnpz

示例:
model_8_m_0_cv2_conv_weight_2.1.0_20260610_143022.wnpz
```

### 4.4 目录版本自动推断

- `{version}` 从原始文件路径或配置中获取
- 若无法推断，使用 `unknown` 占位
- 支持多级分类：`weights/refined/{category}/{version}/`

---

## 五、启动流程集成

### 5.1 system_mount 第21阶段

天洗接入 `system_mount` 的**模块扫描阶段**（第21阶段），与现有天灾、天净联动：

```yaml
- name: "模块扫描"
  steps:
    - method: "init_module_scanner"
      attr: "module_scanner"
    - method: "init_tian_jie"      # 新增天洁联动
      attr: "tian_jie"
```

### 5.2 启动顺序

```
TiandaoSystem._initialize_system()
  └── 阶段21: 模块扫描
        ├── init_module_scanner()    # 已有
        └── init_tian_jie()         # 新增
              ├── 天灾扫描 → 拆分大文件 → data/datasets/
              └── 天洗扫描 → 清洗权重 → data/weights/refined/
```

---

## 六、配置文件

### 6.1 configs/cleansing.yaml

```yaml
tian_jie:
  enabled: true
  scan_on_startup: true

  scan_dirs:
    external_datasets: "data/external/"               # 天灾输入
    external_weights: "data/external_weights/raw/"   # 天洗输入

  output_dirs:
    datasets: "data/datasets/"                        # 天灾输出
    weights: "data/weights/refined/"                  # 天洗输出

  thresholds:
    split_threshold_mb: 500   # 天灾: >500MB 拆分
    weight_max_mb: 500        # 天洗: 单文件上限

  weight_format:
    output_extension: ".wnpz"  # 统一输出格式
    compress: true              # NumPy 压缩

  cleanup:
    delete_source_after_split: true   # 天灾: 删除原文件
    delete_source_after_clean: false  # 天洗: 保留原档

  manifest:
    generate: true
    path: "{output_dir}/manifest.json"
```

### 6.2 configs/auto_scan_config.yaml 已有字段（无需修改）

```yaml
auto_scanner:
  write_on_startup: false   # 天灾保护：只报告不写YAML
  report_path: "logs/output/module_report.json"
  main_model_include: []
```

---

## 七、报告输出

每次天洗运行后生成 JSON 报告 `logs/output/cleansing_report.json`：

```json
{
  "timestamp": "2026-06-10T14:30:22",
  "scanned_files": 156,
  "cleaned_weights": 142,
  "total_input_mb": 2048.5,
  "total_output_mb": 1847.3,
  "compression_ratio": 0.902,
  "errors": [],
  "details": [
    {
      "original_file": "model_8_m_0_cv2_conv_weight.npy",
      "output_file": "model_8_m_0_cv2_conv_weight_2.1.0_20260610_143022.wnpz",
      "shape": [64, 3, 3, 3],
      "dtype": "float32",
      "original_mb": 0.23,
      "output_mb": 0.18
    }
  ]
}
```

---

## 八、触发方式

| 方式 | 天灾 | 天洗 | 天净 |
|------|------|------|------|
| 启动时自动 | ✅ | ✅ | ✅ |
| 手动触发 | ✅ `python scripts/split_large_file.py --scan . --delete` | ✅ `TianJieScanner.scan_and_clean()` | ✅ |
| 定时触发 | - | - | ✅ 已有 |

---

## 九、实现清单

- [ ] 新建 `src/common/L5_0_core/tian_jie_scanner.py`（天洗核心模块）
- [ ] 新建 `configs/cleansing.yaml`（天洁配置）
- [ ] 在 `configs/module_integration.yaml` 注册 `tian_jie` 模块
- [ ] 在 `initializers.py` 添加 `init_tian_jie()`
- [ ] 在 `system_mount` 第21阶段添加 `init_tian_jie` 调用
- [ ] 在 `module_id.py` 的 `FUNCTION_ALIASES` 注册天洗功能别名
- [ ] 优化 `scripts/split_large_file.py`（天灾已有）
- [ ] 验证单元测试通过
- [ ] 验证集成配置完整

---

## 十、约束与限制

1. 单个输出权重文件 ≤ 500MB（超限自动分片为 shard_XXX）
2. 天洗不清洗原始权重文件，原始文件保留在 `data/external_weights/raw/`
3. 天灾扫描根目录外部文件，`data/external/` 下文件由天洗处理
4. 所有路径通过 `configs/path_registry.yaml` 统一管理，禁止硬编码
5. 天洁子系统符合项目强制规则：单个模块 ≤ 500 行，模块间无循环依赖
