# P1037 模型权属治理：裸 GGUF 许可证缺失与来源追溯专项

> **溯源署名（规则U）**：作者=DeepSeek Harness AI 代理；生成模型=deepseek-flash（版本不可见——按诚实约束标注，不编造）；工具来源=DeepSeek Harness（DSH）；生成日期=2026-11-17；验证=SHA256 实测 + 上游许可证核实；复核状态=治理已完成，权利缺口已诚实标注。
> **编号核验（规则M）**：`allocate_p_number.py --next` = 1037，未占用。
> **触发**：用户实测发现 `data/models/llm/qwen_gguf/` 下三个裸 GGUF **没有任何许可证文件**，指出这是"主权丧失"层面的问题。

---

## 一、问题定性：不是技术权限，是权利归属断链

| 层面 | 状态 | 判定 |
|---|---|---|
| **技术权限** | 文件 `-rwxrwxrwx`，可读写可执行 | ✅ 无障碍 |
| **权利归属** | **无 LICENSE / 无模型卡 / 无来源 URL** | ❌ **断链** |
| **可追溯性** | 不知道协议、不知道能否商用、不知道谁放的 | ❌ **不可追溯** |

**"主权丧失"的实质** = 文件虽然在本机，但**携带的权利信息被剥离**，无法自证来源与授权范围。

### 根因：LM Playground（LM Studio 类工具）的下载行为

| 上游（HuggingFace/ModelScope） | LM Playground 下载后 |
|---|---|
| `model.safetensors` + `config.json` + `LICENSE` + `README.md`（模型卡） | 只剩转换后的 **`.gguf`** |
| 保留完整权属信息 | **许可证/模型卡/来源 URL/作者全部丢失** |

**这是该类工具的通用行为，不是用户操作不当。** 但后果必须由使用者自行补救。

---

## 二、实测结果（2026-11-17）

```
data/models/llm/qwen_gguf/
  Qwen2.5-0.5B-Instruct-Q4_K_M.gguf   397,807,936 B
  Qwen3-0.6B-Q4_K_M.gguf              484,219,808 B
  Qwen_Qwen3.5-0.8B-Q3_K_M.gguf       518,012,000 B
  LICENSE / README / 说明文件：全无（find 结果为空）
```

### 上游许可证核实（全部为 Apache 2.0）

| 模型 | 上游仓库 | 许可证 | 依据 |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | **Apache 2.0** | 上游 LICENSE + Ollama 库载明"除 3B/72B 外均 Apache 2.0" |
| Qwen3-0.6B | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | **Apache 2.0** | 上游 LICENSE + 多第三方库标注 `license: Apache-2.0` |
| Qwen3.5-0.8B | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | **Apache 2.0** | [上游 LICENSE](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/LICENSE) 正文 + [Ollama registry](https://registry.ollama.com/library/qwen3.5:0.8b) |

**结论：三个模型全部 Apache 2.0 —— 允许商用、修改、再分发，仅需保留版权与许可声明。**

---

## 三、已完成治理

### 3.1 补齐许可证文件
```
data/models/llm/qwen_gguf/
  ├── SOURCES.md                  3,148 B  来源清单（权属+哈希+缺口）
  └── LICENSES/
      └── Apache-2.0.txt         11,355 B  Apache 2.0 全文（含 Alibaba Cloud/Qwen Team 版权行）
```

### 3.2 SHA256 实测并登记（防篡改/防替换）

| 文件 | 大小(B) | SHA256 |
|---|---|---|
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | 397,807,936 | `fa4d41b65761ed565cac6b5f62e35135d050408b033114a128ab308c02b2e83a` |
| Qwen3-0.6B-Q4_K_M.gguf | 484,219,808 | `cd47557a67d7e8f2891d98b5e1dbf2988544569fdf4f1bdb30e92b71aa61b548` |
| Qwen_Qwen3.5-0.8B-Q3_K_M.gguf | 518,012,000 | `b481a9cf9c3c3e5094b2b939c0d934d1bb6791cdaa29d5bfccc344842c53ec67` |

校验：三个哈希均已登记进 `SOURCES.md`，grep 一致性验证通过。

### 3.3 合规义务固化（写入 SOURCES.md）
1. 保留许可证副本（`LICENSES/Apache-2.0.txt`）；
2. 保留版权声明（Qwen Team / Alibaba Cloud）；
3. 标注修改内容（量化/微调须说明）；
4. 不得暗示官方背书（Apache 2.0 不授予商标权）。

---

## 四、诚实边界：三个仍未闭合的权利缺口

| 缺口 | 说明 | 影响 |
|---|---|---|
| **下载渠道不可考** | 只知道"LM Playground"，**无下载日期、无版本号、无原始 URL** | 无法证明下载时点与来源快照 |
| **量化质量不可考** | Q4_K_M/Q3_K_M 是**第三方转换**，非 Qwen 官方产物 | 量化精度与行为差异无官方背书 |
| **SHA256 无官方对照** | 上游只提供 safetensors 哈希，**GGUF 转换后无法比对** | 本机哈希只能防篡改，**不能证明与上游一致** |

**因此治理后的状态是"基本可追溯"，不是"完全可追溯"。** 不夸大。

---

## 五、可复用经验（防重犯）

1. **任何 LM Studio 类工具下载的 GGUF，默认丢许可证**——入库前必须补 `LICENSES/` + `SOURCES.md`；
2. **下载时立刻记录**：工具名、日期、原始仓库 URL、量化版本——否则事后不可考；
3. **GGUF 哈希无法与上游比对**，所以"防篡改"与"证明一致"是两件事，不可混淆；
4. **补齐 LICENSE 不创造权利**，只是如实记录已有权利状态。

---

## 六、规则核对

- **规则M**：`allocate_p_number.py --next` = 1037；索引已登记。
- **规则U**：本文件头部已署名（作者/生成模型/工具来源/日期/验证/复核状态）。
- **规则Q（诚实）**：三个权利缺口全部如实标注，未宣称"完全可追溯"；生成模型版本不可见，未编造。
- **规则G**：本文件 < 500 行。
- **规则W**：未涉及内存操作。

## 附：复现校验

```bash
cd data/models/llm/qwen_gguf
sha256sum *.gguf          # 应与本文 §3.2 表格完全一致
ls LICENSES/ SOURCES.md   # 两个权属文件应存在
```
