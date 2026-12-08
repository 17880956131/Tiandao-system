# P2：源码 TODO 清理专项方案

> **文档版本**：v1.0
> **创建日期**：2026-07-16
> **优先级**：P2（代码质量提升，非阻塞功能）
> **来源**：项目全局扫描报告

---

## 一、问题清单

| # | 位置 | 内容 | 严重性 |
|:--:|------|------|:------:|
| T1 | `vision/visual/virtual_screen/interface.py:L154` | 虚拟屏幕元素识别返回 `type: 'unknown'` | 中 |
| T2 | `cognitive/resources.py:L437` | 本地 LLM 客户端降级为 `RuleBasedClient` | 低 |
| T3 | `communication/networking/oss_connector.py:L9` | OSS 连接器手工实现标记 | 低 |
| T4 | `scripts/test_ponytail_integration.py:L33` | Ponytail 集成缓存未实现 | 低 |

## 二、各任务详情

### 2.1 `T1`：虚拟屏幕元素识别 — 难度: 中，工作量: 1d

**位置**：[interface.py:L154](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/vision/visual/virtual_screen/interface.py#L154)

**方案**：使用 OpenCV 模板匹配 + 基础 UI 组件库识别
```python
# 识别 5 类基础 UI 元素：
# - button (圆角矩形 + 文字)
# - text_field (矩形 + 光标)
# - image (颜色直方图聚类)
# - window_title (顶部文字 + 关闭按钮)
# - scrollbar (窄条 + 箭头)
```

**验收**：识别 5 类 UI 元素，准确率 ≥ 70%（人工抽查 20 张截图）

### 2.2 `T2`：本地 LLM 客户端端口 — 难度: 中，工作量: 1d

**位置**：[resources.py:L437](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_0_core/cognitive/resources.py#L437)

**方案**：
- 检测本地是否部署了 Ollama / Llama.cpp / vLLM
- 如果可用，通过 HTTP API 调用本地 LLM
- 如果不可用，保持 `RuleBasedClient` 降级

```python
def _create_local_client(config):
    for candidate in [OllamaClient, LlamaCppClient]:
        if candidate.is_available():
            return candidate(config)
    return RuleBasedClient(config)
```

**验收**：如有本地 Ollama 实例，自动使用；否则保持 RuleBased 降级

### 2.3 `T3`：OSS Connector 模块清理 — 难度: 低，工作量: 2h

**位置**：[oss_connector.py:L9](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/communication/networking/oss_connector.py#L9)

**方案**：
- 检查标记为"必须手写"的 6 个管道模块是否已实现
- 如已实现，移除 TODO 标记
- 如未实现，添加具体实现计划注释（而非笼统 TODO）

**验收**：文件中无 `TODO` 标记，所有未实现功能有具体说明

### 2.4 `T4`：Ponytail 缓存 — 难度: 低，工作量: 1h

**位置**：[test_ponytail_integration.py:L33](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/test_ponytail_integration.py#L33)

**方案**：添加简单的 `lru_cache` 到 ponytail 推理调用

**验收**：重复查询相同 prompt 时缓存命中，延迟 ≤ 第一次的 10%

---

## 三、执行顺序

```
T4（缓存，最简单）→ T3（OSS清理）→ T1（虚拟屏幕）→ T2（本地LLM）
```

**T4 和 T3 可并行**，T1/T2 各自独立。

## 四、注意事项

- T1 涉及 OpenCV 图像处理，需确认 OpenCV 已安装
- T2 涉及本地 LLM 部署检测，测试环境可能没有——这种情况下维持现有降级行为即可
- T1-T4 都是**独立改进**，不相互依赖，也不依赖其他 P0/P1 任务

## 五、交付物

| 文件 | 类型 |
|------|:----:|
| 修改 `virtual_screen/interface.py` | 功能实现 |
| 修改 `cognitive/resources.py` | 功能实现 |
| 修改 `oss_connector.py` | 清理 |
| 修改 `test_ponytail_integration.py` | 功能实现 |

---

*创建时间: 2026-07-16 | 状态: 已完成（2026-07-17）*
*src/下零TODO残留, Ponytail FIFO缓存已实现, OSS Connector/VirtualScreen/LocalLLM均已清理*
