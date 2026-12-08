# 后端能力 ↔ 前端交互断裂分析与接入方案

> 状态: 执行中
> 优先级: P0（最高 — 直接影响系统是否有用）
> 创建: 2026-07-27

## 一、问题诊断

### 1.1 核心症状

用户通过聊天界面对话时，**所有"认知状态报告"都是硬编码假数据**，后端能力完全没有接入。

### 1.2 断裂链路图

```
用户输入文字
    │
    ▼
chat.html send()
    │
    ├─ 在线模式: _sendOnline() → fetch('/api/stream/chat')
    │                                    │
    │                                    ▼
    │                          ❌ 后端无此路由 → 404
    │                                    │
    │                                    ▼
    │                          catch(e) → _sendOffline()
    │
    └─ 离线模式: _sendOffline() → _routeNL(text)
                                     │
                                     ▼
                           📝 硬编码假数据返回
                           "能量: 72%" "注意力: 68%"
                           (全是写死的字符串，不是真实数据)
```

### 1.3 断裂点清单

| # | 断裂点 | 位置 | 影响 |
|---|--------|------|------|
| D1 | `/api/stream/chat` 路由不存在 | 后端主服务(7860) | 在线聊天完全不可用 |
| D2 | `/api/system/ping` 路由不存在 | 后端主服务(7860) | 前端永远判定为"离线" |
| D3 | `_routeNL` 返回硬编码假数据 | chat.html L578-585 | 用户看到的认知状态全是假的 |
| D4 | 元认知边界检测未接入 | route_nl() | 系统在不擅长领域胡说 |
| D5 | WebKG联网学习未接入 | route_nl() | 遇到未知概念无法学习 |
| D6 | 程序合成未接入 | route_nl() | 用户要求写代码走不通 |
| D7 | 认知状态不回传前端 | chat API 响应 | 用户看不到脑区活跃度 |
| D8 | C++加速层未编译 | native/ | 纯源码，无加速效果 |

### 1.4 后端能力存在性验证（已通过）

| 后端能力 | 模块加载 | 功能测试 | 用户可感知 |
|---------|---------|---------|-----------|
| 元认知自指优化 | ✅ | ✅ | ❌ D4 |
| WebKG联网学习 | ✅ | ✅ | ❌ D5 |
| 程序合成 | ✅ | ✅ | ❌ D6 |
| FP8量化 | ✅ | ✅ | ❌ 未使用 |
| GPU内存管理 | ✅ | ✅ | ❌ 未使用 |
| 全脑激活 | ✅ | ✅ | ❌ D7 |
| 系统模型分离 | ✅ | ✅(11/11) | ❌ 未展示 |
| 权重统一 | ✅ | ✅(10/10) | ❌ 未展示 |

**结论：8个后端能力全部通过测试，但0个被用户感知到。**

## 二、接入方案

### 2.1 修复路线图

```
Phase 1: 打通聊天链路（让用户能对话）
  ├─ P1.1 在主服务添加 /api/system/ping 路由
  ├─ P1.2 在主服务添加 /api/stream/chat 流式聊天路由
  └─ P1.3 前端 _routeNL 改为调用真实后端

Phase 2: 接入后端能力（让对话变智能）
  ├─ P2.1 元认知边界检测 → 用户提问时检测能力边界
  ├─ P2.2 WebKG联网学习 → 遇到未知概念自动学习
  ├─ P2.3 程序合成 → 用户要求写代码时触发
  └─ P2.4 认知状态回传 → 回复附带脑区活跃度

Phase 3: 前端体验优化（让用户感受到）
  ├─ P3.1 聊天回复展示认知状态面板
  ├─ P3.2 处理路径可视化（走了哪些脑区）
  └─ P3.3 学习反馈（"我刚学到了XX"）
```

### 2.2 Phase 1 详细设计

#### P1.1 /api/system/ping

```python
@app.route('/api/system/ping')
def system_ping():
    return jsonify({"ok": True, "time": time.time()})
```

#### P1.2 /api/stream/chat

流式 SSE 接口，接入真实推理链路：

```python
@app.route('/api/stream/chat', methods=['POST'])
def stream_chat():
    text = request.json.get("text", "")
    def generate():
        # 1. 意图识别
        yield sse({"type": "status", "phase": "理解意图"})
        intent = _classify_intent(text)

        # 2. 元认知边界检测
        boundary = _check_boundary(text, intent)

        # 3. 路由到对应能力
        if intent == "code_request":
            yield from _handle_program_synthesis(text)
        elif boundary.get("needs_learning"):
            yield from _handle_webkg_learning(text)
        else:
            yield from _handle_general_chat(text)

        # 4. 回传认知状态
        yield sse({"type": "cognitive", "data": _get_cognitive_state()})
        yield sse({"type": "done"})
    return Response(generate(), mimetype='text/event-stream')
```

### 2.3 Phase 2 详细设计

#### P2.1 元认知边界检测接入

```python
def _check_boundary(text, intent):
    """检测系统能力边界"""
    from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
    cb = CompletenessBoundary()
    # 用当前状态检测
    result = cb.check({
        "query": text,
        "intent": intent,
        "fingerprint": _compute_current_fingerprint()
    })
    return result  # {"reachable": bool, "pattern": str, "needs_learning": bool}
```

#### P2.2 WebKG联网学习接入

```python
def _handle_webkg_learning(text):
    """遇到未知概念时联网学习"""
    from common.L4_0_engines.cognitive.curiosity.web_kg_integrator import WebKGLearningIntegrator
    integ = WebKGLearningIntegrator()

    # 生成第一人称提示
    hints = integ.generate_first_person_hints({"text": text})
    yield sse({"type": "status", "phase": "发现未知概念，正在学习..."})

    # 触发学习
    learned = integ.trigger_learning(text)
    yield sse({"type": "learning", "data": learned})

    # 生成回复
    answer = integ.generate_answer(text, learned)
    yield sse({"type": "text", "content": answer})
```

#### P2.3 程序合成接入

```python
def _handle_program_synthesis(text):
    """用户要求写代码时触发程序合成"""
    from common.L3_0_base.models_cognitive.thinking.dsl.primitives import (
        PrimitiveLibrary, ProgramSynthesizer
    )
    lib = PrimitiveLibrary()
    synth = ProgramSynthesizer(library=lib, max_depth=4, max_iterations=100)

    yield sse({"type": "status", "phase": "正在合成程序..."})

    # 执行MCTS搜索
    result = synth.search(target_description=text)
    if result.success:
        code = result.program.to_expression()
        yield sse({"type": "code", "content": code})
    else:
        yield sse({"type": "text", "content": "无法合成满足要求的程序"})
```

#### P2.4 认知状态回传

```python
def _get_cognitive_state():
    """获取当前认知状态（真实数据）"""
    assembler = _get_internal_assembler()
    if assembler is None:
        return {"available": False}

    # 从全脑模型获取真实状态
    regions = {}
    for name, region in assembler._regions.items():
        regions[name] = {
            "activation": float(region.activation_level) if hasattr(region, 'activation_level') else 0.5,
            "active": getattr(region, 'is_active', False),
        }

    return {
        "available": True,
        "energy": cognitive.get("energy", 0.5),
        "attention": cognitive.get("attention", 0.5),
        "entropy": cognitive.get("entropy", 0.5),
        "regions": regions,
        "intent": cognitive.get("intent", ""),
    }
```

### 2.4 Phase 3 前端设计

#### chat.html 修改

1. `_routeNL` 删除所有硬编码假数据
2. `_sendOffline` 改为提示"正在连接后端..."
3. 在线模式收到 `cognitive` 类型事件时，渲染认知状态面板
4. 在线模式收到 `learning` 类型事件时，显示"正在学习..."动画
5. 在线模式收到 `code` 类型事件时，用代码块展示

## 三、验收标准

| # | 验收项 | 方法 |
|---|--------|------|
| V1 | `/api/system/ping` 返回 200 | curl 测试 |
| V2 | `/api/stream/chat` 返回 SSE 流 | curl 测试 |
| V3 | 用户说"你好"收到真实回复 | 前端测试 |
| V4 | 用户说"帮我写个排序"触发程序合成 | 前端测试 |
| V5 | 回复附带真实认知状态（非硬编码） | 检查数据来源 |
| V6 | 前端不再回退到离线假数据 | 检查网络请求 |
