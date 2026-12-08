# P439 · Rime（小狼毫）系统级输入法接入方案

> 专项：P439 音意双通输入法
> 日期：2026-10-01
> 状态：方案 + 可交付接入包（本地验证待装小狼毫）

## 一、目标与架构定位

**目标**：让 P439 音意双通引擎成为**系统级输入法**，替代讯飞/搜狗在 Windows 全部应用中的输入接管。

**架构**（业界唯一开源可行路径）：

```
Windows TSF（系统文本框架）
        ↑ 注册为文本服务
小狼毫 Weasel（Rime 开源 IME 前端，C++ TSF 外壳）
        ↑ librime 引擎加载
P439 后端：p439.schema.yaml + p439.dict.yaml（本包）
        ↓ 后续里程碑（librime 插件）
        ├── 场景动态消歧（chat/office/study 实时切换）
        ├── 声调标注上屏（带调拼音）
        ├── Transformer AI 联想（Ollama GPU，qwen2.5:1.5b-instruct）
        └── 用户词库双向同步（data/p439_user_lexicon.json ↔ Rime userdb）
```

**两条替换路线对比（用户选定 Rime 路线）**：

| 路线 | 工程 | 本地构建条件 | 结论 |
|------|------|-------------|------|
| ① 自研 TSF 文本服务 | C++/COM/WinRT，数百行 + 签名 + 注册 + 全应用兼容测试 | ❌ 无 cl.exe/clang 编译器 | 暂缓（需装 VS） |
| ② Rime 小狼毫外壳 + 本引擎后端 | 复用成熟 TSF 前端；后端 = schema + 词库 + 插件 | ✅ 接入包为纯文本配置，可完整产出 | **执行中** |

## 二、已交付接入包（configs/rime/）

| 文件 | 内容 | 说明 |
|------|------|------|
| `p439.schema.yaml` | 输入方案定义（speller/translator/engine） | 编码 = 全拼 + 缩写同表 |
| `p439.dict.yaml` | 主词库 46 条（自动生成） | 全拼/缩写同表，同码异义按 weight 排序（bhys→不好意思 950 / 备份预算 800） |
| `p439_abbr.dict.yaml` | 缩写参考表 32 条 | 独立维护用 |
| `scripts/gen_rime_dict.py` | 场景词典 → Rime 词库生成器 | 数据驱动：改 `configs/model/pinyin_scene.yaml` 后重跑即可 |

**能力映射**：

| P439 能力 | Rime 侧实现 | 状态 |
|-----------|------------|------|
| 缩写快输（bhys→双义） | 缩写编码入主词典，weight 排序 | ✅ 已交付 |
| 全拼输入 | 拼音去空格作编码 | ✅ 已交付 |
| 前缀候选 | speller `enable_completion` | ✅ 已交付 |
| 场景静态消歧 | 词库 weight 体现（chat/office 同码共存） | ✅ 静态版 |
| 场景**动态**切换 | librime 插件 / 多方案热切换 | ⏳ 里程碑 1 |
| 声调标注上屏 | librime 插件（上屏前改写） | ⏳ 里程碑 2 |
| Transformer AI 联想 | librime 插件（HTTP→Ollama，异步） | ⏳ 里程碑 3 |
| 用户词库学习 | Rime userdb 自动记录 + 与 p439_user_lexicon.json 双向同步 | ⏳ 里程碑 4 |

## 三、启用步骤（用户侧）

1. 下载安装小狼毫（Weasel）：https://github.com/rime/weasel （约 20MB，需系统管理员权限注册 TSF）
2. 将本包三个文件复制到用户方案目录：`%APPDATA%\Rime\`
   - `p439.schema.yaml`、`p439.dict.yaml`（必选）
   - `p439_abbr.dict.yaml`（可选参考）
3. 小狼毫托盘菜单 → 「重新部署」
4. 系统托盘切换输入法到「音意双通」→ 全应用可用

**验证清单**（装好后逐项确认）：
- [ ] 记事本输入 `buhaoyisi` → 候选含「不好意思」
- [ ] 输入 `bhys` → 「不好意思」（950 排前）
- [ ] 输入 `kpi` → 「关键绩效指标」
- [ ] 全拼前缀 `kaih` → 「开会」
- [ ] 候选窗出现在光标处（TSF 提交正常）

## 四、限制与后续里程碑（如实声明）

1. **场景实时切换**：Rime 按 weight 静态排序；chat/office 同码（bhys）无法跟随"当前场景"动态换序。需 librime 插件读取场景信号（或用户手动切方案）。
2. **声调标注上屏**：Rime 上屏为纯汉字，带调拼音需插件改写提交文本。
3. **AI 联想**：Rime lua translator 无法做网络调用；需 librime C++ 插件（本地无编译器，装 VS 后可行）或外部服务桥。
4. **本包未在真实小狼毫环境验证**（本机未装）。schema/词典按 Rime 规范编写并通过 YAML/TSV 校验；装机后按第三节清单验证，若有不符按报错调整。

## 五、与全脑模型的关系

- 词库数据源 `configs/model/pinyin_scene.yaml` 由 `src/common/L4_0_engines/language/pinyin.py` 消费（认知矩阵装配）；
- 用户词库 `data/p439_user_lexicon.json` 与 Rime userdb 同步后，输入习惯沉淀可回流认知意识矩阵（用户画像）；
- Transformer 联想复用 L3 分层（Ollama GPU，qwen2.5:1.5b-instruct，0.3-1.5s），与迷你输入法同源。

## 六、下一步选择

- **立即**：安装小狼毫 → 启用本包 → 按验证清单实测；
- 里程碑 1（场景动态）：设计 librime 插件接口（需 VS 工具链）；
- 或先完成「全局热键唤起」迷你输入法（无系统级需求，纯 Python 可交付）。
