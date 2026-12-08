# P666 registry schema 盲区自查专项——主线读取路径 vs modules: 新分片

> 背景：他线 P663 发现诊断脚本只读旧 schema `components:` 分片、忽略 `modules:` 新分片（2726 条）。
> 本轮静态审计主线 registry 读取路径是否有同盲区。与 P665 系统验证线并行：只做代码/静态，不 boot、不改配置、不动工作树。

---

## 一、读取路径清单（每路径判定+证据行号）

| 路径 | 判定 | 证据行号 |
|------|------|---------|
| sharding.load_registry_modules()（聚合层） | ✅ 兼容 | `sharding.py` L156 遍历 `[0-9]*.yaml` 分片 `.get("modules",[])` 聚合；L151 单文件回退同读 `modules:` |
| training_engine.py 装配活性判定（P344 策略 mixin 装配） | ✅ 兼容 | L170 `for _m in sharding.load_registry_modules()`，读 `python_path`/`class_name`（新分片 schema）import |
| connectors/module_registry.py _read_registry_data() | ✅ 兼容 | L163-166 遍历分片 `.get("modules",[])`；L179-204 合并 auto_generated_components.yaml（旧 id/file/class schema）为 module_id/python_path/class_name；L214 归档回退读 `modules:` |
| base registry component_registry.discover_all_components | ✅ 兼容（与 yaml schema 无关） | L618→AutoWireBootstrapper.discover_and_wire；L251/277 pkgutil 包扫描，不读 components:/modules: yaml |
| config_router 加载 registry | N/A | config_router.py 0 处 module_registry/components/modules 引用（仅服务配置路由，不碰 registry） |
| integrator.py / topology/config.py 注册表读 | ✅ 兼容 | integrator L171/L763/L937 调 load_registry_modules；topology/config.py L58/L85 `.get("modules")` |

## 二、实跑读取确认（只读，不 boot 系统）

```
modules count= 2756
sample keys= ['module_id','python_path','class_name','module_type','description','layer','aliases','brain_region','auto_registered','status']
has module_id= 2756
```
主聚合层 `load_registry_modules()` 实返 **2756 条 modules:** 全可达（module_id/python_path/class_name 齐全），覆盖 P663 所述 2726 条新分片。

## 三、盲区判定结论：证伪（主线无盲区）

- **主线 registry 读取路径全部解析 `modules:` 新分片**（聚合层 sharding.load_registry_modules 统一出口，装配/连接器/拓扑均经此）。
- P663 发现的盲区在**诊断脚本**（tmp/ 工具链）只读旧 `components:`——非主线运行时读取路径。主线运行时不依赖该诊断脚本。
- 旧 `components:` schema（auto_generated_components.yaml）由 connectors L179-204 显式合并兼容，未丢失。

## 四、修复记录

**无修复**——主线读取路径无盲区，无需改动。诊断脚本盲区由 P663 线负责（本线不改诊断脚本）。

## 五、工程闭环

- 静态审计即交付；未 boot、未改配置、未动工作树（无 checkout/clean/stash）。
- 实跑 `load_registry_modules()` 只读验证 2756 条可达。
- 不自行 git 提交。

## 六、诚实边界

- 审计覆盖主要运行时读取路径（sharding/engine/connectors/base registry/config_router/integrator/topology）；个别冷门诊断/工具脚本若仍读 `components:` 旧 schema，属诊断侧（P663 范畴），非运行时装配活性判定路径。
- 计数 2756 含 auto_generated 合并后总数；P663 所述 2726 为分片原生数（差异=auto_generated 合并项）。

## 七、回滚

无代码改动，无需回滚。
