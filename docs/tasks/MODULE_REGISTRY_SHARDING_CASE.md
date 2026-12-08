# 模块注册表切片改造案例（Phase 10-补丁17）

## 1. 背景与触发
用户在核对配置时发现 `configs/model/module_registry/_index.yaml` 高达 **19056 行 / 1982 模块**，质疑为何未按 CONFIG.md v3.0 "每文件 ≤1000 行"规则切片。排查确认：**切片设计本就存在**（CONFIG.md v3.0 拆分子文件目录 42 个 / module_integration.yaml `_import_dir: "modules/"` / config_loader.from_directory 目录合并），但 module_registry 走**机器自动维护路径**（integrator_scan 扫描→单文件追加写回），从未接入切片规则——规则漏网者。

## 2. 数据分布实测（切片键选型）
| 维度 | 分布 | 结论 |
|---|---|---|
| module_type | submodule 1727 / wiring_node 230 / concept_node 19 | 不可作切片键 |
| layer | L4 1363（69%） | 单键超限 |
| brain_region | association 865 / cognitive 439 | 不均衡 |
| **python_path** | **全部 1982 有值**，前 3 段语义清晰 | **选定为切片键**；>100 分页（每页 ≤100 模块） |

## 3. 切片设计（最终形态）
- 目录：`configs/module_registry/<L0>/<NNN>_<键>[_p{n}].yaml`（L0 二级目录：common 184 / tiandao 30 / systems 5 / wiring 1）
- 键规则：python_path 前 3 段（不足取全；`wiring.concept.*` 归并）
- 分页：键下 >100 模块按 python_path 排序分页，每页 ≤100（≈1000 行卡线）
- _index.yaml：`_` 前缀不被 glob 加载；承载 total/shard_map/arch_id_mapping 等原 _meta 字段

## 4. 实施过程
1. **切片脚本** `scripts/shard_module_registry.py`（幂等、可复跑，内置映射/行数校验）
2. **sharding 工具** `src/common/L1_0_definitions/config/module_registry/sharding.py`：`load_registry_modules`（目录优先+单文件回退）/ `append_modules`（按键追加，满页新建分页）/ `iter_shards` / `write_shard`
3. **加载端** integrator.py 2.5 段 / full_auto_register dry-run / rebuild → sharding
4. **写回端** integrator.py `_append_to_registry` → sharding.append_modules；backfill → 逐片回填（提取 `_backfill_module_fields` 复用）
5. **引用端 6 处**：connectors/module_registry（_read_registry_data+_index meta）、module_id、canon、config/manager、_fingerprint（目录哈希）、dynamic/topology
6. **CI 4 处**：check_module_paths / check_wiring_consistency / check_config_refs_deep / change_impact_analyzer
7. **归档**：单文件 → `configs/_archive/20260804_module_registry.yaml`（L8 回退锚点）

## 5. 验证结果（V1-V7 全过）
- 目录加载 1982 = 单文件 1982；module_id→python_path 映射 diff=0
- 220 片全部 ≤1000 行；目录缺失回退归档单文件（L8）正常
- _index 保留 arch_id_mapping 13 条（运行时依赖，切片时易漏——本次修复点）
- check_module_paths：1982 模块 / 无效路径 0；12 个改动文件 py_compile 全过

## 6. 经验教训
1. **规则要有执行者**：CONFIG.md 切片规则对"人维护配置"生效，机器自动维护文件（module_registry）绕过规则——规则应覆盖所有写入路径，或对自动生成文件单独声明治理方式
2. **切片易丢 _meta**：原单文件 `_meta.arch_id_mapping`（品牌→中性映射）在切片时差点丢失，connectors 依赖它——切片必须保留运行时依赖的元数据字段（本次经验证发现后补入 _index）
3. **归档破坏回退**：单文件改名归档后，所有旧回退路径失效——统一将回退锚点改为归档路径（sharding.LEGACY_FILE + connectors + canon + module_id 4 处）
4. **IDE 写操作间歇超时**：scripts/ 目录编辑多次超时（Write/SearchReplace），非代码问题——间歇重试 + 小步编辑可恢复
5. **切片粒度**：首版按前 4 段细分产生 430 片（大量 1 模块片）；改前 3 段 + >100 分页 + L0 二级目录后收敛到 220 片，语义清晰

## 7. 衔接与预引
- 衔接：CONFIG.md v3.0 切片规则（本周期补齐其漏网者）；补丁16（配置文件为权威）；P1 统一注册链路
- 预引 Phase 8+：注册表增量演进（integrator_scan 自动注册新模块 → 自动落入正确切片）；配置指纹（_fingerprint）已支持目录哈希；健康度门（模块注册完整性校验可基于切片目录统计）
