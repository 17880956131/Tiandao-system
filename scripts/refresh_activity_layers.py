# -*- coding: utf-8 -*-
"""
scripts/refresh_activity_layers.py —— 六层活性链 activity_layers.yaml 自动重归层生成器（schema v2）

【活性链第七层「有效」（2026-10-26 规则 v3.8，本生成器不产出）】
  PROJECT_RULES §一 活性链已扩为七层：注册→编排→接线→装配→消费→活着→**有效**。
  本生成器只做**静态证据**扫描（registered/orchestrated/wired/assembled/consumed/alive），
  **「有效」层无法静态扫描**——它要求运行时目标指标前后对比真实改善（loss 真降/任务成功率提升/
  产物被下游真实使用），必须由验收方在运行时给出证据，禁止以"有输出/有梯度/有日志"冒充。

【OS 五机制落配置细节】
  1. 契约先行(DriverEntry门禁) -> registered 每条加 contract
       contract_ok / no_di / service_or_io / abstract / unknown
       映射源: tmp/audit_out/shardD_batch{1,2,3}_judge.csv 的「四态」列（已落盘判定表）
         A(可装配待契约)        -> contract_ok
         C(pending_assembly)    -> contract_ok
         B(infra_sink 非训练图) -> service_or_io
         D(悬空 MISSING)        -> unknown
         判定表未覆盖            -> unknown（诚实，不编造）
  2. 按需装配(总线枚举->probe->绑定) -> assembled 每条加 via
       via = assembly 文件#invoke#method
  3. 依赖拓扑(systemd After=)      -> wired 每条加 via + requires
       via = wiring 文件:行号(命中规则) ; requires = wiring_rules.yaml 中 source/target 关联 id
  4. 分区异构                      -> 各层内部 groups 分组
       registered 按 contract 分组 ; assembled 按 region 分组
  5. 活着可观测(健康检查)          -> alive 每条加 proven + count_hook
       proven = forward 实证方式+时间戳(P585/P597/P600 证据文件)
       count_hook = 运行时调用计数钩子配置声明（仅落结构，不改引擎代码）

【手工/自动字段合并（关键）】
  自动字段（每次扫描重生）: layer / via / requires / proven
  手工字段（保留合并，不被覆盖）: contract 判定、count_hook 自定义开关
  若某 id 装配已不在扫描结果 -> via/proven 标 unknown 待重判，contract 仍保留。

【硬约束】本脚本只读 configs/ 下现有配置做扫描，只写：
  - configs/model/activity_layers.yaml（重生成）
  - data/audit/activity_layers_detail.csv（升级列）
 不改任何其他现有配置/代码。零删文件。
"""
import os, sys, glob, json, csv, collections, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import yaml

SCHEMA_VERSION = "2.0"
TODAY = "2026-10-11"

# ---------------------------------------------------------------------------
# 0. 载入 registry 全集
# ---------------------------------------------------------------------------
def load_registry():
    p = os.path.join("tmp", "registry_raw.json")
    reg = json.load(open(p, encoding="utf-8"))
    return reg

# ---------------------------------------------------------------------------
# 1. 契约先行: contract 映射（源：已落盘判定表 shardD_batch{1,2,3}_judge.csv）
# ---------------------------------------------------------------------------
# 四态 -> contract 枚举
FOURSTATE_TO_CONTRACT = {
    "A": "contract_ok",       # 可装配待契约：真实模型类，可挂 invoke
    "C": "contract_ok",       # pending_assembly：算法有效，暂无装配点
    "B": "service_or_io",     # infra_sink：非训练图设施(工具/服务/注册/编排)
    "D": "unknown",           # 悬空 MISSING：文件/类查无
}

def load_contract_map():
    """id -> (contract, region, python_path, class_name, 四态, 证据)。
    未被判定表覆盖的 id -> unknown（诚实）。"""
    judge = {}
    files = [
        "tmp/audit_out/shardD_batch1_judge.csv",
        "tmp/audit_out/shardD_batch2_judge.csv",
        "tmp/audit_out/shardD_batch3_judge.csv",
    ]
    for f in files:
        if not os.path.exists(f):
            continue
        for row in csv.DictReader(open(f, encoding="utf-8-sig")):
            mid = row.get("module_id")
            if not mid:
                continue
            st = (row.get("四态") or "").strip()
            contract = FOURSTATE_TO_CONTRACT.get(st, "unknown")
            judge[mid] = {
                "contract": contract,
                "fourstate": st,
                "region": row.get("region"),
                "python_path": row.get("python_path"),
                "class_name": row.get("class_name"),
                "evidence": (row.get("证据") or "")[:80],
            }
    return judge

# ---------------------------------------------------------------------------
# 2. 按需装配: 扫描 assembly invoke 块 -> assembled via
# ---------------------------------------------------------------------------
def scan_assembly():
    """返回 id -> {via, region, class_path, class_name, method, stage, file}"""
    ASM_FILES = (
        glob.glob("configs/model/cognitive/assembly/*.yaml")
        + ["configs/model/cognitive/cognitive_matrix_assembly.yaml"]
    )
    out = {}
    for f in ASM_FILES:
        if not os.path.exists(f):
            continue
        try:
            d = yaml.safe_load(open(f, encoding="utf-8"))
        except Exception:
            continue
        rel = os.path.relpath(f, ROOT).replace("\\", "/")
        def walk(v):
            if isinstance(v, dict):
                if "name" in v and "invoke" in v:
                    nm = v["name"]
                    if isinstance(nm, str):
                        inv = v["invoke"] or {}
                        method = inv.get("method", "forward")
                        stage = inv.get("stage", "")
                        via = f"{rel}#invoke:{nm}#method={method}"
                        if stage:
                            via += f"#stage={stage}"
                        out[nm] = {
                            "via": via,
                            "region": v.get("brain_region") or v.get("region"),
                            "class_path": v.get("class_path"),
                            "class_name": v.get("class_name"),
                            "method": method,
                            "stage": stage,
                            "file": rel,
                        }
                for x in v.values():
                    walk(x)
            elif isinstance(v, list):
                for x in v:
                    walk(x)
        walk(d)
    return out

# ---------------------------------------------------------------------------
# 3. 依赖拓扑: 扫描 wiring yaml 行号 -> wired via + requires
# ---------------------------------------------------------------------------
def scan_wiring(REG_IDS):
    """
    返回:
      wired_via: id -> [ "file:line(matched_text)", ... ]
      requires:  id -> sorted set of 关联组件 id（来自 wiring_rules.yaml source/target）
    """
    WIRE_FILES = glob.glob("configs/model/wiring/**/*.yaml", recursive=True)
    wired_via = collections.defaultdict(list)
    # 逐行扫描：定位每个 registry id 作为标量出现的文件:行号
    for f in WIRE_FILES:
        rel = os.path.relpath(f, ROOT).replace("\\", "/")
        try:
            lines = open(f, encoding="utf-8").read().splitlines()
        except Exception:
            continue
        for i, ln in enumerate(lines, 1):
            stripped = ln.strip()
            # 只看标量值行（含冒号后的字符串），提取引号内或冒号后的值
            m = re.match(r"^\s*-?\s*\w[\w.]*:\s*(.+?)\s*(#.*)?$", ln)
            if not m:
                continue
            val = m.group(1).strip().strip("'\"")
            # 去掉 list 内联 [a, b] 形态不精确，跳过复杂值
            if val in REG_IDS:
                wired_via[val].append(f"{rel}:{i}")
    # requires: 从 wiring_rules.yaml 提取 source/target 关联
    requires = collections.defaultdict(set)
    rules_path = "configs/model/wiring/wiring_rules.yaml"
    if os.path.exists(rules_path):
        try:
            rules = yaml.safe_load(open(rules_path, encoding="utf-8")) or []
        except Exception:
            rules = []
        def _norm(x):
            if isinstance(x, list):
                return [t for t in x if isinstance(t, str)]
            if isinstance(x, str):
                return [x]
            return []
        for r in rules:
            if not isinstance(r, dict):
                continue
            sid = r.get("id")
            srcs = _norm(r.get("source"))
            tgts = _norm(r.get("target"))
            for s in srcs:
                if s in REG_IDS:
                    for t in tgts:
                        if t in REG_IDS and t != s:
                            requires[s].add(t)
            for t in tgts:
                if t in REG_IDS:
                    for s in srcs:
                        if s in REG_IDS and s != t:
                            requires[t].add(s)
    return wired_via, {k: sorted(v) for k, v in requires.items()}

# ---------------------------------------------------------------------------
# 4. alive proven 证据映射（P585/P597/P600）
# ---------------------------------------------------------------------------
# 由 assign_layers.py 的 alive_list 分组（保持与 P602 基线一致）
ALIVE_P585 = [
    "lif_neuron","lif_neuron_array","adaptive_lif_neuron","stdp_spike",
    "pulse_encoder","visual_spike_train","auditory_spike_train","touch_spike_train",
    "motor_cortex","action_executor","basal_ganglia","cerebellum",
    "cerebellum_cmac_controller","dopamine_reward_system","ppo_agent","hierarchical_rl",
    "hermes_transformer","language_understanding_hub","recursive_consciousness_core",
    "knowledge_transfer_engine","sleep_consolidation_system",
]
ALIVE_P597 = ["encoder_alignment_layer","speaker_embedding_extractor",
              "liquid_neuron_population","unified_neural_layer","auditory_attention_gate"]
ALIVE_P600_LINE2 = ["wi_fi_csi_component"]
ALIVE_P600_LINE2B = ["hippocampus_module","snn_decoder","hybrid_vla_system_npu_vla"]

def build_proven_map():
    proven = {}
    for x in ALIVE_P585:
        proven[x] = "CPU实例化 forward 输出有限非NaN (P585统一验证,p583_verify_report.txt) @2026-10-10"
    for x in ALIVE_P597:
        proven[x] = "CPU实例化 forward 输出有限非NaN (P597 shardD_forward_out.txt) @2026-10-11"
    for x in ALIVE_P600_LINE2:
        proven[x] = "CPU装配 invoke=forward 有限非NaN (P600 line2_verify_out.txt) @2026-10-11"
    for x in ALIVE_P600_LINE2B:
        proven[x] = "CPU装配 invoke=forward PRESENT (P600 line2b_report.md) @2026-10-11"
    # P608 三大家族接入：CPU 实例化 推理入口有限非NaN
    # P608 收口后升级：simplified/unified 已在 association 阶段引擎真实消费（predict requires_grad/flatten 修复）
    for x in ["simplified_world_model","unified_world_model"]:
        proven[x] = "association阶段引擎消费 predict 有限非NaN (P608收口 p608_fix_wm_verify_out.txt) @2026-10-11"
    for x in ["common_L4_1_models_neuro_vae","vision_shared_vae"]:
        proven[x] = "CPU实例化 forward 合成张量有限非NaN (P608 p608_consume_out.txt) @2026-10-11"
    # P608 收口：XFM encode 经引擎路由消费 (1,256) finite（get_latent_dim 修正后）
    proven["common_L4_1_models_neuro_cross_modal_flow"] = \
        "引擎路由 encode 合成张量有限非NaN (P608收口 p608_fix_diff_out.txt) @2026-10-11"
    # P608 续：jepa action=None 容错后经 association 引擎消费 (1,256) finite
    proven["jepa_world_model"] = \
        "association阶段引擎消费 forward 有限非NaN (P608续 p608_vision_verify_out.txt) @2026-10-11"
    # P608 第三轮：视觉 3 项 io_input_mixin cn 路由/专用键 + 装配消费实证
    proven["multi_hypothesis_world_model"] = \
        "association阶段引擎消费 predict_scenarios (1,128) 有限非NaN (P608三轮 p608_vision2_verify_out.txt) @2026-10-11"
    proven["world_model_calibration"] = \
        "association阶段引擎消费 calibrate rmse=0.0 (P608三轮 p608_vision2_verify_out.txt) @2026-10-11"
    proven["pixel_world_model_backend"] = \
        "association阶段引擎消费 predict_next (8,) 有限非NaN (P608三轮 p608_vision2_verify_out.txt) @2026-10-11"
    # P608 第四轮：diffusion_predictor numpy 转换分支 + 装配消费实证
    proven["diffusion_predictor"] = \
        "association阶段引擎消费 predict numpy (256,) 有限非NaN (P608四轮 p608_diffusion_verify_out.txt) @2026-10-11"
    return proven

def default_count_hook(cid):
    """运行时调用计数钩子配置声明（仅结构，不强制改引擎）。"""
    return {
        "enabled": False,
        "counter_key": f"{cid}_calls",
        "sample_interval": 100,
    }

# [P608] 已实证装配 invoke 消费路径真实可消费的组件：count_hook 开启（其余保持默认关）。
#   enabled=True 后，装配 invoke 消费路径每触发即计数（sample_interval=1 便于对账实证）。
P608_COUNT_HOOK_ENABLED = {
    "adaptive_lif_neuron",
    "hermes_transformer",
    "common_L4_1_models_neuro_vae",
}

# ---------------------------------------------------------------------------
# P604 ag_only 归属裁决（主控裁决，写死执行；27 条唯一 id）
# ---------------------------------------------------------------------------
# 9 条：registered + contract=contract_ok + consumer_candidate（建议消费位点）
# [P608四轮] diffusion_predictor 已解除本裁决：io_input_mixin numpy 转换分支+装配契约接活，
#   association 阶段装配消费实证 (256,) finite（tmp/p608_diffusion_verify_out.txt），不再属 consumer_candidate。
ADJUDICATED_CONSUMER_CANDIDATE = {
    "alignment_ensemble": "encoder_alignment_layer",
    "causal_reasoning": "cognitive_matrix",
    "depth_estimator": "视觉depth链",
    "energy_model": "代谢链",
    "multimodal_language_bridge": "语言桥(已有世代权重)",
    "recurrent_memory": "hippocampus/memory链",
    "unified_multimodal_encoder": "sensory编码链",
    "experience_replay_buffer": "训练引擎(training/infra)",
}
# 2 条：registered + contract=service_or_io（编排/校验设施，不进训练图）
ADJUDICATED_SERVICE_IO = ["training_orchestrator_core", "three_layer_checkpoint"]
# 16 条：special_archived（_component_set_backup deprecated，保留源码备份不删，不进训练图）
ADJUDICATED_ARCHIVED = {
    "brush_stroke": "src/common/L4_1_models/world_model/_component_set_backup/perception/flow/to/action.py",
    "camera_action": "src/common/L4_1_models/world_model/_component_set_backup/perception/flow/to/video_action.py",
    "optical_flow_l412": "src/common/L4_1_models/world_model/_component_set_backup/perception/optical/flow.py",
    "perception_jepa_encoder": "src/common/L4_1_models/world_model/_component_set_backup/perception/jepa/encoder.py",
    "vision_encoder_vision": "src/common/L4_1_models/world_model/_component_set_backup/perception/vision/encoder.py",
    "attention_memory": "src/common/L4_1_models/world_model/_component_set_backup/cognitive/attention/memory.py",
    "hierarchical_planner": "src/common/L4_1_models/world_model/_component_set_backup/cognitive/hierarchical/planner.py",
    "jepa_trainer": "src/common/L4_1_models/world_model/_component_set_backup/cognitive/self/supervised/trainer.py",
    "freq_pinn_physics_engine": "src/common/L4_1_models/world_model/_component_set_backup/physics/freq/pinn/world/model.py",
    "mujoco_physics": "src/common/L4_1_models/world_model/_component_set_backup/physics/mujoco/physics.py",
    "newtonian_physics": "src/common/L4_1_models/world_model/_component_set_backup/physics/newtonian/physics.py",
    "pde_physics": "src/common/L4_1_models/world_model/_component_set_backup/physics/pde/physics.py",
    "feature_aligner": "src/common/L4_1_models/world_model/_component_set_backup/alignment/feature/aligner.py",
    "multi_model_aligner": "src/common/L4_1_models/world_model/_component_set_backup/alignment/multi/model/aligner.py",
    "l4_wm_integration_ensemble": "src/common/L4_1_models/world_model/_component_set_backup/integration/ensemble/integrator.py",
    "cognitive_ensemble": "src/common/L4_1_models/world_model/_component_set_backup/cognitive_ensemble.py",
}


# ---------------------------------------------------------------------------
# 5. 主流程
# ---------------------------------------------------------------------------
def load_existing_manual():
    """读现有 activity_layers.yaml，提取手工字段（contract 判定 / count_hook 自定义），
    用于合并保留。返回 id -> {contract, count_hook, requires_override}。"""
    path = "configs/model/activity_layers.yaml"
    preserved = {}
    if not os.path.exists(path):
        return preserved
    try:
        d = yaml.safe_load(open(path, encoding="utf-8"))
    except Exception:
        return preserved
    layers = (d or {}).get("layers", {})
    for lname, lbody in layers.items():
        for det in (lbody.get("detail") or []):
            cid = det.get("id")
            if not cid:
                continue
            entry = {}
            if det.get("contract"):
                entry["contract"] = det["contract"]
            if det.get("count_hook"):
                entry["count_hook"] = det["count_hook"]
            if det.get("requires"):
                entry["requires"] = det["requires"]
            if entry:
                preserved[cid] = entry
    return preserved

def relayer(reg, assembled_scan, wired_via, wired_requires):
    """重算归层。复用 P602 evidence_sets.json 做成员判定（精确复现基线），
    assembled/wired 实时扫描仅用于 via/requires 富字段。"""
    ev = json.load(open("tmp/evidence_sets.json", encoding="utf-8"))
    alive_set = set(ev["alive"])
    consumed_set = set(ev["consumed"])
    assembled_set = set(ev["assembled"])
    wired_set = set(ev["wired"])
    orch_set = set(ev["orchestrated"])

    TIER = {"registered":0,"orchestrated":1,"wired":2,"assembled":3,"consumed":4,"alive":5}
    SPECIAL = {"superseded","deprecated"}

    items = {}
    counter = collections.Counter()
    for mid, meta in reg.items():
        status = meta.get("status")
        hits = []
        if mid in alive_set: hits.append("alive")
        if mid in consumed_set: hits.append("consumed")
        if mid in assembled_set: hits.append("assembled")
        if mid in wired_set: hits.append("wired")
        if mid in orch_set: hits.append("orchestrated")
        if hits:
            layer = max(hits, key=lambda h: TIER[h])
        elif status in SPECIAL:
            layer = "special"
        else:
            layer = "registered"
        items[mid] = {"layer": layer, "region": meta.get("layer"), "status": status}
        counter[layer] += 1
    return items, counter, alive_set, consumed_set, assembled_set, wired_set

def main():
    reg = load_registry()
    REG_IDS = set(reg.keys())
    print(f"[refresh] registry unique ids: {len(REG_IDS)}")

    contract_map = load_contract_map()
    print(f"[refresh] judge-table contract mappings: {len(contract_map)}")

    assembled_scan = scan_assembly()
    print(f"[refresh] assembly invoke blocks scanned: {len(assembled_scan)}")

    wired_via, wired_requires = scan_wiring(REG_IDS)
    print(f"[refresh] wired ids (line-localized): {len(wired_via)}; wiring_rules requires edges: {sum(len(v) for v in wired_requires.values())}")

    proven_map = build_proven_map()
    preserved = load_existing_manual()
    print(f"[refresh] preserved manual fields from existing yaml: {len(preserved)}")

    items, counter, alive_set, consumed_set, assembled_set, wired_set = relayer(
        reg, assembled_scan, wired_via, wired_requires)

    # ---- P604 ag_only 裁决覆盖（在证据归层之后，强制改层）----
    adj_override = {}  # id -> {layer, contract?, consumer_candidate?, archived_path?}
    for cid, site in ADJUDICATED_CONSUMER_CANDIDATE.items():
        if cid in items:
            adj_override[cid] = {"layer": "registered", "contract": "contract_ok",
                                 "consumer_candidate": site}
    for cid in ADJUDICATED_SERVICE_IO:
        if cid in items:
            adj_override[cid] = {"layer": "registered", "contract": "service_or_io"}
    for cid, path in ADJUDICATED_ARCHIVED.items():
        if cid in items:
            adj_override[cid] = {"layer": "special_archived", "archived_path": path}
    for cid, ov in adj_override.items():
        items[cid]["layer"] = ov["layer"]

    # ---- 构建各层 detail ----
    order = ["registered","orchestrated","wired","assembled","consumed","alive"]
    layers_map = {k: [] for k in order}
    special_list = []
    archived_list = []
    for mid, it in items.items():
        if it["layer"] == "special":
            special_list.append(mid)
        elif it["layer"] == "special_archived":
            archived_list.append(mid)
        else:
            layers_map[it["layer"]].append(mid)
    for k in order:
        layers_map[k].sort()

    def build_detail(lname, ids):
        det = []
        for mid in ids:
            row = {"id": mid}
            pres = preserved.get(mid, {})
            if lname == "registered":
                j = contract_map.get(mid)
                # P604 裁决优先：consumer_candidate / service_or_io 写死 contract
                if mid in ADJUDICATED_CONSUMER_CANDIDATE:
                    contract = "contract_ok"
                    row["consumer_candidate"] = ADJUDICATED_CONSUMER_CANDIDATE[mid]
                elif mid in ADJUDICATED_SERVICE_IO:
                    contract = "service_or_io"
                elif j:
                    contract = j["contract"]
                else:
                    contract = pres.get("contract") or "unknown"
                row["contract"] = contract
                row["group"] = contract
                if j:
                    row["fourstate"] = j["fourstate"]
            elif lname == "wired":
                via = wired_via.get(mid, ["unknown:待重判"])
                row["via"] = via[0] if len(via) == 1 else via
                req = pres.get("requires") or wired_requires.get(mid, [])
                row["requires"] = req if req else []
                row["group"] = "wired"
            elif lname == "assembled":
                a = assembled_scan.get(mid)
                row["via"] = a["via"] if a else "unknown:装配已不在扫描结果"
                row["region"] = a.get("region") if a else items[mid].get("region")
                row["group"] = a.get("region") or "ungrouped"
            elif lname == "alive":
                row["proven"] = proven_map.get(mid, "unknown:无 forward 实证记录")
                ch = pres.get("count_hook") or default_count_hook(mid)
                if mid in P608_COUNT_HOOK_ENABLED:
                    ch = dict(ch)
                    ch["enabled"] = True
                    ch["sample_interval"] = 1
                row["count_hook"] = ch
                row["group"] = "alive"
            elif lname == "consumed":
                row["group"] = "consumed"
            det.append(row)
        return det

    layers_body = {}
    for k in order:
        ids = layers_map[k]
        detail = build_detail(k, ids)
        # groups 分组
        groups = collections.OrderedDict()
        if k == "registered":
            for g in ["contract_ok","no_di","service_or_io","abstract","unknown"]:
                members = [r["id"] for r in detail if r.get("group") == g]
                if members:
                    groups[g] = members
        elif k == "assembled":
            for r in detail:
                g = r.get("region") or "ungrouped"
                groups.setdefault(g, []).append(r["id"])
        else:
            groups[k] = list(ids)
        layers_body[k] = {
            "count": len(ids),
            "groups": dict(groups),
            "items": list(ids),          # v1 兼容：扁平 id 列表
            "detail": detail,            # v2 新增：富字段
        }

    # ---- 机制级 116 条（保留）----
    mech_items = {}
    for p in ["configs/systems/mechanism_placement.yaml",
              "configs/services/mechanism_placement.yaml",
              "configs/model/mechanism_placement.yaml"]:
        if not os.path.exists(p):
            continue
        try:
            d = yaml.safe_load(open(p, encoding="utf-8"))
        except Exception:
            continue
        for m in d.get("mechanisms", []) or []:
            mid = m.get("id")
            s = str(m.get("activity_layer") or "")
            if "→" in s: s = s.split("→")[-1]
            L = ("alive" if "活着" in s else "consumed" if "消费" in s
                 else "assembled" if "装配" in s else "wired" if "接线" in s
                 else "orchestrated" if "编排" in s else "registered")
            mech_items[mid] = {"id": mid, "layer": L,
                               "raw_activity_layer": m.get("activity_layer"),
                               "domain": m.get("domain"), "status": m.get("status")}

    # ---- P608 编排层可见性修复：orchestrated 引用真实存在但被最高层归层吸收 ----
    ev_data = json.load(open("tmp/evidence_sets.json", encoding="utf-8"))
    orch_list = ev_data.get("orchestrated", [])
    orch_ev = ev_data.get("orch_ev", {})
    orchestrated_refs = [
        {"id": mid, "current_layer": items[mid]["layer"],
         "refs": orch_ev.get(mid, [])}
        for mid in orch_list
    ]

    doc = {
        "_meta": {
            "title": "天道系统 六层活性链配置化分层（金字塔体系）",
            "schema_version": SCHEMA_VERSION,
            "version": "P602-v2",
            "generated_by": "scripts/refresh_activity_layers.py（自动重归层）",
            "prev_generator": "tmp/assign_layers.py + tmp/finalize_layers.py（v1）",
            "五机制": {
                "契约先行_DriverEntry门禁": "registered.*detail[].contract ∈ {contract_ok,no_di,service_or_io,abstract,unknown}",
                "按需装配_总线probe绑定": "assembled.*detail[].via = assembly文件#invoke#method",
                "依赖拓扑_systemdAfter": "wired.*detail[].via=文件:行号 ; wired.*detail[].requires=关联组件id",
                "分区异构_groups": "各层 groups 内部分组，不同形态不混装",
                "活着可观测_健康检查": "alive.*detail[].proven=实证方式+时间戳 ; count_hook=计数钩子配置声明",
            },
            "口径说明": [
                "registered 注册层：仅 module_registry 分片有条目，无任何链引用（兜底）",
                "orchestrated 编排层：被 routes.yaml / serial_stages 引用",
                "wired 接线层：configs/model/wiring/ 下标量值精确命中 registry id",
                "assembled 装配层：cognitive/assembly/*.yaml 中带 invoke 契约的组件 name",
                "consumed 消费层：P585 修复后统一计算图 stage 权威收集",
                "alive 活着层：CPU 实例化 forward 输出有限非 NaN 实证",
            ],
            "归层算法": "取最高证据层：alive>consumed>assembled>wired>orchestrated>registered；P604 ag_only 裁决在其后强制改层",
            "manual_vs_auto": "自动字段(layer/via/proven)由扫描重生；手工字段(contract判定/requires/count_hook自定义/ag_only裁决)保留合并",
            "计数": {k: len(layers_body[k]["items"]) for k in order},
            "special_superseded_count": len(special_list),
            "special_archived_count": len(archived_list),
            "special_total": len(special_list) + len(archived_list),
            "registry_unique_total": len(reg),
        },
        "layers": layers_body,
        "special_superseded_deprecated": {
            "count": len(special_list),
            "note": "auto_generated 失效层（superseded/deprecated），不作为活性组件，未纳入六层金字塔",
            "ids": sorted(special_list),
        },
        "special_archived": {
            "count": len(archived_list),
            "note": "P604 裁决归档：_component_set_backup/ 下 deprecated 源码备份，保留不删，不进训练图，归档段可查",
            "items": [
                {"id": mid, "archived_path": ADJUDICATED_ARCHIVED[mid],
                 "disposal": "archived:保留源码备份，不接入训练图"}
                for mid in sorted(archived_list)
            ],
        },
        "mechanisms": {
            "count": len(mech_items),
            "items": mech_items,
        },
        "orchestrated_refs": {
            "count": len(orchestrated_refs),
            "note": "P608 编排层可见性修复：以下组件有编排引用（三层 routes.yaml / dynamic_activation.yaml 命中 registry id），"
                    "但按归层算法取最高证据层已流入更高层（alive/consumed/wired），故 orchestrated 层 count=0。"
                    "此处列出证据与当前层，归层语义不变（编排存在且有效，仅补可见性）。",
            "items": orchestrated_refs,
        },
    }

    os.makedirs("data/audit", exist_ok=True)
    out_yaml = "configs/model/activity_layers.yaml"
    with open(out_yaml, "w", encoding="utf-8") as f:
        f.write("# 天道系统 六层活性链配置化分层（金字塔体系）—— 权威真源 schema v2\n")
        f.write("# 由 scripts/refresh_activity_layers.py 生成；五机制落字段见 _meta.五机制\n")
        f.write("# items 为 v1 兼容扁平 id 列表；detail/groups 为 v2 新增富字段。本文件只读产出。\n")
        f.write(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=140))
    print(f"[refresh] wrote {out_yaml}")

    # ---- 明细 CSV（升级列）----
    csv_path = "data/audit/activity_layers_detail.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","region","layer","status","contract","consumer_candidate","via","requires",
                    "proven","count_hook_enabled","group","evidence"])
        for mid in sorted(items.keys()):
            it = items[mid]
            # 定位 detail
            row = {}
            for r in layers_body.get(it["layer"], {}).get("detail", []):
                if r["id"] == mid:
                    row = r; break
            j = contract_map.get(mid, {})
            contract = row.get("contract") or j.get("contract") or ""
            ccand = row.get("consumer_candidate") or ""
            via = row.get("via") or ""
            if isinstance(via, list): via = "|".join(via)
            req = row.get("requires") or []
            if isinstance(req, list): req = "|".join(req)
            proven = row.get("proven") or ""
            ch = row.get("count_hook") or {}
            che = ch.get("enabled","") if isinstance(ch, dict) else ""
            grp = row.get("group") or ""
            ev = f"fourstate={j.get('fourstate','')} {j.get('evidence','')}".strip()
            w.writerow([mid, it.get("region"), it["layer"], it.get("status"),
                        contract, ccand, via, req, proven, che, grp, ev])
    print(f"[refresh] wrote {csv_path}")

    # ---- 控制台对账 ----
    print("=== 六层计数（schema v2 + P604 裁决）===")
    total = 0
    for k in order:
        c = layers_body[k]["count"]
        n_items = len(layers_body[k]["items"])
        total += c
        flag = "OK" if c == n_items else "MISMATCH"
        print(f"  {k:13s} count={c:5d} items={n_items:5d} [{flag}]")
    sp = len(special_list); ar = len(archived_list); total += sp + ar
    print(f"  special_superseded count={sp}")
    print(f"  special_archived   count={ar}")
    print(f"  special_total      ={sp+ar}")
    print(f"  >>> 六层+special 合计 = {total} (registry_unique_total={len(reg)}) "
          f"[{'OK 2858不变' if total==len(reg) else 'MISMATCH'}]")
    # contract 分布
    cc = collections.Counter(r.get("contract") for r in layers_body["registered"]["detail"])
    print(f"  registered contract 分布: {dict(cc)}")
    print("DONE.")

if __name__ == "__main__":
    main()
