"""
编排层精细剖析：在 train_step 各阶段插入计时桩
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import numpy as np

from common.L2_0_tools.perf import optimize_for_cpu
optimize_for_cpu()

from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator

orch = SelfEvolvingOrchestrator(load_existing=False)
orch.bootstrap()

text = "人工智能深度学习认知科学神经网络"

# 给 train_step 打桩
import types

# 保存原始方法
original_train_step = orch.train_step

# 计时桩字典
stage_times = {}

import logging
_logger = logging.getLogger(__name__)
def timed_train_step(text, optimizer=None):
    """带计时的 train_step 包装器"""
    t_total = time.perf_counter()

    # ── 阶段1: 概念提取 ──
    t0 = time.perf_counter()
    # 手动执行概念提取逻辑
    known_concepts = [k for k in orch.H._basis.keys()
                      if not k.startswith('dim_') and not k.startswith('vis_')
                      and len(k) >= 1]
    text_stripped = text.strip()
    _stop_words = {'是', '一', '种', '的', '有', '从', '到', '和', '用',
                   '于', '也', '为', '中', '这', '不', '就', '都', '而',
                   '与', '其', '及', '以', '对', '所', '等', '在', '被',
                   '但', '而', '还', '能', '会', '要', '可', '出', '需',
                   '通', '过', '来', '等'}
    matched = []
    for concept in sorted(known_concepts, key=len, reverse=True):
        if concept in _stop_words:
            continue
        idx = 0
        while True:
            pos = text_stripped.find(concept, idx)
            if pos < 0:
                break
            matched.append((pos, pos + len(concept), concept))
            idx = pos + len(concept)

    common_concepts = ['意识', '思维', '状态', '感知', '学习', '知识', '结构',
                       '过程', '优化', '自身', '语言', '符号', '系统', '表达',
                       '交流', '理解', '推理', '逻辑', '情感', '记忆', '认知',
                       '创造', '发现', '想象', '自我', '存在', '意义',
                       '好奇', '探索', '未知', '驱动', '模式']
    for concept in common_concepts:
        if concept in known_concepts:
            continue
        idx = 0
        while True:
            pos = text_stripped.find(concept, idx)
            if pos < 0:
                break
            matched.append((pos, pos + len(concept), concept))
            idx = pos + len(concept)

    ordered_concepts = []
    seen = set()
    for _, _, c in sorted(matched):
        if c not in seen:
            ordered_concepts.append(c)
            seen.add(c)

    stage_times['概念提取'] = stage_times.get('概念提取', 0) + (time.perf_counter() - t0)

    # ── 阶段2: Hilbert 编码 ──
    t0 = time.perf_counter()
    extracted_concepts = {c: 0.5 for c in ordered_concepts[:32]}
    if ordered_concepts:
        new_registered = 0
        for concept in ordered_concepts:
            if concept not in orch.H._basis:
                try:
                    prior = max(0.1, min(0.8, 1.0 / (len(concept) + 1)))
                    orch.H.register_concept(concept, prior_weight=prior)
                    new_registered += 1
                except Exception as e:
                    _logger.debug("timed_train_step 操作失败: %s", e)

        v = min(orch.model.vocab_size, 500)
        ids = []
        for c in ordered_concepts[:32]:
            h = 0
            for ch in c:
                h = (h * 31 + ord(ch)) & 0xFFFFFFFF
            ids.append(h % v)
        while len(ids) < 32:
            ids.append(ids[len(ids) % len(ordered_concepts)])
        ids = ids[:32]
        x = torch.tensor([ids], dtype=torch.long)
        orch.H.encode_superposition(extracted_concepts)
    else:
        x = torch.randint(0, min(orch.model.vocab_size, 500), (1, 32))
    stage_times['Hilbert编码'] = stage_times.get('Hilbert编码', 0) + (time.perf_counter() - t0)

    # ── 阶段3: 传感器采集 ──
    t0 = time.perf_counter()
    orch._sensory_context = None
    orch._audio_context = None
    orch._touch_context = None
    if hasattr(orch, '_sensor_pool') and orch._sensor_pool is not None:
        try:
            vision_frame = orch._sensor_pool.get_latest("camera/rgb")
            if vision_frame is not None:
                frame = getattr(vision_frame, 'data', vision_frame)
                if isinstance(frame, np.ndarray):
                    frame = np.clip(frame.astype(np.float32), 0, 255)
                    if frame.shape[0] != 64 or frame.shape[1] != 64:
                        import cv2
                        frame = cv2.resize(frame, (64, 64))
                    frame = frame / 255.0
                    if frame.ndim == 3 and frame.shape[2] == 3:
                        orch._sensory_context = torch.tensor(frame).permute(2, 0, 1).unsqueeze(0).float()
                    elif frame.ndim == 2:
                        orch._sensory_context = torch.tensor(frame).unsqueeze(0).unsqueeze(0).float()
        except Exception as e:
            _logger.debug("timed_train_step 操作失败: %s", e)
    stage_times['传感器采集'] = stage_times.get('传感器采集', 0) + (time.perf_counter() - t0)

    # ── 阶段4: 模型前向传播 ──
    t0 = time.perf_counter()
    target = x.clone()
    out = orch.model.lm_forward(x, return_hidden=True,
                                 sensory_context=orch._sensory_context,
                                 audio_context=orch._audio_context)
    if isinstance(out, dict):
        logits = out['logits']
        hidden = out.get('hidden_states', None)
    else:
        logits = out[0] if isinstance(out, tuple) else out
        hidden = out[1] if isinstance(out, tuple) and len(out) > 1 else None
    stage_times['模型前向'] = stage_times.get('模型前向', 0) + (time.perf_counter() - t0)

    # ── 阶段5: LM 损失 ──
    t0 = time.perf_counter()
    import torch.nn.functional as F
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), target.view(-1))
    stage_times['LM损失'] = stage_times.get('LM损失', 0) + (time.perf_counter() - t0)

    # ── 阶段6: 反向+优化器 ──
    t0 = time.perf_counter()
    loss.backward()
    orch.optimizer.step()
    orch.optimizer.zero_grad()
    stage_times['反向+优化器'] = stage_times.get('反向+优化器', 0) + (time.perf_counter() - t0)

    # ── 阶段7: Hilbert 演化 ──
    t0 = time.perf_counter()
    if orch.H is not None:
        orch.H.evolve(0.1)
        psi = orch.H._state_vec.copy()
        probs = np.abs(psi) ** 2
        sp = float(probs[0])
        if sp > 0.5:
            psi[0] = psi[0] * 0.85 + 0j
            nrm = np.linalg.norm(psi)
            if nrm > 1e-12:
                orch.H._state_vec = psi / nrm
        nrm = np.linalg.norm(orch.H._state_vec)
        if nrm > 1e-12:
            orch.H._state_vec /= nrm
    stage_times['Hilbert演化'] = stage_times.get('Hilbert演化', 0) + (time.perf_counter() - t0)

    # ── 阶段8: 认知矩阵更新 ──
    t0 = time.perf_counter()
    try:
        if hasattr(orch, 'cognitive_matrix') and orch.cognitive_matrix is not None and hidden is not None:
            feat = hidden.mean(dim=1).detach().cpu().numpy().flatten()
            orch.cognitive_matrix.update(text_feat=feat[:64])
            orch.cognitive_matrix.propagate_wave(steps=1)
    except Exception as e:
        _logger.debug("timed_train_step 操作失败: %s", e)
    stage_times['认知矩阵'] = stage_times.get('认知矩阵', 0) + (time.perf_counter() - t0)

    # ── 阶段9: 扩展模块前向 ──
    t0 = time.perf_counter()
    ext_modules = getattr(orch, '_extension_modules', {})
    for name, mod in ext_modules.items():
        try:
            if isinstance(mod, torch.nn.Module) and hasattr(mod, 'forward'):
                if hidden is not None:
                    mod(hidden if hidden.dim() == 3 else hidden.unsqueeze(0))
        except Exception as e:
            _logger.debug("timed_train_step 操作失败: %s", e)
    stage_times['扩展模块'] = stage_times.get('扩展模块', 0) + (time.perf_counter() - t0)

    total = time.perf_counter() - t_total
    stage_times['总计'] = stage_times.get('总计', 0) + total

    return {"loss": float(loss.item()), "total_ms": total * 1000}

# 运行测试
print("=== 编排层精细剖析（3步平均） ===")
print()
n_runs = 3
for i in range(n_runs):
    result = timed_train_step(text)
    print(f"  步骤 {i+1}: {result['total_ms']:.1f} ms")

print()
print("=== 各阶段耗时（3步平均） ===")
total_avg = stage_times['总计'] / n_runs
for stage in ['概念提取', 'Hilbert编码', '传感器采集', '模型前向',
              'LM损失', '反向+优化器', 'Hilbert演化', '认知矩阵', '扩展模块']:
    avg = stage_times[stage] / n_runs * 1000
    pct = stage_times[stage] / stage_times['总计'] * 100
    bar = '█' * int(pct / 2) + '░' * (50 - int(pct / 2))
    print(f"  {stage:12s} {bar} {avg:8.1f}ms ({pct:5.1f}%)")
print(f"  {'总计':12s} {'':52s} {total_avg*1000:8.1f}ms")
