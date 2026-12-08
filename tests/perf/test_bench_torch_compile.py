"""
torch.compile 加速测试
"""
import sys, time, logging
sys.path.insert(0, 'src')

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

import torch
import torch.nn.functional as F
import numpy as np

from common.L2_0_tools.perf import optimize_for_cpu
optimize_for_cpu()

print("=== 初始化 ===")
from common.L5_2_services.orchestrators.self.evolving.orchestrator import SelfEvolvingOrchestrator

orch = SelfEvolvingOrchestrator(load_existing=False)
orch.bootstrap()
print(f"参数: {orch.model.architecture_spec['total_params']:,}")
print(f"PyTorch 版本: {torch.__version__}")

def bench(fn, name, batch_size=4, n_steps=8):
    # warmup
    for i in range(3):
        batch = torch.randint(0, 800, (batch_size, 32))
        fn(batch)
    # bench
    times = []
    for i in range(n_steps):
        batch = torch.randint(0, 800, (batch_size, 32))
        t0 = time.perf_counter()
        fn(batch)
        times.append(time.perf_counter() - t0)
    times.sort()
    p50 = times[len(times)//2] * 1000
    mean = np.mean(times) * 1000
    print(f"  {name}: P50={p50:.2f}ms, mean={mean:.2f}ms")
    return p50

def forward_only(batch):
    with torch.no_grad():
        orch.model.lm_forward(batch, return_hidden=True)

def forward_backward(batch):
    out = orch.model.lm_forward(batch, return_hidden=True)
    logits = out['logits'] if isinstance(out, dict) else out[0]
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch.view(-1))
    loss.backward()
    orch.optimizer.step()
    orch.optimizer.zero_grad()

# ── 1. 未编译基线 ──
print()
print("=== 未编译（基线） ===")
t1_fwd = bench(forward_only, "forward_only (未编译)")
t1_fb = bench(forward_backward, "forward+backward (未编译)")

# ── 2. torch.compile ──
print()
print("=== torch.compile 编译 ===")
try:
    compiled_model = torch.compile(orch.model, mode="reduce-overhead", dynamic=False)
    
    def forward_only_compiled(batch):
        with torch.no_grad():
            compiled_model.lm_forward(batch, return_hidden=True)
    
    # 编译需要额外的 warmup 步骤
    print("  编译中（需要几次 warmup）...")
    for i in range(5):
        batch = torch.randint(0, 800, (4, 32))
        try:
            with torch.no_grad():
                compiled_model.lm_forward(batch, return_hidden=True)
        except Exception as e:
            print(f"  编译失败: {e}")
            compiled_model = None
            break
    
    if compiled_model is not None:
        t2_fwd = bench(forward_only_compiled, "forward_only (编译后)")
        
        # forward+backward 编译
        def forward_backward_compiled(batch):
            out = compiled_model.lm_forward(batch, return_hidden=True)
            logits = out['logits'] if isinstance(out, dict) else out[0]
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch.view(-1))
            loss.backward()
            orch.optimizer.step()
            orch.optimizer.zero_grad()
        
        t2_fb = bench(forward_backward_compiled, "forward+backward (编译后)")
        
        print()
        print("=== 加速比 ===")
        print(f"  forward_only:      {t1_fwd/t2_fwd:.2f}x")
        print(f"  forward+backward:  {t1_fb/t2_fb:.2f}x")
        
except Exception as e:
    print(f"  torch.compile 不可用: {e}")
    print("  跳过编译测试")

# ── 3. 测试不同 compile mode ──
print()
print("=== 不同编译模式对比 ===")
for mode in ["default", "reduce-overhead", "max-autotune"]:
    try:
        compiled = torch.compile(orch.model, mode=mode, dynamic=False)
        for i in range(5):
            batch = torch.randint(0, 800, (4, 32))
            with torch.no_grad():
                compiled.lm_forward(batch, return_hidden=True)
        
        def fwd_compiled(batch):
            with torch.no_grad():
                compiled.lm_forward(batch, return_hidden=True)
        
        t = bench(fwd_compiled, f"mode={mode}")
    except Exception as e:
        print(f"  mode={mode}: 不可用 ({e})")
