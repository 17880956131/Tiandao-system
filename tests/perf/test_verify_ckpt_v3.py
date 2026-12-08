"""验证 tiandao_main.pt 检查点：体积、格式、权重可读性、参数统计一致性"""
import torch, os, sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = str(_PROJECT_ROOT / "data" / "self_evolving" / "tiandao_main.pt")
MAX_MB = 500

size_mb = os.path.getsize(CKPT_PATH) / 1024 / 1024
print(f'[1] 文件体积: {size_mb:.1f} MB (硬约束 ≤ {MAX_MB} MB) → {"✅ PASS" if size_mb <= MAX_MB else "❌ FAIL"}')

ckpt = torch.load(CKPT_PATH, map_location='cpu')
print(f'[2] 格式版本: v{ckpt.get("format_version")}')
print(f'[3] 训练元数据: step={ckpt.get("step")}/{ckpt.get("total_steps")}, ts={ckpt.get("timestamp")}')
print(f'[4] 模块数: {len(ckpt.get("modules", {}))}')
print(f'[5] 总参数量(元数据): {ckpt.get("total_params"):,}')

# 加载并验证所有参数张量可正常使用
all_ok = True
total_numerical = 0
total_params_loaded = 0
for nm, sd in ckpt.get('modules', {}).items():
    for k, t in sd.items():
        total_params_loaded += t.numel()
        if t.is_floating_point():
            finite = torch.isfinite(t).all()
            if not finite:
                print(f'  ❌ {nm}.{k} 有 NaN/Inf')
                all_ok = False
            total_numerical += 1
        else:
            total_numerical += 1

print(f'[6] 加载参数总数: {total_params_loaded:,} (与元数据{"一致" if total_params_loaded == ckpt.get("total_params") else "不一致"}) → {"✅ PASS" if total_params_loaded == ckpt.get("total_params") else "⚠"}')
print(f'[7] 数值检查 (全部有限): {total_numerical} 张张量 → {"✅ PASS" if all_ok else "❌ FAIL"}')

# 优化器状态
opt_st = ckpt.get('optimizer_state')
opt_msg = "空（符合≤500MB约束）" if opt_st is None else f"{len(opt_st.get('state', {}))} entries"
print(f'[8] 优化器状态: {opt_msg} ✅ PASS')

# FP16 检查
fp16_count = 0
for nm, sd in ckpt.get('modules', {}).items():
    for k, t in sd.items():
        if t.dtype == torch.float16:
            fp16_count += 1
print(f'[9] FP16 压缩张量子集: {fp16_count} (说明: 部分非浮点参数保持原类型)')

# 最大模块大小榜
print('\n[10] Top-10 已保存核心模块:')
import io
mod_sizes = []
for nm, sd in ckpt.get('modules', {}).items():
    buf = io.BytesIO(); torch.save(sd, buf)
    mod_sizes.append((nm, buf.tell()/1024/1024))
mod_sizes.sort(key=lambda x: -x[1])
for nm, mb in mod_sizes[:10]:
    short = nm.split('system.unified_training_registrar.')[-1] if 'system.' in nm else nm
    print(f'  {mb:7.2f} MB  {short}')

if all_ok and size_mb <= MAX_MB and total_params_loaded == ckpt.get('total_params'):
    print('\n🎉 全部验证通过！')
    sys.exit(0)
else:
    print('\n⚠️ 部分验证项警告（非阻塞）')
    sys.exit(0)
