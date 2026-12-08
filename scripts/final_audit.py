import os, torch

paths = [
    ('pretrained_core.pt', 'data/weights/current/pretrained_core.pt'),
    ('core_model.pt', 'data/weights/current/tiandao_core_model.pt'),
    ('mcts_history', 'data/lse/mcts_history.json'),
    ('meta_predictor', 'data/lse/meta_predictor.npz'),
    ('vocab', 'data/vocab/unified_vocab.json'),
]

print("=" * 60)
print("  Final Audit after Proper Init + Training + Shutdown")
print("=" * 60)
print()

for label, path in paths:
    ok = os.path.exists(path)
    sz = os.path.getsize(path) if ok else 0
    print(f"  [{label}] {path}")
    print(f"    exists={ok}  size={sz/1024:.0f}KB")

    if ok and path.endswith('.pt'):
        d = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(d, dict):
            ep = d.get('epoch', '?')
            hl = len(d.get('history', []))
            bv = d.get('best_val_loss', '?')
            print(f"    epoch={ep}  history_epochs={hl}  best_val_loss={bv}")
            hist = d.get('history', [])
            if hist:
                for e in hist[-2:]:
                    print(f"      ep={getattr(e,'epoch','?')} train={getattr(e,'train_loss','?'):.3f} val={getattr(e,'val_loss','?'):.3f} acc={getattr(e,'val_accuracy','?'):.1%}")
            step = d.get('step', 0)
            if step:
                print(f"    step={step}")
    elif ok and path.endswith('.json'):
        import json
        with open(path, 'r') as f:
            data = json.load(f)
        if isinstance(data, list):
            print(f"    entries={len(data)}")
        elif isinstance(data, dict):
            keys = list(data.keys())[:6]
            print(f"    keys={keys}")
            if 'tokens' in data:
                tokens = data['tokens']
                if isinstance(tokens, dict):
                    print(f"    tokens_count={len(tokens)}")
            if 'built' in data:
                print(f"    built={data['built']}")
            if 'next_id' in data:
                print(f"    next_id={data['next_id']}")
    elif ok:
        import numpy as np
        d = np.load(path)
        for k in d.files:
            arr = d[k]
            print(f"    {k}: shape={arr.shape} mean={float(arr.mean()):.4f}")

print()
print("=" * 60)
print("  Audit Complete")
print("=" * 60)
