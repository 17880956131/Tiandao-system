# -*- coding: utf-8 -*-
"""离线 ASR 子进程 worker（契约测试配套，非测试用例）。

whisper base 运行期约 1.8GB；放在独立进程中，转录输出 JSON 后进程退出，
内存由 OS 全额回收，避免在 pytest 主进程内 load_model 后 torch 缓存分配器
不归还 RSS 而抬高规则W 峰值。本 worker 不依赖项目 src，仅用 venv 内包。

用法: python _av_pipe_asr_worker.py <wav_path> <out_json>
退出码: 0 成功; 2 工具/模型缺失(调用方应 skip); 1 其他错误。
"""
import json
import sys


def main() -> int:
    if len(sys.argv) != 3:
        return 1
    wav_path, out_json = sys.argv[1], sys.argv[2]
    try:
        import torch
    except Exception as exc:  # 环境缺失
        sys.stderr.write(f"torch unavailable: {exc}\n")
        return 2
    torch.set_default_device("cpu")
    torch.set_num_threads(4)
    try:
        import whisper
    except Exception as exc:
        sys.stderr.write(f"whisper unavailable: {exc}\n")
        return 2
    try:
        model = whisper.load_model("base", device="cpu")
        res = model.transcribe(wav_path, fp16=False,
                               condition_on_previous_text=False)
    except Exception as exc:
        sys.stderr.write(f"asr failed: {exc}\n")
        return 2
    segs = [{"start": float(s["start"]), "end": float(s["end"]),
             "text": str(s["text"]).strip()}
            for s in res["segments"] if str(s["text"]).strip()]
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(segs, f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
