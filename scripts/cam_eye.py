# -*- coding: utf-8 -*-
"""
cam_eye.py — 流式视觉眼睛（摄像头 → 全脑视觉区域特征 + YOLO 真实检测）
创建: 2026-10-26  Doubao AI 代理 | 由 scripts/cam_connect.py watch 调用（也支持直接运行）
数据真实性：输入为真实 RTSP 帧；编码=全脑 step_20 权重真实输出；检测=YOLOv8n 真实权重；
            未训练组件(理解头)不冒充语义。第三方权重当数据用（规则）。
用法:
  python scripts/cam_eye.py [--name 客厅] [--frames 0(无限)] [--interval 0] [--save-viz] [--device auto]
输出: 每帧一行 JSON → tmp/cam_eye_<时间戳>.jsonl；--save-viz 存标注图 tmp/cam_eye_viz_<序号>.jpg
"""
import argparse, json, os, subprocess, sys, time, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import cam_connect as cc  # 复用配置解析/摄像头定位/ffmpeg 定位

CKPT = os.path.join(ROOT, "data", "checkpoints", "whole_brain_joint", "step_20", "component_01_vision_region.pt")
YOLO_W = os.path.join(ROOT, "data", "models", "yolo", "weights", "yolov8n.pt")
FRAME = os.path.join(ROOT, "tmp", "cam_eye_frame.jpg")


def pick_device(pref="auto"):
    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            return "xpu"
        return "cpu"
    return pref


def load_encoder(dev):
    from common.L4_1_models.sensory.vision_encoder import VisionEncoderL425
    enc = VisionEncoderL425(model_type="lightweight", device=dev, enable_decoder=True, image_size=64)
    ckpt = torch.load(CKPT, map_location=dev, weights_only=True)
    missing, unexpected = enc.load_state_dict(ckpt, strict=False)
    enc.eval()
    return enc, missing, unexpected


def load_yolo(dev):
    from ultralytics import YOLO
    try:
        return YOLO(YOLO_W), dev
    except Exception:
        return YOLO(YOLO_W), "cpu"


def encode_feat(enc, frame_path):
    from PIL import Image
    img = Image.open(frame_path).convert("RGB").resize((64, 64), Image.LANCZOS)
    arr = np.asarray(img).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        f = enc.encode_flat(t.reshape(1, -1))[0].numpy()
    return f


def grab_frame(ff, url, timeout=50):
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-rtsp_transport", "tcp",
                        "-i", url, "-frames:v", "1", "-f", "image2", FRAME],
                       capture_output=True, timeout=timeout)
    return os.path.exists(FRAME) and os.path.getsize(FRAME) > 1000


def run_eye(cfg, name, frames, interval, save_viz, device_pref):
    cam = cc.find_cam(cfg, name)
    ip, user, pwd = cam["ip"], cam.get("username", "admin"), cam.get("password", "")
    path = (cam.get("main_path") or "/stream1").strip()
    url = f"rtsp://{user}:{pwd}@{ip}:554{path}"
    ff = cc.find_ffmpeg()
    if not ff:
        print(cc.bad("ffmpeg 未找到"))
        return 1

    print(f"== 流式眼睛: {cam['name']} {url} ==")
    dev = pick_device(device_pref)
    print(f"   设备: {dev}")

    enc, missing, unexpected = load_encoder(dev)
    print(f"   视觉区域 step_20 加载 (跳过 {len(missing)} 键, 扩展键 {len(unexpected)} 未用)")
    yolo, ydev = load_yolo(dev)
    print(f"   YOLOv8n 加载 ({ydev})")

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(ROOT, "tmp", f"cam_eye_{ts}.jsonl")
    log = open(log_path, "w", encoding="utf-8")
    print(f"   日志: {log_path}")

    n, ok_n, start = 0, 0, time.time()
    try:
        while frames == 0 or n < frames:
            n += 1
            t0 = time.time()
            if not grab_frame(ff, url):
                print(f"   [{n}] 抓帧失败")
                continue
            feat = encode_feat(enc, FRAME)
            det = yolo.predict(FRAME, imgsz=640, conf=0.35, verbose=False, device=ydev)[0]
            items = [{"label": det.names[int(b.cls.item())],
                      "conf": round(float(b.conf.item()), 3),
                      "xywh": [round(float(x), 1) for x in b.xywh[0].tolist()]}
                     for b in det.boxes] if det.boxes is not None else []
            row = {
                "frame": n,
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
                "feat_l2": round(float(np.linalg.norm(feat)), 3),
                "feat_std": round(float(feat.std()), 3),
                "detections": items,
            }
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            ok_n += 1
            dt = time.time() - t0
            labels = "+".join(f"{x['label']}({x['conf']:.2f})" for x in items) or "-"
            print(f"   [{n}] {row['time']} l2={row['feat_l2']} std={row['feat_std']} 检测:{labels} ({dt:.1f}s/帧)")
            if save_viz and det.boxes is not None and len(det.boxes) > 0:
                viz = det.plot()
                viz_path = os.path.join(ROOT, "tmp", f"cam_eye_viz_{n:03d}.jpg")
                from PIL import Image as PILImage
                PILImage.fromarray(viz[:, :, ::-1]).save(viz_path)
                print(f"      标注图: {viz_path}")
            if interval > 0:
                time.sleep(interval)
    except KeyboardInterrupt:
        print("\n  (Ctrl+C 停止)")
    log.close()

    el = time.time() - start
    print(f"\n== 结束: {ok_n}/{n} 帧成功, 用时 {el:.1f}s, 平均 {el/max(ok_n,1):.1f}s/帧")
    return 0


def main():
    ap = argparse.ArgumentParser(description="流式视觉眼睛")
    ap.add_argument("--name", default=None, help="摄像头名称/IP（默认第一个）")
    ap.add_argument("--frames", type=int, default=0, help="运行帧数, 0=无限")
    ap.add_argument("--interval", type=float, default=0.0, help="帧间隔秒")
    ap.add_argument("--save-viz", action="store_true", help="保存标注图")
    ap.add_argument("--device", default="auto", help="auto/cpu/xpu/cuda")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "tmp"), exist_ok=True)
    cfg = cc.load_config()
    sys.exit(run_eye(cfg, a.name, a.frames, a.interval, a.save_viz, a.device))


if __name__ == "__main__":
    main()
