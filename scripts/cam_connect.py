# -*- coding: utf-8 -*-
"""
cam_connect.py — 局域网摄像头抽象连接流程（自检→修复→发现→认证→拉流→截图/录像）
创建: 2026-10-26  Doubao AI 代理（模型版本不可见约束：不编造模型名）
用途: 把"摄像头直连"整条链路抽象为可复用命令，配置驱动（configs/cam_connect.yaml）
范围: 仅家庭局域网（RFC1918），遵循用户网络边界约束

用法:
  python scripts/cam_connect.py probe                 # 全链路自检+探测（最快验证）
  python scripts/cam_connect.py snap  [名称]          # 抓一帧（默认第一个摄像头）
  python scripts/cam_connect.py record [名称] [秒数]  # 录像到 tmp/cam_record_<名称>_<时间>.mp4
  python scripts/cam_connect.py discover              # 并发扫描本网段摄像头（80/554/2020 指纹）
  python scripts/cam_connect.py status                # 只看网络自检状态

依赖: Python 3 标准库 + ffmpeg（自动定位，RTSP 拉流用）
"""
import argparse, base64, hashlib, os, re, socket, subprocess, sys, threading, time, urllib.request, urllib.error

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPT_DIR)
CFG_PATH = os.path.join(PROJ, "configs", "cam_connect.yaml")
OUT_DIR = os.path.join(PROJ, "tmp")

GREEN, RED, YELLOW = "\033[92m", "\033[91m", "\033[93m"
RESET = "\033[0m"

import logging
_logger = logging.getLogger(__name__)
def ok(s):  return f"{GREEN}✅ {s}{RESET}"
def bad(s): return f"{RED}❌ {s}{RESET}"
def warn(s): return f"{YELLOW}⚠ {s}{RESET}"

# ---------- 配置 ----------
def load_config():
    """解析 cam_connect.yaml（无第三方 yaml 依赖，手工解析）"""
    if not os.path.exists(CFG_PATH):
        print(bad(f"配置文件不存在: {CFG_PATH}"))
        sys.exit(2)
    cfg = {"cameras": []}
    cur = None
    for line in open(CFG_PATH, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("cameras:"):
            cur = None
        elif line.startswith("- name:"):
            cur = {"name": line.split(":", 1)[1].strip()}
            cfg["cameras"].append(cur)
        elif cur is not None and ":" in line and not line.startswith("-"):
            k, v = line.split(":", 1)
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                v = [x.strip().strip('"').strip("'") for x in v[1:-1].split(",")]
            else:
                v = v.strip('"').strip("'")
            cur[k.strip()] = v
        elif ":" in line:
            k, v = line.split(":", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg

def find_cam(cfg, name=None):
    cams = cfg["cameras"]
    if not cams:
        print(bad("配置里没有摄像头，请在 configs/cam_connect.yaml 添加"))
        sys.exit(2)
    if name is None:
        return cams[0]
    for c in cams:
        if name in (c.get("name"), c.get("ip")):
            return c
    print(bad(f"未找到摄像头: {name}（可用: {[c.get('name') for c in cams]}）"))
    sys.exit(2)

# ---------- 网络自检 / 修复 ----------
def smart_decode(b):
    """优先 utf-8 严格解码（新版 Windows ipconfig 输出 UTF-8），失败回退 gbk"""
    for enc in ("utf-8", "gbk"):
        try:
            return b.decode(enc)
        except Exception:
            continue
    return b.decode("gbk", errors="replace")

def get_ifconfig():
    out = []
    for args in (["ipconfig"], ["ipconfig", "/all"]):
        try:
            r = subprocess.run(args, capture_output=True, timeout=20)
            out.append(smart_decode(r.stdout))
        except Exception as e:
            _logger.debug("get_ifconfig 操作失败: %s", e)
    return "\n".join(out)

def parse_adapters(text):
    """解析 ipconfig 输出 → [{name, ips:[(ip,mask)]}]（仅含 IPv4 的行）"""
    adapters, cur = [], None
    ip_re = re.compile(r"^\s*(IPv4 Address|Autoconfiguration IPv4 Address|IP Address)\.?\s*[:. ]+\s*([\d.]+)")
    mask_re = re.compile(r"^\s*(Subnet Mask)\.?\s*[:. ]+\s*([\d.]+)")
    media_re = re.compile(r"^\s*Media State\s*[:. ]+\s*(.+)$")
    for line in text.splitlines():
        if line and line[0].isalnum() and "adapter" in line.lower():
            m = re.match(r"^(\S.*?adapter [^:]+):", line)
            cur = {"name": line.strip(), "ips": [], "mask": None, "disconnected": False}
            adapters.append(cur)
            continue
        if cur is None:
            continue
        m = ip_re.search(line)
        if m:
            cur["ips"].append(m.group(2))
        m = mask_re.search(line)
        if m:
            cur["mask"] = m.group(2)
        m = media_re.search(line)
        if m and "disconnected" in m.group(1).lower():
            cur["disconnected"] = True
    return adapters

def in_same_subnet(ip_a, mask_a, ip_b):
    """按掩码判断两 IP 是否同网段"""
    try:
        def mtoi(m): return sum(int(x) << (8 * (3 - i)) for i, x in enumerate(m.split(".")))
        return (mtoi(ip_a) & mtoi(mask_a)) == (mtoi(ip_b) & mtoi(mask_a))
    except Exception:
        return False

def ping(ip, count=2):
    try:
        r = subprocess.run(["ping", "-n", str(count), "-w", "1200", ip],
                           capture_output=True, timeout=10)
        txt = r.stdout.decode("gbk", errors="replace")
        return r.returncode == 0 and "TTL=" in txt
    except Exception:
        return False

def physical_wired_adapters(adapters):
    """筛出物理有线网卡（以太网*），排除手机共享/虚拟/蓝牙/断开"""
    skip = ("remote ndis", "tailscale", "letstap", "蓝牙", "vethernet", "hyper-v",
            "wlan", "本地连接*", "loopback")
    out = []
    for a in adapters:
        low = a["name"].lower()
        if any(s in low for s in skip):
            continue
        if a.get("disconnected"):
            continue
        out.append(a)
    return out

def repair_dhcp(adapters):
    """对物理有线网卡执行 release/renew（实测普通权限可用），返回报告"""
    print(warn("检测到本机不在摄像头网段 / DHCP 地址异常，尝试 release+renew 修复…"))
    reports = []
    for a in physical_wired_adapters(adapters):
        name = re.sub(r"^.*?adapter\s+", "", a["name"].rstrip(":"))
        apipa = any(ip.startswith("169.254.") for ip in a.get("ips", []))
        if not apipa and a.get("ips"):
            continue
        try:
            subprocess.run(["ipconfig", "/release", name], capture_output=True, text=True,
                           encoding="gbk", timeout=15)
            time.sleep(1)
            subprocess.run(["ipconfig", "/renew", name], capture_output=True, text=True,
                           encoding="gbk", timeout=20)
            time.sleep(4)
            reports.append(f"  {name}: 已执行 release+renew")
        except Exception as e:
            reports.append(f"  {name}: 修复失败 {e}")
    return reports

def net_status(target_ip):
    """自适应网络自检：收集→判断→必要时修复→复检。返回 (ok, 报告)"""
    rep = []
    text = get_ifconfig()
    adapters = parse_adapters(text)
    live = [a for a in adapters if a.get("ips") and not a.get("disconnected")]
    rep.append("【本机网卡 IPv4】")
    for a in live:
        rep.append(f"  {a['name']} -> {', '.join(a['ips'])}")
    on_segment = False
    for a in live:
        for ip in a["ips"]:
            if in_same_subnet(ip, a.get("mask", "255.255.255.0"), target_ip):
                on_segment = True
                rep.append(ok(f"本机 {ip} 与摄像头 {target_ip} 同网段"))
    if not on_segment:
        rep.append(warn("本机 IP 与摄像头不同网段（依赖路由器跨段路由）"))
    if ping(target_ip):
        rep.append(ok(f"ping {target_ip} 可达"))
        return True, rep
    rep.append(bad(f"ping {target_ip} 失败"))
    rep += repair_dhcp(adapters)
    # 复检
    if ping(target_ip):
        rep.append(ok(f"修复后 ping {target_ip} 可达"))
        return True, rep
    rep.append(bad("修复后仍不可达——需人工：①网线是否插好 ②路由器是否在网 ③摄像头是否通电"))
    return False, rep

# ---------- 摄像头探测 ----------
def tcp_open(ip, port, timeout=0.8):
    try:
        s = socket.create_connection((ip, port), timeout=timeout)
        s.close()
        return True
    except Exception:
        return False

def probe_ports(ip, ports=None):
    ports = ports or [(80, "Web管理"), (443, "HTTPS"), (554, "RTSP"), (2020, "TP-LINK私有"),
                      (8899, "ONVIF"), (8000, "扩展"), (8080, "HTTP-alt"), (5000, "UPnP")]
    res = []
    for p, n in ports:
        if tcp_open(ip, p):
            res.append((p, n))
    return res

def onvif_auth(ip, user, pwd):
    """ONVIF WSSE PasswordDigest 认证验证，返回 (ok, 响应片段)"""
    nonce = os.urandom(16)
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + pwd.encode()).digest()).decode()
    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
<s:Header><Security xmlns:wsu="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd" xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd">
<UsernameToken><Username>{user}</Username><Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</Password><Nonce>{base64.b64encode(nonce).decode()}</Nonce><Created wsu:Id="Timestamp-1">{created}</Created></UsernameToken></Security></s:Header>
<s:Body><GetSystemDateAndTime xmlns="http://www.onvif.org/ver10/device/wsdl"/></s:Body></s:Envelope>'''
    req = urllib.request.Request(f"http://{ip}/onvif/device_service", data=xml.encode(), headers={
        "Content-Type": 'application/soap+xml; charset=utf-8'})
    try:
        with urllib.request.urlopen(req, timeout=6) as r:
            body = r.read().decode("utf-8", "replace")
            return "GetSystemDateAndTimeResponse" in body, body[:200]
    except Exception as e:
        return False, str(e)

def rtsp_describe(ip, user, pwd, path, port=554, timeout=5):
    """RTSP DESCRIBE 带 Basic 认证，返回 (状态行, 是否含 m=video)"""
    try:
        s = socket.create_connection((ip, port), timeout=timeout)
        auth = "Basic " + base64.b64encode(f"{user}:{pwd}".encode()).decode()
        req = f"DESCRIBE rtsp://{ip}:{port}{path} RTSP/1.0\r\nCSeq: 2\r\nAuthorization: {auth}\r\nUser-Agent: cam-connect\r\n\r\n"
        s.sendall(req.encode())
        time.sleep(0.5)
        try:
            data = s.recv(4096).decode("utf-8", "replace")
        except Exception:
            data = ""
        s.close()
        first = data.split("\r\n")[0] if data else "(无响应)"
        return first, "m=video" in data
    except Exception as e:
        return f"连接失败: {e}", False

def find_ffmpeg():
    import shutil
    env_bin = os.environ.get("FFMPEG_BIN")
    if env_bin and os.path.exists(env_bin):
        return env_bin
    p = shutil.which("ffmpeg")
    if p:
        return p
    candidates = []
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        candidates.append(os.path.join(program_files, "ffmpeg", "bin", "ffmpeg.exe"))
    system_drive = os.environ.get("SystemDrive", "")
    if system_drive:
        candidates.append(os.path.join(system_drive, "ffmpeg", "bin", "ffmpeg.exe"))
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

# ---------- 发现（并发扫描） ----------
def discover():
    """扫描本机所在网段的摄像头特征端口"""
    text = get_ifconfig()
    adapters = parse_adapters(text)
    targets = set()
    for a in adapters:
        for ip in a.get("ips", []):
            if ip.startswith("169.254.") or ip.startswith("127."):
                continue
            m = re.match(r"^(\d+\.\d+\.\d+)\.", ip)
            if m:
                targets.add(m.group(1))
    found = []
    print(warn(f"扫描网段: {targets}（端口 80/554/2020，并发）"))
    for prefix in targets:
        hits = []
        def probe(host):
            hits.append(host) if tcp_open(host, 554, 0.5) or (tcp_open(host, 2020, 0.5) and tcp_open(host, 80, 0.5)) else None
        ts = [threading.Thread(target=probe, args=(f"{prefix}.{i}",)) for i in range(1, 255)]
        for t in ts: t.start()
        for t in ts: t.join()
        for host in sorted(hits, key=lambda h: int(h.split(".")[-1])):
            found.append(host)
    if not found:
        print(warn("未发现摄像头特征主机"))
    for host in found:
        print(ok(f"发现: {host}"))
    return found

# ---------- 命令 ----------
def cmd_probe(cfg, name=None):
    cam = find_cam(cfg, name)
    ip, user, pwd = cam["ip"], cam.get("username", "admin"), cam.get("password", "")
    print(f"\n===== 摄像头 [{cam.get('name')}] {ip} 全链路自检 =====")
    reachable, rep = net_status(ip)
    for r in rep:
        print("  " + r)
    if not reachable:
        print(bad("网络不可达，后续探测跳过"))
        return 1
    print("\n【端口探测】")
    ports = probe_ports(ip)
    for p, n in ports:
        print(ok(f"  {p:<5} {n}"))
    if not ports:
        print(bad("无任何端口开放"))
        return 1
    print("\n【ONVIF 认证】")
    aok, abody = onvif_auth(ip, user, pwd)
    print(ok(f"  认证{'通过' if aok else '失败'}: admin@{ip}") if aok else bad(f"  认证失败: {abody[:120]}"))
    print("\n【RTSP 流探测】")
    paths = cam.get("rtsp_paths", ["/stream1", "/stream2"]).split(",") if isinstance(cam.get("rtsp_paths"), str) else cam.get("rtsp_paths", ["/stream1", "/stream2"])
    found = []
    for p in paths:
        p = p.strip()
        st, has_v = rtsp_describe(ip, user, pwd, p)
        flag = ok(f"含视频流") if has_v else warn("无 m=video")
        print(f"  {p:<28} {st}  {flag}")
        if has_v:
            found.append(p)
    print("\n===== 结论 =====")
    if found:
        for p in found:
            print(ok(f"可用流: rtsp://{user}:****@{ip}:554{p}"))
        print(warn(f"抓帧测试: python scripts/cam_connect.py snap {cam.get('name')}"))
    return 0

def cmd_snap(cfg, name=None):
    cam = find_cam(cfg, name)
    ip, user, pwd = cam["ip"], cam.get("username", "admin"), cam.get("password", "")
    path = (cam.get("main_path") or "/stream1").strip()
    ff = find_ffmpeg()
    if not ff:
        print(bad("ffmpeg 未找到，无法抓帧"))
        return 1
    out = os.path.join(OUT_DIR, f"cam_snap_{cam['name']}.jpg")
    cmd = [ff, "-y", "-loglevel", "error", "-rtsp_transport", "tcp",
           "-i", f"rtsp://{user}:{pwd}@{ip}:554{path}", "-frames:v", "1", "-f", "image2", out]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        print(ok(f"抓帧成功: {out}（{os.path.getsize(out)} bytes, 流 {path}）"))
        return 0
    print(bad(f"抓帧失败: {r.stderr.strip()[-200:]}"))
    return 1

def cmd_record(cfg, name=None, seconds=10):
    cam = find_cam(cfg, name)
    ip, user, pwd = cam["ip"], cam.get("username", "admin"), cam.get("password", "")
    path = (cam.get("main_path") or "/stream1").strip()
    ff = find_ffmpeg()
    if not ff:
        print(bad("ffmpeg 未找到，无法录像"))
        return 1
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(OUT_DIR, f"cam_record_{cam['name']}_{ts}.mp4")
    cmd = [ff, "-y", "-loglevel", "error", "-rtsp_transport", "tcp",
           "-i", f"rtsp://{user}:{pwd}@{ip}:554{path}", "-t", str(seconds), "-c", "copy", out]
    print(warn(f"录像 {seconds}s → {out}…"))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 30)
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        print(ok(f"录像完成: {out}（{os.path.getsize(out)} bytes）"))
        return 0
    print(bad(f"录像失败: {r.stderr.strip()[-200:]}"))
    return 1

def cmd_watch(cfg, name=None, frames=0, interval=0.0, save_viz=False):
    """流式眼睛：调 .venv python 跑 cam_eye.py（torch 依赖在项目 venv）"""
    venv_py = os.path.join(PROJ, ".venv", "Scripts", "python.exe")
    eye = os.path.join(SCRIPT_DIR, "cam_eye.py")
    if not os.path.exists(venv_py):
        print(bad(f"未找到项目 venv: {venv_py}"))
        return 1
    argv = [venv_py, eye]
    if name:
        argv += ["--name", str(name)]
    if frames:
        argv += ["--frames", str(frames)]
    if interval:
        argv += ["--interval", str(interval)]
    if save_viz:
        argv += ["--save-viz"]
    print(warn("启动流式眼睛: " + " ".join(argv)))
    return subprocess.run(argv).returncode

def main():
    ap = argparse.ArgumentParser(description="局域网摄像头抽象连接流程")
    ap.add_argument("cmd", nargs="?", default="probe", help="probe|snap|record|discover|status|watch")
    ap.add_argument("name", nargs="?", default=None, help="摄像头名称或 IP（默认第一个）")
    ap.add_argument("seconds", nargs="?", type=int, default=10, help="录像秒数")
    ap.add_argument("--frames", type=int, default=0, help="watch: 运行帧数, 0=无限")
    ap.add_argument("--interval", type=float, default=0.0, help="watch: 帧间隔秒")
    ap.add_argument("--save-viz", action="store_true", help="watch: 保存标注图")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if a.cmd == "discover":
        discover(); return
    cfg = load_config()
    if a.cmd == "probe":   sys.exit(cmd_probe(cfg, a.name))
    if a.cmd == "snap":    sys.exit(cmd_snap(cfg, a.name))
    if a.cmd == "record":  sys.exit(cmd_record(cfg, a.name, a.seconds))
    if a.cmd == "watch":   sys.exit(cmd_watch(cfg, a.name, a.frames, a.interval, a.save_viz))
    if a.cmd == "status":
        cam = find_cam(cfg, a.name)
        reachable, rep = net_status(cam["ip"])
        for r in rep: print(r)
        sys.exit(0 if reachable else 1)
    ap.print_help()

if __name__ == "__main__":
    main()
