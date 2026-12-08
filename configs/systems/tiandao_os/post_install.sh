#!/bin/bash
# 天道 OS — 超轻量后安装
set -e

echo "=== 天道 OS 最小化安装 ==="

# 核心 Python 依赖 (安装失败不中断)
pip3 install --break-system-packages \
    pyautogui psutil pystray pyperclip \
    requests flask 2>/dev/null || true

# 可选: GPU/ML (体积大户, 按需开启)
# pip3 install --break-system-packages torch --index-url https://download.pytorch.org/whl/cpu

# 源码已在 /opt/tiandao_src/{src,scripts,configs}
mkdir -p /opt/tiandao
cp -r /opt/tiandao_src/src /opt/tiandao/
cp -r /opt/tiandao_src/scripts /opt/tiandao/
cp -r /opt/tiandao_src/configs /opt/tiandao/
mkdir -p /opt/tiandao/data

# init 入口
cp /opt/tiandao/scripts/tiandao_boot.py /sbin/tiandao_boot
chmod +x /sbin/tiandao_boot

# systemd 服务
cat > /etc/systemd/system/tiandao.service << 'EOF'
[Unit]
Description=Tiandao AI
After=network.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 /sbin/tiandao_boot
Restart=on-failure
RestartSec=5
Environment=PYTHONPATH=/opt/tiandao/src

[Install]
WantedBy=multi-user.target
EOF
systemctl enable tiandao.service

# autologin
mkdir -p /etc/systemd/system/getty@tty1.service.d
cat > /etc/systemd/system/getty@tty1.service.d/override.conf << 'EOF'
[Service]
ExecStart=
ExecStart=-/sbin/agetty --autologin root --noclear %I $TERM
EOF

passwd -d root

echo "  Tiandao OS v1.0 minimal 安装完成"
echo "  VNC :5900 | API :7860 | SSH :22"
