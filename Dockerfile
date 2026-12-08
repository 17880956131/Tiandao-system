# Dockerfile
# 全脑认知意识人工智能系统模型架构框架 — 生产级Docker部署 (v8.0.0)
#
# 构建: docker build -t tiandao:latest .
# 运行: docker compose up
# 单独: docker run -p 5000:5000 -v ./data:/app/data tiandao:latest
#
# [阶段4 架构-品牌分离]
#   主环境变量: WB_ENV (Whole-Brain 中性名)
#   兼容别名: TIANDAO_ENV (品牌层,代码会自动回退读取)

FROM python:3.10-slim

WORKDIR /app

# ── 系统依赖 ──
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    libgl1-mesa-glx libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Python 依赖 ──
COPY requirements/base.txt requirements/base.txt
COPY pyproject.toml .

RUN pip install --no-cache-dir \
    -r requirements/base.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    && pip install --no-cache-dir \
    opencv-python-headless>=4.5.0 \
    flask>=2.0.0 flask-cors>=3.0.0 \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# ── 源代码 ──
COPY . .

ENV PYTHONPATH="/app/src"
# [阶段4] 中性环境变量优先,兼容旧 TIANDAO_ENV
ENV WB_ENV="production"
ENV TIANDAO_ENV="production"

EXPOSE 5000

# 启动: 环境自愈诊断 → API服务
COPY scripts/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

CMD ["/entrypoint.sh"]
