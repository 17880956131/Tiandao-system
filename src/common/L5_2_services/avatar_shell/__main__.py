# -*- coding: utf-8 -*-
"""Avatar Shell 启动入口。

用法:
    python -m common.L5_2_services.avatar_shell
    或直接运行本文件
"""
from __future__ import annotations

import os
import sys
import yaml


import logging
_logger = logging.getLogger(__name__)
def _project_root() -> str:
    return os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), *([".."] * 5)))


def _load_config() -> dict:
    """加载 avatar_shell.yaml 配置。"""
    root = _project_root()
    cfg_path = os.path.join(root, "configs", "services", "avatar_shell.yaml")
    if not os.path.exists(cfg_path):
        # 尝试 config_router
        try:
            from common.L2_0_tools.config.config_router import get_config_path
            p = get_config_path("avatar_shell", required=False)
            if p:
                cfg_path = p
        except Exception as e:
            _logger.debug("_load_config 操作失败: %s", e)
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("avatar_shell", {})


def main() -> int:
    # 确保项目根在 sys.path
    root = _project_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    config = _load_config()
    from common.L5_2_services.avatar_shell.avatar_window import AvatarShellWindow

    window = AvatarShellWindow(config, root)
    window.show()
    return window.run()


if __name__ == "__main__":
    sys.exit(main())
