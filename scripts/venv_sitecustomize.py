"""天道系统 venv 启动钩子模板（低完整性临时目录纠偏）。

本文件是入库真源，不被解释器直接加载。scripts/install_venv_deps.ps1 会把它
复制到 .venv/Lib/site-packages/sitecustomize.py（该路径被 .gitignore 忽略，
重建 venv 后会丢失，故每次安装依赖时自动重新归位）。

背景：项目根目录被显式标记为 Low Mandatory Level（OI/CI 继承，NW 禁止向上
写），venv 进程无法写入中 IL 的标准 %TEMP%（PermissionError 13）。本模块由
解释器在 site 初始化阶段、任何用户代码（含 pytest 早期 capture）之前自动导入，
把临时目录指向项目内 tmp/（根目录白名单合法目录，与项目同 Low IL 可写）。

仅当 cwd 是天道项目根（含 src/common 标志）时生效，避免影响其他项目。
不调用 tempfile.gettempdir()，以免触发 _get_default_tempdir() 的候选探测残留。
"""
import os
import tempfile

try:
    _cwd = os.getcwd()
    if os.path.isdir(os.path.join(_cwd, "src", "common")):
        _local_tmp = os.path.join(_cwd, "tmp")
        os.makedirs(_local_tmp, exist_ok=True)
        os.environ["TEMP"] = _local_tmp
        os.environ["TMP"] = _local_tmp
        tempfile.tempdir = _local_tmp
except Exception:
    # 启动钩子永不抛出，避免阻断解释器初始化
    pass
