import os
import sys
sys.path.insert(0, os.path.abspath('../src'))

project = 'Tiandao (天道系统)'
copyright = '2026, Tiandao Team'
author = 'Tiandao Team'

release = '8.4.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.githubpages',
    'sphinx.ext.intersphinx',
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_title = 'Tiandao 天道系统 API'

autodoc_default_options = {
    'members': True,
    'undoc-members': False,
    'show-inheritance': True,
    'special-members': '__init__',
}

autodoc_mock_imports = [
    'torch', 'numpy', 'psutil', 'pandas', 'scipy', 'sklearn',
    'cv2', 'PIL', 'matplotlib', 'networkx', 'flask', 'yaml',
    'tqdm', 'requests', 'cryptography', 'snntorch', 'numba',
    'onnxruntime', 'jax', 'gym', 'stable_baselines3', 'mlflow',
    'aiohttp', 'dataclasses_json', 'safetensors', 'intel_extension_for_pytorch',
]

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
}

todo_include_todos = True

language = 'zh_CN'
