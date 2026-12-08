import os
import re
import ast
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import logging
_logger = logging.getLogger(__name__)
def is_empty_init_py(filepath):
    """检查__init__.py是否为空或几乎为空"""
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read().strip()
        if not content:
            return True, "空文件"
        lines = [l.strip() for l in content.split('\n') if l.strip() and not l.strip().startswith('#')]
        if len(lines) == 0:
            return True, "只有注释"
        if len(lines) <= 2 and all('__all__' in l or 'import' in l for l in lines):
            return False, f"少量导入 ({len(lines)}行)"
        return False, f"有内容 ({len(lines)}行)"
    except Exception as e:
        return None, f"读取错误: {e}"

def classify_script(filename):
    """分类脚本文件"""
    name = filename.lower()
    
    if name.startswith('_'):
        prefix = "下划线前缀_"
    else:
        prefix = "正常命名"
    
    if any(kw in name for kw in ['test_', '_test', 'test', 'e2e', 'smoke']):
        category = "测试脚本"
    elif any(kw in name for kw in ['fix_', '_fix', 'fix', 'repair', 'migrate', 'restore', 'recovery']):
        category = "修复/迁移脚本"
    elif any(kw in name for kw in ['scan_', '_scan', 'audit', 'check_', '_check', 'analyze', 'diagnose', 'verify', 'validate']):
        category = "审计/检查脚本"
    elif any(kw in name for kw in ['_batch', 'batch', 'round', '_round', 'iterative']):
        category = "批量/迭代修复脚本"
    elif any(kw in name for kw in ['refactor', 'rename', 'reorganize', 'restructure', 'merge', 'split', 'move', 'clean', 'purge', 'delete']):
        category = "重构/清理脚本"
    elif any(kw in name for kw in ['demo', 'example', 'benchmark', 'perf', 'stress']):
        category = "演示/性能测试"
    elif any(kw in name for kw in ['tmp_', '_tmp', 'temp', 'debug', 'quick', 'experiment']):
        category = "临时/调试脚本"
    elif any(kw in name for kw in ['start', 'run', 'boot', 'init', 'install', 'setup']):
        category = "启动/安装脚本"
    elif any(kw in name for kw in ['train', 'learn', 'evolve']):
        category = "训练/学习脚本"
    else:
        category = "其他"
    
    return category, prefix

def get_file_size(filepath):
    """获取文件大小（KB）"""
    try:
        return os.path.getsize(filepath) / 1024
    except Exception as e:
        return 0

def analyze_scripts_directory():
    """分析scripts目录"""
    scripts_dir = PROJECT_ROOT / "scripts"
    archive_dir = scripts_dir / "archive"
    
    results = {
        'scripts_total': 0,
        'scripts_by_category': defaultdict(list),
        'underscore_prefix': [],
        'archive_files': [],
        'text_files': [],
    }
    
    if scripts_dir.exists():
        for f in scripts_dir.iterdir():
            if f.is_file():
                if f.suffix == '.py':
                    results['scripts_total'] += 1
                    category, prefix = classify_script(f.name)
                    results['scripts_by_category'][category].append((f.name, get_file_size(f)))
                    if prefix == "下划线前缀_":
                        results['underscore_prefix'].append((f.name, category, get_file_size(f)))
                elif f.suffix in ['.txt', '.log', '.md']:
                    results['text_files'].append((f.name, get_file_size(f)))
    
    if archive_dir.exists():
        for f in archive_dir.iterdir():
            if f.is_file():
                category, prefix = classify_script(f.name)
                results['archive_files'].append((f.name, category, prefix, get_file_size(f)))
    
    return results

def analyze_tests_directory():
    """分析tests目录"""
    tests_dir = PROJECT_ROOT / "tests"
    
    results = {
        'underscore_files': [],
        'normal_tests': [],
        'test_dirs': [],
    }
    
    if tests_dir.exists():
        for f in tests_dir.iterdir():
            if f.is_file() and f.suffix == '.py':
                if f.name.startswith('_'):
                    category, _ = classify_script(f.name)
                    results['underscore_files'].append((f.name, category, get_file_size(f)))
                else:
                    results['normal_tests'].append((f.name, get_file_size(f)))
            elif f.is_dir():
                results['test_dirs'].append(f.name)
    
    return results

def analyze_examples_directory():
    """分析examples目录"""
    examples_dir = PROJECT_ROOT / "examples"
    
    results = {
        'total_files': 0,
        'top_level_files': [],
        'subdirs': {},
    }
    
    if examples_dir.exists():
        for item in examples_dir.iterdir():
            if item.is_file():
                results['total_files'] += 1
                results['top_level_files'].append((item.name, get_file_size(item)))
            elif item.is_dir():
                sub_files = []
                for root, dirs, files in os.walk(item):
                    for f in files:
                        fp = Path(root) / f
                        sub_files.append((str(fp.relative_to(examples_dir)), fp.stat().st_size / 1024))
                        results['total_files'] += 1
                results['subdirs'][item.name] = sub_files
    
    return results

def analyze_docs_invalid():
    """分析docs/invalid目录"""
    invalid_dir = PROJECT_ROOT / "docs" / "invalid"
    results = []
    
    if invalid_dir.exists():
        for f in invalid_dir.iterdir():
            if f.is_file():
                results.append((f.name, get_file_size(f)))
    
    return results

def analyze_src_inits():
    """分析src目录下的__init__.py"""
    src_dir = PROJECT_ROOT / "src"
    results = {
        'empty_inits': [],
        'non_empty_inits': [],
        'error_inits': [],
    }
    
    if src_dir.exists():
        for root, dirs, files in os.walk(src_dir):
            for f in files:
                if f == '__init__.py':
                    fp = Path(root) / f
                    is_empty, reason = is_empty_init_py(fp)
                    rel_path = str(fp.relative_to(PROJECT_ROOT))
                    if is_empty is True:
                        results['empty_inits'].append((rel_path, reason))
                    elif is_empty is False:
                        results['non_empty_inits'].append((rel_path, reason))
                    else:
                        results['error_inits'].append((rel_path, reason))
    
    return results

def find_unreferenced_modules():
    """查找可能未被引用的模块"""
    src_dir = PROJECT_ROOT / "src"
    all_imports = set()
    all_modules = set()
    
    module_files = []
    
    if src_dir.exists():
        for root, dirs, files in os.walk(src_dir):
            for f in files:
                if f.endswith('.py') and f != '__init__.py':
                    fp = Path(root) / f
                    rel_path = fp.relative_to(src_dir)
                    module_name = str(rel_path.with_suffix('')).replace(os.sep, '.')
                    all_modules.add(module_name)
                    module_files.append((fp, module_name))
                    
                    try:
                        with open(fp, 'r', encoding='utf-8', errors='ignore') as fh:
                            content = fh.read()
                        tree = ast.parse(content)
                        for node in ast.walk(tree):
                            if isinstance(node, ast.Import):
                                for alias in node.names:
                                    all_imports.add(alias.name)
                            elif isinstance(node, ast.ImportFrom):
                                if node.module:
                                    all_imports.add(node.module)
                    except Exception as e:
                        _logger.debug("find_unreferenced_modules 操作失败: %s", e)
    
    unreferenced = []
    for module_name in sorted(all_modules):
        parts = module_name.split('.')
        is_referenced = False
        for i in range(len(parts), 0, -1):
            check_name = '.'.join(parts[:i])
            if check_name in all_imports:
                is_referenced = True
                break
        if not is_referenced:
            unreferenced.append(module_name)
    
    return unreferenced, all_modules

def find_root_temp_files():
    """查找根目录下的临时文件"""
    results = {
        'underscore_py': [],
        'txt_log_files': [],
        'db_files': [],
    }
    
    for f in PROJECT_ROOT.iterdir():
        if f.is_file():
            if f.suffix == '.py' and f.name.startswith('_'):
                category, _ = classify_script(f.name)
                results['underscore_py'].append((f.name, category, get_file_size(f)))
            elif f.suffix in ['.txt', '.log']:
                results['txt_log_files'].append((f.name, get_file_size(f)))
            elif f.suffix == '.db':
                results['db_files'].append((f.name, get_file_size(f)))
    
    return results

def main():
    print("=" * 80)
    print("Tiandao-system 死代码/废弃代码审计报告")
    print("=" * 80)
    print()
    
    print("-" * 80)
    print("1. scripts/ 目录分析")
    print("-" * 80)
    scripts_result = analyze_scripts_directory()
    print(f"\n脚本总数: {scripts_result['scripts_total']}")
    print(f"\n按类别统计:")
    for cat, files in sorted(scripts_result['scripts_by_category'].items(), key=lambda x: -len(x[1])):
        total_size = sum(s for _, s in files)
        print(f"  {cat}: {len(files)}个, 总大小: {total_size:.1f}KB")
    
    print(f"\n下划线前缀脚本 ({len(scripts_result['underscore_prefix'])}个) - 疑似临时/调试脚本:")
    for name, cat, size in sorted(scripts_result['underscore_prefix'])[:30]:
        print(f"  - {name} [{cat}] ({size:.1f}KB)")
    if len(scripts_result['underscore_prefix']) > 30:
        print(f"  ... 还有 {len(scripts_result['underscore_prefix']) - 30} 个")
    
    print(f"\nscripts/ 目录下的文本/日志文件 ({len(scripts_result['text_files'])}个):")
    for name, size in scripts_result['text_files']:
        print(f"  - {name} ({size:.1f}KB)")
    
    print(f"\nscripts/archive/ 归档目录 ({len(scripts_result['archive_files'])}个文件):")
    archive_by_cat = defaultdict(list)
    for name, cat, prefix, size in scripts_result['archive_files']:
        archive_by_cat[cat].append(name)
    for cat, files in sorted(archive_by_cat.items(), key=lambda x: -len(x[1])):
        print(f"  {cat}: {len(files)}个")
    print(f"\n  归档文件列表 (前20个):")
    for name, cat, prefix, size in sorted(scripts_result['archive_files'])[:20]:
        print(f"    - {name} [{cat}]")
    if len(scripts_result['archive_files']) > 20:
        print(f"    ... 还有 {len(scripts_result['archive_files']) - 20} 个")
    
    print()
    print("-" * 80)
    print("2. tests/ 目录分析")
    print("-" * 80)
    tests_result = analyze_tests_directory()
    print(f"\n下划线前缀文件 ({len(tests_result['underscore_files'])}个) - 疑似临时调试文件:")
    for name, cat, size in sorted(tests_result['underscore_files']):
        print(f"  - {name} [{cat}] ({size:.1f}KB)")
    
    print(f"\n正常测试文件: {len(tests_result['normal_tests'])}个")
    print(f"测试子目录: {', '.join(tests_result['test_dirs'])}")
    
    print()
    print("-" * 80)
    print("3. examples/ 目录分析")
    print("-" * 80)
    examples_result = analyze_examples_directory()
    print(f"\n示例文件总数: {examples_result['total_files']}")
    print(f"\n顶层文件 ({len(examples_result['top_level_files'])}个):")
    for name, size in sorted(examples_result['top_level_files'])[:20]:
        print(f"  - {name} ({size:.1f}KB)")
    if len(examples_result['top_level_files']) > 20:
        print(f"  ... 还有 {len(examples_result['top_level_files']) - 20} 个")
    
    print(f"\n子目录:")
    for dirname, files in examples_result['subdirs'].items():
        print(f"  {dirname}/: {len(files)}个文件")
    
    print()
    print("-" * 80)
    print("4. docs/invalid/ 目录分析")
    print("-" * 80)
    invalid_result = analyze_docs_invalid()
    print(f"\ninvalid目录文件 ({len(invalid_result)}个):")
    for name, size in invalid_result:
        print(f"  - {name} ({size:.1f}KB)")
    
    print()
    print("-" * 80)
    print("5. src/ 目录 __init__.py 分析")
    print("-" * 80)
    inits_result = analyze_src_inits()
    print(f"\n空的 __init__.py: {len(inits_result['empty_inits'])}个")
    for path, reason in sorted(inits_result['empty_inits'])[:30]:
        print(f"  - {path} ({reason})")
    if len(inits_result['empty_inits']) > 30:
        print(f"  ... 还有 {len(inits_result['empty_inits']) - 30} 个")
    
    print(f"\n有内容的 __init__.py: {len(inits_result['non_empty_inits'])}个")
    print(f"读取错误的: {len(inits_result['error_inits'])}个")
    
    print()
    print("-" * 80)
    print("6. src/ 目录未被引用模块分析 (基于AST导入扫描)")
    print("-" * 80)
    unreferenced, all_modules = find_unreferenced_modules()
    print(f"\n总模块数: {len(all_modules)}")
    print(f"可能未被引用的模块: {len(unreferenced)}个")
    print("\n注意: 此分析基于静态导入扫描，可能有误报")
    print("(动态导入、配置文件引用等不会被检测到)")
    print(f"\n前30个可能未引用的模块:")
    for mod in sorted(unreferenced)[:30]:
        print(f"  - {mod}")
    if len(unreferenced) > 30:
        print(f"  ... 还有 {len(unreferenced) - 30} 个")
    
    print()
    print("-" * 80)
    print("7. 项目根目录临时文件")
    print("-" * 80)
    root_temp = find_root_temp_files()
    print(f"\n下划线开头的Python文件 ({len(root_temp['underscore_py'])}个):")
    for name, cat, size in sorted(root_temp['underscore_py']):
        print(f"  - {name} [{cat}] ({size:.1f}KB)")
    
    print(f"\n根目录下的txt/log文件 ({len(root_temp['txt_log_files'])}个):")
    for name, size in sorted(root_temp['txt_log_files']):
        print(f"  - {name} ({size:.1f}KB)")
    
    print(f"\n根目录下的.db文件 ({len(root_temp['db_files'])}个):")
    for name, size in sorted(root_temp['db_files']):
        print(f"  - {name} ({size:.1f}KB)")
    
    print()
    print("=" * 80)
    print("审计总结")
    print("=" * 80)
    print(f"""
1. scripts/ 目录:
   - 总脚本数: {scripts_result['scripts_total']}
   - 下划线前缀(疑似临时): {len(scripts_result['underscore_prefix'])}个
   - archive归档: {len(scripts_result['archive_files'])}个

2. tests/ 目录:
   - 下划线前缀(疑似临时): {len(tests_result['underscore_files'])}个

3. examples/ 目录:
   - 总文件数: {examples_result['total_files']}个

4. docs/invalid/: {len(invalid_result)}个文件

5. src/ 空 __init__.py: {len(inits_result['empty_inits'])}个

6. 根目录临时Python文件: {len(root_temp['underscore_py'])}个
""")

if __name__ == '__main__':
    main()
