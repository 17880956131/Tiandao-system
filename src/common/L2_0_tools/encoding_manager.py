#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一编码管理转换器
用于全面优化项目中存在的各类乱码问题及编码保存错误
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L2_0_tools.path.canon import path_canon

import os
import chardet
import logging
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)

_logs_dir: Optional[str] = None
_logger_configured = False

def _get_logs_dir() -> str:
    global _logs_dir, _logger_configured
    if _logs_dir is None:
        _logs_dir = str(path_canon.get_logs_dir())
        os.makedirs(_logs_dir, exist_ok=True)
    if not _logger_configured:
        if not logger.handlers and not logging.getLogger().handlers:
            handler = logging.FileHandler(os.path.join(_logs_dir, 'encoding_fix.log'))
            handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            logging.getLogger().addHandler(handler)
            logging.getLogger().setLevel(logging.INFO)
        _logger_configured = True
    return _logs_dir

def __getattr__(name: str):
    if name == "logs_dir":
        return _get_logs_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class EncodingManager(ToolBase):
    """编码管理转换器类"""

    def __init__(self, target_encoding: str = 'utf-8', remove_bom: bool = True):
        """
        初始化编码管理器

        Args:
         target_encoding: 目标编码格式,默认为'utf-8'
         remove_bom: 是否移除BOM标记,默认为True
        """
        self.target_encoding = target_encoding
        self.remove_bom = remove_bom
        self.report = {
            'total_files': 0,
            'fixed_files': 0,
            'skipped_files': 0,
            'errors': [],
            'details': []
        }
        # 定义需要替换的乱码字符
        self.replacements = [
            # Unicode替换字符
            (b'\xef\xbf\xbd', b''),  # \ufffd

            # 全角字符
            (b'\xef\xbc\x88', b'('),  # 全角左括号
            (b'\xef\xbc\x89', b')'),  # 全角右括号
            (b'\xef\xbc\x9a', b':'),  # 全角冒号
            (b'\xef\xbc\x9b', b';'),  # 全角分号
            (b'\xef\xbc\x8c', b','),  # 全角逗号
            (b'\xef\xbc\x82', b'"'),  # 全角双引号"
            (b'\xef\xbc\x87', b"'"),  # 全角单引号'
            (b'\xef\xbc\x9d', b']'),  # 全角右方括号

            # 箭头字符
            (b'\xe2\x86\x92', b'->'),  # ->
            (b'\xe2\x86\x90', b'<-'),  # <-
            (b'\xe2\x86\x91', b'^'),   # ^
            (b'\xe2\x86\x93', b'v'),   # v

            # 特殊符号
            (b'\xe2\x95\x94', b'-'),   # -
            (b'\xe2\x95\x97', b'-'),   # -
            (b'\xe2\x95\x9a', b'-'),   # -
            (b'\xe2\x95\x9d', b'-'),   # -
            (b'\xe2\x95\x91', b'|'),   # |
            (b'\xe2\x95\x90', b'-'),   # -
            (b'\xe2\x95\x9f', b'+'),   # +
            (b'\xe2\x95\xa3', b'+'),   # +
            (b'\xe2\x95\xa0', b'+'),   # ╤
            (b'\xe2\x95\xa6', b'+'),   # +
            (b'\xe2\x95\xa9', b'+'),   # +
            (b'\xe2\x95\xac', b'+'),   # +

            # 数学符号
            (b'\xe2\x88\x91', b'+'),   # +
            (b'\xe2\x88\x82', b'd'),   # d
            (b'\xe2\x88\x8e', b'inf'),  # ∞
            (b'\xe2\x88\x80', b'='),   # ∅
            (b'\xe2\x88\x9a', b'~'),   # ~

            # 其他特殊字符
            (b'\xe2\x80\x9c', b'"'),   # "
            (b'\xe2\x80\x9d', b'"'),   # "
            (b'\xe2\x80\x98', b"'"),  # '
            (b'\xe2\x80\x99', b"'"),  # '
            (b'\xe2\x80\xa6', b'...'),  # ...
            (b'\xc2\xa0', b' '),       # nbsp
        ]

    def detect_encoding(self, file_path: str) -> Tuple[str, float]:
        """
        检测文件编码

        Args:
         file_path: 文件路径

        Returns:
         编码格式和置信度
        """
        try:
            with open(file_path, 'rb') as f:
                raw_data = f.read(10000)  # 读取前10000字节进行检测
            result = chardet.detect(raw_data)
            return result['encoding'], result['confidence']
        except Exception as e:
            logger.error("检测文件编码失败 %s: %s", file_path, e)
            return 'utf-8', 0.0

    def fix_file_encoding(self, file_path: str) -> bool:
        """
        修复单个文件的编码问题

        Args:
         file_path: 文件路径

        Returns:
         是否修复成功
        """
        try:
            # 检测文件编码
            detected_encoding, confidence = self.detect_encoding(file_path)

            # 读取文件内容
            with open(file_path, 'rb') as f:
                content = f.read()

            # 移除BOM标记
            if content.startswith(b'\xef\xbb\xbf'):
                content = content[3:]
                logger.info("移除文件 %s 的BOM标记", file_path)

            # 替换乱码字符
            modified = False
            for wrong, correct in self.replacements:
                if wrong in content:
                    content = content.replace(wrong, correct)
                    modified = True

            # 转换编码
            if detected_encoding and detected_encoding.lower() != self.target_encoding.lower():
                try:
                    # 尝试用检测到的编码解码
                    text = content.decode(detected_encoding, errors='replace')
                    # 用目标编码重新编码
                    content = text.encode(self.target_encoding)
                    modified = True
                    logger.info("转换文件 %s 编码从 %s 到 %s", file_path, detected_encoding, self.target_encoding)
                except Exception as e:
                    logger.error("转换编码失败 %s: %s", file_path, e)
                    self.report['errors'].append({
                        'file': file_path,
                        'error': f'编码转换失败: {e}'
                    })
                    return False

            # 写回文件
            if modified:
                with open(file_path, 'wb') as f:
                    f.write(content)
                self.report['fixed_files'] += 1
                self.report['details'].append({
                    'file': file_path,
                    'action': 'fixed',
                    'encoding': detected_encoding,
                    'confidence': confidence
                })
                logger.info("修复文件编码: %s", file_path)
                return True
            else:
                self.report['skipped_files'] += 1
                self.report['details'].append({
                    'file': file_path,
                    'action': 'skipped',
                    'encoding': detected_encoding,
                    'confidence': confidence
                })
                return False

        except Exception as e:
            logger.error("处理文件失败 %s: %s", file_path, e)
            self.report['errors'].append({
                'file': file_path,
                'error': str(e)
            })
            return False

    def process_directory(self, directory: str, file_extensions: Optional[List[str]] = None) -> Dict:
        """
        处理目录下的所有文件

        Args:
         directory: 目录路径
         file_extensions: 要处理的文件扩展名列表,None表示处理所有文件

        Returns:
         处理报告
        """
        logger.info("开始处理目录: %s", directory)

        for root, dirs, files in os.walk(directory):
            for file in files:
                # 过滤文件扩展名
                if file_extensions:
                    ext = os.path.splitext(file)[1].lower()
                    if ext not in file_extensions:
                        continue

                file_path = os.path.join(root, file)
                self.report['total_files'] += 1
                self.fix_file_encoding(file_path)

        self._generate_report()
        return self.report

    def _generate_report(self):
        """
        生成处理报告
        """
        logger.info("=== 编码处理报告 ===")
        logger.info("总处理文件数: %s", self.report['total_files'])
        logger.info("修复文件数: %s", self.report['fixed_files'])
        logger.info("跳过文件数: %s", self.report['skipped_files'])
        logger.info("错误文件数: %s", len(self.report['errors']))

        if self.report['errors']:
            logger.error("错误列表:")
            for error in self.report['errors']:
                logger.error("  - %s: %s", error['file'], error['error'])

        # 保存详细报告到文件
        with open(os.path.join(logs_dir, 'encoding_report.txt'), 'w', encoding='utf-8') as f:
            f.write("=== 编码处理详细报告 ===\n")
            f.write(f"总处理文件数: {self.report['total_files']}\n")
            f.write(f"修复文件数: {self.report['fixed_files']}\n")
            f.write(f"跳过文件数: {self.report['skipped_files']}\n")
            f.write(f"错误文件数: {len(self.report['errors'])}\n\n")

            f.write("详细处理情况:\n")
            for detail in self.report['details']:
                f.write(f"文件: {detail['file']}\n")
                f.write(f"  操作: {detail['action']}\n")
                f.write(f"  编码: {detail['encoding']}\n")
                f.write(f"  置信度: {detail['confidence']:.2f}\n\n")

            if self.report['errors']:
                f.write("错误列表:\n")
                for error in self.report['errors']:
                    f.write(f"  - {error['file']}: {error['error']}\n")

    def create_prevention_script(self, output_path: str = 'encoding_prevention.py'):
        """
        创建编码预防脚本

        Args:
         output_path: 输出脚本路径
        """
        prevention_script = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
编码预防脚本
用于防止文件保存和传输过程中出现编码错误
"""

import os
import sys
import logging

# 配置日志
logging.basicConfig(
 level=logging.INFO,
 format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_file_encoding(file_path):
 """
 检查文件编码是否正确
 """
 try:
   with open(file_path, 'r', encoding='utf-8') as f:
    f.read()
   return True
 except UnicodeDecodeError:
   logger.warning("文件编码错误: %s", file_path)
   return False

def ensure_utf8_encoding(file_path):
 """
 确保文件使用UTF-8编码
 """
 try:
   # 读取文件内容
   with open(file_path, 'rb') as f:
    content = f.read()

   # 移除BOM标记
   if content.startswith(b'\xef\xbb\xbf'):
    content = content[3:]

   # 尝试解码并重新编码为UTF-8
   text = content.decode('utf-8', errors='replace')
   with open(file_path, 'w', encoding='utf-8') as f:
    f.write(text)

   logger.info("确保文件编码为UTF-8: %s", file_path)
   return True
 except Exception as e:
   logger.error("处理文件失败 %s: %s", file_path, e)
   return False

def main():
 """
 主函数
 """
 if len(sys.argv) != 2:
   print("用法: python encoding_prevention.py <目录路径>")
   sys.exit(1)

 directory = sys.argv[1]

 if not os.path.exists(directory):
   print(f"目录不存在: {directory}")
   sys.exit(1)

 logger.info("开始检查目录: %s", directory)

 for root, dirs, files in os.walk(directory):
   for file in files:
    if file.endswith('.py') or file.endswith('.txt') or file.endswith('.md'):
     file_path = os.path.join(root, file)
     if not check_file_encoding(file_path):
       ensure_utf8_encoding(file_path)

 logger.info("编码检查完成")

if __name__ == "__main__":
 main()
'''

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(prevention_script)

        # 设置脚本可执行权限
        if os.name != 'nt':  # 非Windows系统
            os.chmod(output_path, 0o755)

        logger.info("创建编码预防脚本: %s", output_path)


def main():
    """
    主函数
    """
    import argparse

    parser = argparse.ArgumentParser(description='统一编码管理转换器')
    parser.add_argument('directory', help='要处理的目录路径')
    parser.add_argument('--extensions', nargs='+',
                        help='要处理的文件扩展名,例如: .py .txt .md')
    parser.add_argument('--target-encoding',
                        default='utf-8', help='目标编码格式,默认为utf-8')
    parser.add_argument('--remove-bom', action='store_true',
                        default=True, help='移除BOM标记')
    parser.add_argument('--create-prevention',
                        action='store_true', help='创建编码预防脚本')

    args = parser.parse_args()

    # 初始化编码管理器
    manager = EncodingManager(
        target_encoding=args.target_encoding,
        remove_bom=args.remove_bom
    )

    # 处理目录
    extensions = args.extensions if args.extensions else None
    manager.process_directory(args.directory, extensions)

    # 创建预防脚本
    if args.create_prevention:
        manager.create_prevention_script()


if __name__ == "__main__":
    main()
