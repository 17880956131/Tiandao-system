#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STC标准化建造模板框架主入口
"""

import asyncio
import logging
import sys
import os

# 添加STC框架路径

from common.L4_0_engines.stc.core.stc_framework import get_stc_framework, initialize_stc_framework
from common.L4_0_engines.stc.interfaces.cli import CLIInterface
from common.L4_0_engines.stc.interfaces.http import HTTPInterface
from common.L4_0_engines.stc.utils.logger import setup_logger
logger = logging.getLogger(__name__)


async def main():
    """主函数"""
    # 设置日志
    setup_logger('STC', level='INFO', log_file='stc.log')
    logger = logging.getLogger('STC')
    
    logger.info("STC标准化建造模板框架启动")
    
    try:
        # 初始化STC框架
        logger.info("初始化STC框架...")
        await initialize_stc_framework()
        
        # 获取框架实例
        stc_framework = get_stc_framework()
        
        # 获取系统状态
        status = await stc_framework.get_system_status()
        logger.info(f"系统状态: {status}")
        
        # 根据命令行参数决定运行模式
        if len(sys.argv) > 1:
            if sys.argv[1] == 'http':
                logger.info("启动HTTP接口服务...")
                try:
                    from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
                    http_port = config_get('server', 'stc_http_port', default=8000)
                except Exception as e:
                    logger.warning("main 执行失败: %s", e)
                    http_port = 8000
                http_interface = HTTPInterface(host='127.0.0.1', port=http_port)
                await http_interface.initialize()
                await http_interface.start()
                logger.info("HTTP接口服务已启动")
                
                # 保持运行
                while True:
                    await asyncio.sleep(1)
                    
            elif sys.argv[1] == 'cli':
                # 启动CLI接口
                logger.info("启动CLI接口...")
                cli_interface = CLIInterface()
                await cli_interface.initialize()
                
                # 处理命令行参数
                result = await cli_interface.handle_request({'args': sys.argv[2:]})
                logger.info(f"CLI执行结果: {result}")
                
            elif sys.argv[1] == 'api':
                # API模式(编程接口)
                logger.info("API模式")
                # 这里可以添加API使用示例
                
            else:
                logger.error(f"未知的运行模式: {sys.argv[1]}")
                sys.exit(1)
                
        else:
            # 默认运行模式:显示帮助信息
            logger.info("STC框架已初始化完成")
            logger.info("可用的运行模式:")
            logger.info("  python -m stc.main http    # 启动HTTP接口服务")
            logger.info("  python -m stc.main cli     # 启动CLI接口")
            logger.info("  python -m stc.main api     # API模式")
            
    except KeyboardInterrupt as e:
        logger.warning("main 执行失败: %s", e)
        logger.info("收到终止信号,正在关闭...")
    except Exception as e:
        logger.error(f"运行失败: {str(e)}")
        sys.exit(1)
    finally:
        logger.info("STC框架已关闭")


if __name__ == '__main__':
    asyncio.run(main())
