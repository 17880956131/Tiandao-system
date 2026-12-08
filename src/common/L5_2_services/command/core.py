# -*- coding: utf-8 -*-
"""
命令系统核心子模块

包含：CommandSystem（命令管理与执行）
从 command_system.py 拆分，行数 ≤200
"""

import logging
from typing import Dict, Any, List, Optional, Callable


from common.L3_0_base import BaseModule
class CommandSystem(BaseModule):
    def __init__(self):
        self.logger = logging.getLogger('CommandSystem')
        self.logger.setLevel(logging.INFO)
        self.commands = {}
        self.command_index = {}
        self.initialize_default_commands()
        self.logger.info("命令系统初始化完成")

    def initialize_default_commands(self):
        self.register_command('help', self._help_command, '帮助命令', '显示帮助信息')
        self.register_command('status', self._status_command, '状态命令',
                              '显示系统状态')
        self.register_command('clear', self._clear_command, '清除命令', '清除控制台')
        self.register_command('exit', self._exit_command, '退出命令', '退出系统')

    def register_command(self, name: str, callback: Callable,
                         description: str, help_text: str):
        self.commands[name] = {
            'name': name, 'callback': callback,
            'description': description, 'help_text': help_text
        }
        self._update_command_index()
        self.logger.info("命令注册成功: %s", name)

    def unregister_command(self, name: str) -> bool:
        if name in self.commands:
            del self.commands[name]
            self._update_command_index()
            self.logger.info("命令注销成功: %s", name)
            return True
        else:
            self.logger.warning("命令不存在: %s", name)
            return False

    def execute_command(self, command_line: str) -> Dict[str, Any]:
        parts = command_line.strip().split()
        if not parts:
            return {'status': 'error', 'message': 'Empty command'}
        command_name = parts[0]
        args = parts[1:]
        if command_name not in self.commands:
            matched_commands = self._find_matching_commands(command_name)
            if matched_commands:
                self.logger.warning(
                    "命令不存在: %s, 可能的命令: %s",
                    command_name, matched_commands)
                return {'status': 'error',
                        'message': f'Command not found, '
                                   f'possible commands: {matched_commands}'}
            else:
                self.logger.warning("命令不存在: %s", command_name)
                return {'status': 'error',
                        'message': f'Command {command_name} not found'}
        try:
            self.logger.info("执行命令: %s, 参数: %s", command_name, args)
            result = self.commands[command_name]['callback'](*args)
            return {'status': 'success', 'result': result}
        except Exception as e:
            self.logger.error("执行命令失败: %s, 错误: %s", command_name, e)
            return {'status': 'error', 'message': str(e)}

    def list_commands(self) -> List[Dict[str, Any]]:
        commands_list = []
        for name, command in self.commands.items():
            commands_list.append({
                'name': command['name'],
                'description': command['description'],
                'help_text': command['help_text']
            })
        return commands_list

    def get_command_info(self, name: str) -> Optional[Dict[str, Any]]:
        return self.commands.get(name)

    def _update_command_index(self):
        self.command_index = {}
        for command_name in self.commands:
            for i in range(1, len(command_name) + 1):
                prefix = command_name[:i]
                if prefix not in self.command_index:
                    self.command_index[prefix] = []
                self.command_index[prefix].append(command_name)

    def _find_matching_commands(self, prefix: str) -> List[str]:
        return self.command_index.get(prefix, [])

    def _help_command(self, *args):
        if args:
            command_name = args[0]
            if command_name in self.commands:
                command = self.commands[command_name]
                return (f"{command['name']}: {command['description']}\n"
                        f"{command['help_text']}")
            else:
                return f"Command {command_name} not found"
        else:
            help_text = "Available commands:\n"
            for name, command in self.commands.items():
                help_text += f"  {name}: {command['description']}\n"
            return help_text

    def _status_command(self, *args):
        return "System status: running"

    def _clear_command(self, *args):
        return "Console cleared"

    def _exit_command(self, *args):
        return "Exiting system"

    def get_status(self) -> Dict[str, Any]:
        return {
            'status': 'running',
            'commands_count': len(self.commands),
            'commands': list(self.commands.keys()),
            'components': []
        }

    def shutdown(self):
        self.logger.info("命令系统关闭,命令数量: %s", len(self.commands))
        self.commands.clear()
        self.command_index.clear()
