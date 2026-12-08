# -*- coding: utf-8 -*-
"""
架构导出器 - 处理架构数据的导出
"""

import json
import csv
import logging
from typing import List, Dict, Any
from common.L3_0_base import BaseModule


class ArchitectureExporter(BaseModule):
    """架构导出器"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def export(self, gene_sequence: List[Dict[str, Any]],
               format: str = 'json',
               file_path: str = 'architecture_data') -> str:
        """
        导出架构数据

        Args:
            gene_sequence: 基因序列
            format: 导出格式 ('json', 'csv', 'txt')
            file_path: 文件路径

        Returns:
            导出的文件路径
        """
        if format == 'json':
            self._export_json(gene_sequence, file_path)
        elif format == 'csv':
            self._export_csv(gene_sequence, file_path)
        elif format == 'txt':
            self._export_txt(gene_sequence, file_path)
        else:
            raise ValueError(f"不支持的导出格式: {format}")

        output_path = f"{file_path}.{format}"
        self.logger.info("架构数据已导出到: %s", output_path)
        return output_path

    def _export_json(self, gene_sequence: List[Dict[str, Any]], file_path: str):
        """导出为JSON格式"""
        with open(f"{file_path}.json", 'w', encoding='utf-8') as f:
            json.dump(gene_sequence, f, indent=2, ensure_ascii=False)

    def _export_csv(self, gene_sequence: List[Dict[str, Any]], file_path: str):
        """导出为CSV格式"""
        with open(f"{file_path}.csv", 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Type', 'ID', 'Parameters', 'Connections'])

            for item in gene_sequence:
                if 'type' in item:
                    params_str = str(item.get('parameters', {}))
                    writer.writerow(
                        [item['type'], item.get('id', ''), params_str, ''])
                elif 'from_layer' in item:
                    writer.writerow(
                        ['connection', '', '', f"{item['from_layer']}->{item['to_layer']}"])

    def _export_txt(self, gene_sequence: List[Dict[str, Any]], file_path: str):
        """导出为TXT格式"""
        with open(f"{file_path}.txt", 'w', encoding='utf-8') as f:
            f.write("基因序列架构数据\n")
            f.write("=" * 50 + "\n\n")

            f.write("层信息:\n")
            for item in gene_sequence:
                if 'type' in item:
                    f.write(f"  ID: {item.get('id', 'N/A')}\n")
                    f.write(f"  Type: {item['type']}\n")
                    f.write(f"  Parameters: {item.get('parameters', {})}\n")
                    f.write("  ---\n")

            f.write("\n连接信息:\n")
            for item in gene_sequence:
                if 'from_layer' in item:
                    f.write(f"  {item['from_layer']} -> {item['to_layer']}\n")
