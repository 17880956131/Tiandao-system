# -*- coding: utf-8 -*-
"""
训练监控器模块

负责监控训练过程、记录指标、生成报告
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import os
import json
import time
from typing import Dict, List, Any
from datetime import datetime


class TrainMonitor(ToolBase):
    """训练监控器"""
    
    def __init__(self, log_dir: str = "logs/training"):
        self.log_dir = log_dir
        self.metrics = []
        self.start_time = None
        self.end_time = None
        os.makedirs(log_dir, exist_ok=True)
    
    def start(self):
        """开始监控"""
        self.start_time = time.time()
        self.metrics = []
        print(f"📊 训练监控已启动")
    
    def log_epoch(self, epoch_data: Dict[str, Any]):
        """记录epoch数据"""
        epoch_data['timestamp'] = datetime.now().isoformat()
        self.metrics.append(epoch_data)
        
        # 保存到文件
        self._save_metrics()
    
    def _save_metrics(self):
        """保存指标到文件"""
        log_file = os.path.join(self.log_dir, f"training_metrics_{int(time.time())}.json")
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(self.metrics, f, indent=2, ensure_ascii=False)
    
    def end(self):
        """结束监控"""
        self.end_time = time.time()
        self._save_metrics()
        print(f"📊 训练监控已结束")
    
    def get_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        if not self.metrics:
            return {}
        
        total_epochs = len(self.metrics)
        total_time = (self.end_time - self.start_time) if self.end_time else 0
        
        avg_loss = sum(e.get('train', {}).get('unknown', {}).get('loss', 0) 
                      for e in self.metrics) / total_epochs
        
        best_acc = max(e.get('best_accuracy', 0) for e in self.metrics)
        
        return {
            'total_epochs': total_epochs,
            'total_time': total_time,
            'avg_loss': avg_loss,
            'best_accuracy': best_acc,
            'metrics': self.metrics
        }
    
    def generate_report(self, output_path: str = None) -> str:
        """生成训练报告"""
        summary = self.get_summary()
        
        if output_path is None:
            output_path = os.path.join(self.log_dir, f"training_report_{int(time.time())}.md")
        
        report = f"""# 训练报告

## 概览

| 项目 | 值 |
|------|-----|
| 开始时间 | {datetime.fromtimestamp(self.start_time).strftime('%Y-%m-%d %H:%M:%S') if self.start_time else 'N/A'} |
| 结束时间 | {datetime.fromtimestamp(self.end_time).strftime('%Y-%m-%d %H:%M:%S') if self.end_time else 'N/A'} |
| 总耗时 | {summary['total_time']:.2f}秒 |
| 训练轮数 | {summary['total_epochs']} |
| 平均损失 | {summary['avg_loss']:.4f} |
| 最佳准确率 | {summary['best_accuracy']:.2%} |

## 训练详情

| Epoch | 训练损失 | 训练准确率 | 验证准确率 | 耗时 |
|-------|---------|-----------|-----------|------|
"""
        
        for i, epoch in enumerate(self.metrics, 1):
            train_loss = epoch.get('train', {}).get('unknown', {}).get('loss', 0)
            train_acc = epoch.get('train', {}).get('unknown', {}).get('accuracy', 0)
            val_acc = sum(m['accuracy'] for m in epoch.get('validation', {}).values()) / \
                      len(epoch.get('validation', {})) if epoch.get('validation') else 0
            epoch_time = epoch.get('time', 0)
            
            report += f"| {i} | {train_loss:.4f} | {train_acc:.2%} | {val_acc:.2%} | {epoch_time:.2f}s |\n"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        return output_path