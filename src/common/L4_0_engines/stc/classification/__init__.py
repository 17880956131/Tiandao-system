"""
STC任务分类体系
"""

from .task_classifier import TaskClassifier
from .manager import ClassificationManager, get_classification_manager

__all__ = [
    'TaskClassifier',
    'ClassificationManager',
    'get_classification_manager'
]
