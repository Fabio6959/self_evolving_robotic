"""
成功处理模块

处理任务成功时的逻辑，包括创建Learning Contract和存储到Skill Graph。
"""

from .success_collector import SuccessCollector
from .learning_contract import LearningContract

__all__ = [
    'SuccessCollector',
    'LearningContract'
]

