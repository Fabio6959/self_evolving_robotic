"""
Task Description Evolution Project

实现 Embodied Feedback-Driven Task Description Evolution 和
Meta-Instruction Reverse Engineering 方法
"""

__version__ = "0.1.0"
__author__ = "Task Evolution Team"

# 导出主要模块
from src.task_evolution_loop import TaskEvolutionLoop
from src.skill_graph import SkillGraph
from src.meta_instruction.meta_instruction_generator import MetaInstructionGenerator
from src.failure_analyzer.failure_diagnoser import FailureDiagnoser
from src.failure_analyzer.failure_detector import FailureDetector
from src.success_handler.learning_contract import LearningContract
from src.integration.controller_client import ControllerClient

__all__ = [
    'TaskEvolutionLoop',
    'SkillGraph',
    'MetaInstructionGenerator',
    'FailureDiagnoser',
    'FailureDetector',
    'LearningContract',
    'ControllerClient',
]

