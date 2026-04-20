"""
Learning Contract模块

创建和管理Learning Contract，用于存储成功的技能。
"""

from typing import Dict, Any, Optional, List
from pathlib import Path
from src.utils.config import Config
from src.utils.logger import get_logger
from src.utils.validation import validate_meta_instruction, validate_skill_node

logger = get_logger()


class LearningContract:
    """Learning Contract类，表示一个成功的技能"""
    
    def __init__(
        self,
        skill_id: str,
        meta_instruction: str,
        task_description: Optional[str] = None,
        preconditions: Optional[Dict[str, Any]] = None,
        validation_logic: Optional[str] = None,
        success_data: Optional[Dict[str, Any]] = None
    ):
        """
        初始化Learning Contract
        
        Args:
            skill_id: 技能ID（唯一标识符）
            meta_instruction: 元指令（成功的任务描述）
            task_description: 原始任务描述（可选）
            preconditions: 前置条件（环境状态要求）
            validation_logic: 验证逻辑（用于验证技能是否成功）
            success_data: 成功执行的数据（可选）
        """
        self.skill_id = skill_id
        self.meta_instruction = meta_instruction
        self.task_description = task_description
        self.preconditions = preconditions if preconditions else {}
        self.validation_logic = validation_logic if validation_logic else "check_success_flag"
        self.success_data = success_data
        
        # 验证数据格式
        if not validate_meta_instruction(meta_instruction):
            logger.warning(f"Learning Contract {skill_id}的meta_instruction格式可能无效")
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'skill_id': self.skill_id,
            'meta_instruction': self.meta_instruction,
            'task_description': self.task_description,
            'preconditions': self.preconditions,
            'validation_logic': self.validation_logic,
            'success_data': self.success_data,
        }
    
    def to_skill_node(self) -> Dict[str, Any]:
        """
        转换为Skill Graph节点格式
        
        Returns:
            Skill Graph节点字典
        """
        node = {
            'skill_id': self.skill_id,
            'meta_instruction': self.meta_instruction,
            'preconditions': self.preconditions,
            'validation_logic': self.validation_logic,
        }
        
        # 验证节点格式
        if not validate_skill_node(node):
            logger.warning(f"Learning Contract {self.skill_id}转换为Skill Node时格式验证失败")
        
        return node
    
    @classmethod
    def from_success_data(
        cls,
        success_data: Dict[str, Any],
        skill_id: Optional[str] = None
    ) -> 'LearningContract':
        """
        从成功数据创建Learning Contract
        
        Args:
            success_data: 成功数据字典
            skill_id: 技能ID，如果为None则自动生成
        
        Returns:
            LearningContract实例
        """
        if skill_id is None:
            from datetime import datetime
            skill_id = f"skill_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        
        meta_instruction = success_data.get('meta_instruction') or success_data.get('task_description', '')
        task_description = success_data.get('task_description')
        
        # 从执行结果中提取前置条件
        execution_result = success_data.get('execution_result', {})
        preconditions = {
            'environment_state': execution_result.get('environment_state', {}),
            'required_objects': execution_result.get('required_objects', []),
        }
        
        return cls(
            skill_id=skill_id,
            meta_instruction=meta_instruction,
            task_description=task_description,
            preconditions=preconditions,
            success_data=success_data
        )
    
    def validate(self) -> bool:
        """
        验证Learning Contract的有效性
        
        Returns:
            True如果有效
        """
        try:
            # 验证必需字段
            if not self.skill_id:
                logger.warning("Learning Contract缺少skill_id")
                return False
            
            if not validate_meta_instruction(self.meta_instruction):
                logger.warning(f"Learning Contract {self.skill_id}的meta_instruction无效")
                return False
            
            return True
        
        except Exception as e:
            logger.exception(f"验证Learning Contract时出错: {e}")
            return False

