"""
技能图节点模块

定义Skill Graph中的节点结构。
"""

from typing import Dict, Any, Optional, List
from datetime import datetime
from src.utils.logger import get_logger
from src.utils.validation import validate_skill_node

logger = get_logger()


class SkillNode:
    """技能图节点，表示一个成功的技能"""
    
    def __init__(
        self,
        skill_id: str,
        meta_instruction: str,
        preconditions: Optional[Dict[str, Any]] = None,
        validation_logic: Optional[str] = None,
        success_count: int = 0,
        failure_count: int = 0,
        last_used: Optional[str] = None,
        created_at: Optional[str] = None
    ):
        """
        初始化技能节点
        
        Args:
            skill_id: 技能ID（唯一标识符）
            meta_instruction: 元指令（成功的任务描述）
            preconditions: 前置条件（环境状态要求）
            validation_logic: 验证逻辑（用于验证技能是否成功）
            success_count: 成功次数
            failure_count: 失败次数
            last_used: 最后使用时间
            created_at: 创建时间
        """
        self.skill_id = skill_id
        self.meta_instruction = meta_instruction
        self.preconditions = preconditions if preconditions else {}
        self.validation_logic = validation_logic if validation_logic else "check_success_flag"
        self.success_count = success_count
        self.failure_count = failure_count
        self.last_used = last_used if last_used else datetime.now().isoformat()
        self.created_at = created_at if created_at else datetime.now().isoformat()
        
        # 验证节点格式
        if not self.validate():
            logger.warning(f"Skill Node {skill_id}格式验证失败")
    
    def validate(self) -> bool:
        """
        验证节点有效性
        
        Returns:
            True如果有效
        """
        node_dict = self.to_dict()
        return validate_skill_node(node_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典表示
        """
        return {
            'skill_id': self.skill_id,
            'meta_instruction': self.meta_instruction,
            'preconditions': self.preconditions,
            'validation_logic': self.validation_logic,
            'success_count': self.success_count,
            'failure_count': self.failure_count,
            'last_used': self.last_used,
            'created_at': self.created_at,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SkillNode':
        """
        从字典创建SkillNode
        
        Args:
            data: 节点数据字典
        
        Returns:
            SkillNode实例
        """
        return cls(
            skill_id=data['skill_id'],
            meta_instruction=data['meta_instruction'],
            preconditions=data.get('preconditions', {}),
            validation_logic=data.get('validation_logic', 'check_success_flag'),
            success_count=data.get('success_count', 0),
            failure_count=data.get('failure_count', 0),
            last_used=data.get('last_used'),
            created_at=data.get('created_at')
        )
    
    def record_success(self):
        """记录成功使用"""
        self.success_count += 1
        self.last_used = datetime.now().isoformat()
    
    def record_failure(self):
        """记录失败使用"""
        self.failure_count += 1
        self.last_used = datetime.now().isoformat()
    
    def get_success_rate(self) -> float:
        """
        获取成功率
        
        Returns:
            成功率（0-1）
        """
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.0
        return self.success_count / total
    
    def __repr__(self) -> str:
        return f"SkillNode(id={self.skill_id}, instruction={self.meta_instruction[:50]}...)"

