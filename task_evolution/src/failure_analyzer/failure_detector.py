"""
失败检测模块

检测任务执行是否失败，与ManiAgent集成。
"""

from typing import Dict, Any, Optional, List
import numpy as np
from src.utils.config import Config
from src.utils.logger import get_logger
from src.utils.validation import validate_action_sequence

logger = get_logger()


class FailureDetector:
    """失败检测器，检测任务执行是否失败"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化失败检测器
        
        Args:
            config: 配置对象
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        self.failure_criteria = self._load_failure_criteria()
    
    def _load_failure_criteria(self) -> Dict[str, Any]:
        """
        加载失败标准
        
        Returns:
            失败标准字典
        """
        return {
            # 从ManiAgent Evaluation获取的成功标志
            'success_key': 'success',
            'success_array_key': 'success_array',
            
            # 动作序列相关
            'max_invalid_actions': 10,  # 最大无效动作数
            'action_nan_threshold': 0.1,  # 动作中NaN值的阈值
            
            # 执行时间相关
            'max_episode_steps': self.config.get('maniagent.evaluation.max_episode_steps', 240),
            'timeout_threshold': None,  # 超时阈值（秒）
            
            # 环境状态相关
            'check_environment_state': True,
        }
    
    def detect_failure(self, execution_result: Dict[str, Any]) -> bool:
        """
        检测任务是否失败
        
        Args:
            execution_result: 执行结果字典，应包含：
                - success: bool 或 success_array: List[bool] (从ManiAgent Evaluation)
                - actions: 动作序列（可选）
                - episode_steps: 执行的步数（可选）
                - environment_state: 环境状态（可选）
        
        Returns:
            True如果任务失败，False如果成功
        """
        try:
            # 方法1: 直接从ManiAgent Evaluation结果判断
            if 'success' in execution_result:
                is_success = execution_result['success']
                if isinstance(is_success, bool):
                    return not is_success
                elif isinstance(is_success, (list, np.ndarray)):
                    # 如果是数组，检查是否全部成功
                    return not all(is_success)
            
            # 方法2: 从success_array判断
            if 'success_array' in execution_result:
                success_array = execution_result['success_array']
                if isinstance(success_array, (list, np.ndarray)):
                    # 如果数组中任何一个是False，则认为失败
                    return not all(success_array)
            
            # 方法3: 检查动作序列是否有效
            if 'actions' in execution_result:
                if not self._validate_actions(execution_result['actions']):
                    logger.warning("动作序列验证失败，判定为任务失败")
                    return True
            
            # 方法4: 检查是否超时
            if 'episode_steps' in execution_result:
                max_steps = self.failure_criteria['max_episode_steps']
                if execution_result['episode_steps'] >= max_steps:
                    logger.warning(f"达到最大步数限制({max_steps})，判定为任务失败")
                    return True
            
            # 如果没有明确的成功标志，默认认为成功（需要外部明确标记失败）
            logger.warning("未找到明确的成功/失败标志，默认判定为成功")
            return False
        
        except Exception as e:
            logger.exception(f"检测失败时出错: {e}")
            # 出错时保守地判定为失败
            return True
    
    def _validate_actions(self, actions: Any) -> bool:
        """
        验证动作序列是否有效
        
        Args:
            actions: 动作序列
        
        Returns:
            True如果动作序列有效
        """
        if not validate_action_sequence(actions):
            return False
        
        # 转换为numpy数组进行进一步检查
        if not isinstance(actions, np.ndarray):
            actions = np.array(actions)
        
        # 检查NaN和Inf值
        if actions.size > 0:
            nan_count = np.sum(np.isnan(actions))
            inf_count = np.sum(np.isinf(actions))
            
            total_elements = actions.size
            nan_ratio = nan_count / total_elements
            inf_ratio = inf_count / total_elements
            
            threshold = self.failure_criteria['action_nan_threshold']
            if nan_ratio > threshold or inf_ratio > threshold:
                logger.warning(f"动作序列包含过多无效值: NaN比例={nan_ratio:.2%}, Inf比例={inf_ratio:.2%}")
                return False
        
        return True
    
    def check_maniagent_result(self, evaluation_result: Dict[str, Any]) -> bool:
        """
        检查ManiAgent Evaluation的结果
        
        Args:
            evaluation_result: ManiAgent Evaluation返回的结果字典
        
        Returns:
            True如果任务失败，False如果成功
        """
        try:
            # 检查success_rate
            if 'success_rate' in evaluation_result:
                success_rate = evaluation_result['success_rate']
                if success_rate < 1.0:
                    # 如果有任何失败，返回True
                    return True
            
            # 检查success_array
            if 'success_array' in evaluation_result:
                success_array = evaluation_result['success_array']
                if isinstance(success_array, (list, np.ndarray)):
                    # 如果数组中任何一个是False，则认为失败
                    return not all(success_array)
            
            # 如果明确标记为成功
            if evaluation_result.get('success', False):
                return False
            
            # 默认认为成功
            return False
        
        except Exception as e:
            logger.exception(f"检查ManiAgent结果时出错: {e}")
            return True  # 出错时保守地判定为失败
    
    def get_failure_reason(self, execution_result: Dict[str, Any]) -> Optional[str]:
        """
        获取失败原因
        
        Args:
            execution_result: 执行结果字典
        
        Returns:
            失败原因字符串，如果成功则返回None
        """
        if not self.detect_failure(execution_result):
            return None
        
        reasons = []
        
        # 检查各种失败原因
        if 'success' in execution_result and not execution_result['success']:
            reasons.append("任务执行未达到成功标准")
        
        if 'actions' in execution_result:
            if not self._validate_actions(execution_result['actions']):
                reasons.append("动作序列包含无效值")
        
        if 'episode_steps' in execution_result:
            max_steps = self.failure_criteria['max_episode_steps']
            if execution_result['episode_steps'] >= max_steps:
                reasons.append(f"达到最大步数限制({max_steps})")
        
        if reasons:
            return "; ".join(reasons)
        else:
            return "未知原因"

