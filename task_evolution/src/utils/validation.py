"""
数据验证工具模块

提供数据格式验证功能，确保与ManiAgent的数据格式兼容。
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
from PIL import Image
from src.utils.logger import get_logger

logger = get_logger()


def validate_image(image: Any) -> bool:
    """
    验证图像数据格式
    
    Args:
        image: 图像数据（numpy数组或PIL Image）
    
    Returns:
        True如果格式有效，False否则
    """
    try:
        if isinstance(image, np.ndarray):
            # 检查维度
            if len(image.shape) not in [2, 3]:
                logger.warning(f"图像维度无效: {image.shape}")
                return False
            
            # 检查数据类型
            if image.dtype not in [np.uint8, np.float32, np.float64]:
                logger.warning(f"图像数据类型无效: {image.dtype}")
                return False
            
            # 检查值范围
            if image.dtype == np.uint8:
                if image.min() < 0 or image.max() > 255:
                    logger.warning("uint8图像值超出范围[0, 255]")
                    return False
            else:
                if image.min() < 0 or image.max() > 1.0:
                    logger.warning("浮点图像值超出范围[0, 1.0]")
                    return False
            
            return True
        
        elif isinstance(image, Image.Image):
            return True
        
        else:
            logger.warning(f"不支持的图像类型: {type(image)}")
            return False
    
    except Exception as e:
        logger.error(f"验证图像时出错: {e}")
        return False


def validate_action_sequence(actions: Any, expected_shape: Optional[tuple] = None) -> bool:
    """
    验证动作序列格式（与ManiAgent兼容）
    
    Args:
        actions: 动作序列（numpy数组或列表）
        expected_shape: 期望的形状（可选）
    
    Returns:
        True如果格式有效，False否则
    """
    try:
        # 转换为numpy数组
        if not isinstance(actions, np.ndarray):
            actions = np.array(actions)
        
        # 如果是0维，先转换为1维
        if actions.ndim == 0:
            actions = np.array([actions])
        
        # 检查维度（至少应该是1维）
        if actions.ndim < 1:
            logger.warning("动作序列维度不足（至少需要1维）")
            return False
        
        # 如果是1维，reshape为[1, action_dim]
        if actions.ndim == 1:
            actions = actions.reshape(1, -1)
        
        # 检查形状
        if expected_shape is not None:
            if actions.shape != expected_shape:
                logger.warning(f"动作序列形状不匹配: 期望{expected_shape}, 实际{actions.shape}")
                return False
        
        # 检查数据类型
        if not np.issubdtype(actions.dtype, np.floating):
            logger.warning(f"动作序列应该是浮点类型，实际是{actions.dtype}")
            return False
        
        # 检查值范围（通常动作在[-1, 1]或合理范围内）
        if actions.size > 0:
            if np.any(np.isnan(actions)) or np.any(np.isinf(actions)):
                logger.warning("动作序列包含NaN或Inf值")
                return False
        
        return True
    
    except Exception as e:
        logger.error(f"验证动作序列时出错: {e}")
        return False


def validate_config_dict(config: Dict[str, Any], 
                        required_keys: Optional[List[str]] = None) -> bool:
    """
    验证配置字典格式
    
    Args:
        config: 配置字典
        required_keys: 必需的键列表
    
    Returns:
        True如果格式有效，False否则
    """
    try:
        if not isinstance(config, dict):
            logger.warning("配置不是字典类型")
            return False
        
        if required_keys:
            missing_keys = [key for key in required_keys if key not in config]
            if missing_keys:
                logger.warning(f"配置缺少必需的键: {missing_keys}")
                return False
        
        return True
    
    except Exception as e:
        logger.error(f"验证配置字典时出错: {e}")
        return False


def validate_failure_data(failure_data: Dict[str, Any]) -> bool:
    """
    验证失败数据格式（用于Failure Analyzer）
    
    Args:
        failure_data: 失败数据字典，应包含：
            - video_path: 视频路径（可选）
            - images: 图像列表（可选）
            - proprioceptive_data: 本体感觉数据（可选）
            - log_data: 日志数据（可选）
            - task_description: 任务描述（必需）
    
    Returns:
        True如果格式有效，False否则
    """
    try:
        if not isinstance(failure_data, dict):
            logger.warning("失败数据不是字典类型")
            return False
        
        # 检查必需字段
        if 'task_description' not in failure_data:
            logger.warning("失败数据缺少task_description字段")
            return False
        
        # 验证可选字段
        if 'images' in failure_data:
            images = failure_data['images']
            if not isinstance(images, list):
                logger.warning("images字段应该是列表")
                return False
            
            for img in images:
                if not validate_image(img):
                    logger.warning("images列表中包含无效图像")
                    return False
        
        if 'proprioceptive_data' in failure_data:
            proprio_data = failure_data['proprioceptive_data']
            if not isinstance(proprio_data, dict):
                logger.warning("proprioceptive_data应该是字典")
                return False
        
        return True
    
    except Exception as e:
        logger.error(f"验证失败数据时出错: {e}")
        return False


def validate_meta_instruction(meta_instruction: str) -> bool:
    """
    验证元指令格式
    
    Args:
        meta_instruction: 元指令字符串
    
    Returns:
        True如果格式有效，False否则
    """
    try:
        if not isinstance(meta_instruction, str):
            logger.warning("元指令应该是字符串类型")
            return False
        
        if len(meta_instruction.strip()) == 0:
            logger.warning("元指令不能为空")
            return False
        
        # 可以添加更多验证规则，比如检查是否包含某些关键词等
        if len(meta_instruction) > 1000:
            logger.warning("元指令过长（超过1000字符）")
            return False
        
        return True
    
    except Exception as e:
        logger.error(f"验证元指令时出错: {e}")
        return False


def validate_skill_node(skill_node: Dict[str, Any]) -> bool:
    """
    验证技能图节点格式
    
    Args:
        skill_node: 技能节点字典，应包含：
            - skill_id: 技能ID（必需）
            - meta_instruction: 元指令（必需）
            - preconditions: 前置条件（可选）
            - validation_logic: 验证逻辑（可选）
    
    Returns:
        True如果格式有效，False否则
    """
    try:
        if not isinstance(skill_node, dict):
            logger.warning("技能节点不是字典类型")
            return False
        
        # 检查必需字段
        required_fields = ['skill_id', 'meta_instruction']
        missing_fields = [field for field in required_fields if field not in skill_node]
        if missing_fields:
            logger.warning(f"技能节点缺少必需字段: {missing_fields}")
            return False
        
        # 验证元指令
        if not validate_meta_instruction(skill_node['meta_instruction']):
            return False
        
        return True
    
    except Exception as e:
        logger.error(f"验证技能节点时出错: {e}")
        return False

