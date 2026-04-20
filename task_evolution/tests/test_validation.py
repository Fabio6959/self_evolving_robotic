"""
数据验证工具模块的测试
"""

import pytest
import numpy as np
from PIL import Image
from src.utils.validation import (
    validate_image,
    validate_action_sequence,
    validate_config_dict,
    validate_failure_data,
    validate_meta_instruction,
    validate_skill_node
)


def test_validate_image():
    """测试图像验证"""
    # 有效的numpy数组图像
    valid_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    assert validate_image(valid_image) == True
    
    # 有效的PIL Image
    pil_image = Image.new('RGB', (50, 50), color='red')
    assert validate_image(pil_image) == True
    
    # 无效的图像（错误的维度）
    invalid_image = np.array([1, 2, 3])
    assert validate_image(invalid_image) == False
    
    # 无效的类型
    assert validate_image("not an image") == False


def test_validate_action_sequence():
    """测试动作序列验证"""
    # 有效的2D动作序列
    valid_actions = np.random.randn(10, 7).astype(np.float32)
    assert validate_action_sequence(valid_actions) == True
    
    # 有效的1D动作序列（会自动reshape）
    valid_1d = np.random.randn(7).astype(np.float32)
    assert validate_action_sequence(valid_1d) == True
    
    # 0维数组（会自动reshape）
    valid_0d = np.array(0.5)
    assert validate_action_sequence(valid_0d) == True
    
    # 包含NaN的动作序列
    invalid_actions = np.array([[1.0, 2.0], [np.nan, 4.0]])
    assert validate_action_sequence(invalid_actions) == False
    
    # 列表格式（会自动转换）
    list_actions = [[1.0, 2.0], [3.0, 4.0]]
    assert validate_action_sequence(list_actions) == True


def test_validate_config_dict():
    """测试配置字典验证"""
    # 有效的配置
    valid_config = {
        'key1': 'value1',
        'key2': 123,
        'nested': {'key': 'value'}
    }
    assert validate_config_dict(valid_config) == True
    
    # 缺少必需键
    assert validate_config_dict(valid_config, required_keys=['missing_key']) == False
    
    # 无效类型
    assert validate_config_dict("not a dict") == False


def test_validate_failure_data():
    """测试失败数据验证"""
    # 有效的失败数据
    valid_failure = {
        'task_description': 'pick up the cup',
        'images': [np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)],
        'proprioceptive_data': {'force': 1.0, 'torque': 0.5}
    }
    assert validate_failure_data(valid_failure) == True
    
    # 缺少必需字段
    invalid_failure = {
        'images': []
    }
    assert validate_failure_data(invalid_failure) == False
    
    # 无效的图像
    invalid_failure2 = {
        'task_description': 'test',
        'images': ['not an image']
    }
    assert validate_failure_data(invalid_failure2) == False


def test_validate_meta_instruction():
    """测试元指令验证"""
    # 有效的元指令
    assert validate_meta_instruction("pick up the object carefully") == True
    
    # 空字符串
    assert validate_meta_instruction("") == False
    assert validate_meta_instruction("   ") == False
    
    # 无效类型
    assert validate_meta_instruction(123) == False
    
    # 过长的指令
    long_instruction = "a" * 1001
    assert validate_meta_instruction(long_instruction) == False


def test_validate_skill_node():
    """测试技能节点验证"""
    # 有效的技能节点
    valid_node = {
        'skill_id': 'skill_001',
        'meta_instruction': 'pick up the object',
        'preconditions': {'object_on_table': True},
        'validation_logic': 'check_grasp_success'
    }
    assert validate_skill_node(valid_node) == True
    
    # 缺少必需字段
    invalid_node = {
        'skill_id': 'skill_001'
    }
    assert validate_skill_node(invalid_node) == False
    
    # 无效的元指令
    invalid_node2 = {
        'skill_id': 'skill_001',
        'meta_instruction': ''  # 空字符串
    }
    assert validate_skill_node(invalid_node2) == False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

