"""
成功处理模块的测试
"""

import pytest
import numpy as np
import tempfile
import yaml
from pathlib import Path
from src.success_handler import SuccessCollector, LearningContract
from src.utils.config import Config


def test_success_collector():
    """测试成功数据收集器"""
    collector = SuccessCollector()
    
    success_data = collector.collect_success_data(
        task_description="pick up the cup",
        execution_result={'success': True, 'episode_steps': 50},
        meta_instruction="carefully grasp the cup handle and lift",
        images=[np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)]
    )
    
    assert success_data['success'] == True
    assert success_data['task_description'] == "pick up the cup"
    assert success_data['meta_instruction'] == "carefully grasp the cup handle and lift"
    assert len(success_data['images']) == 1


def test_learning_contract():
    """测试Learning Contract"""
    contract = LearningContract(
        skill_id="skill_001",
        meta_instruction="carefully grasp the cup handle and lift",
        task_description="pick up the cup",
        preconditions={'object_on_table': True}
    )
    
    assert contract.skill_id == "skill_001"
    assert contract.meta_instruction == "carefully grasp the cup handle and lift"
    assert contract.validate() == True
    
    # 测试转换为字典
    contract_dict = contract.to_dict()
    assert 'skill_id' in contract_dict
    assert 'meta_instruction' in contract_dict
    
    # 测试转换为Skill Node
    skill_node = contract.to_skill_node()
    assert 'skill_id' in skill_node
    assert 'preconditions' in skill_node


def test_learning_contract_from_success_data():
    """测试从成功数据创建Learning Contract"""
    success_data = {
        'task_description': 'pick up the cup',
        'meta_instruction': 'carefully grasp the cup handle',
        'execution_result': {
            'success': True,
            'environment_state': {'object_on_table': True}
        }
    }
    
    contract = LearningContract.from_success_data(success_data)
    
    assert contract.skill_id is not None
    assert contract.meta_instruction == 'carefully grasp the cup handle'
    assert contract.validate() == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

