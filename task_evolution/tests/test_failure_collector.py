"""
失败数据收集模块的测试
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path
from src.failure_analyzer import FailureCollector
from src.utils.config import Config


def test_collect_failure_data():
    """测试收集失败数据"""
    collector = FailureCollector()
    
    failure_data = collector.collect_failure_data(
        task_description="pick up the cup",
        execution_result={'success': False},
        images=[np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)],
        proprioceptive_data={'force': 1.0}
    )
    
    assert failure_data['task_description'] == "pick up the cup"
    assert failure_data['execution_result']['success'] == False
    assert len(failure_data['images']) == 1
    assert 'timestamp' in failure_data


def test_save_and_load_failure_data():
    """测试保存和加载失败数据"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建临时配置
        config_dict = {
            'paths': {
                'failures_dir': tmpdir + '/failures'
            }
        }
        import yaml
        import tempfile as tf
        with tf.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_dict, f)
            config_path = f.name
        
        try:
            config = Config(config_path)
            collector = FailureCollector(config)
            
            # 收集失败数据
            failure_data = collector.collect_failure_data(
                task_description="test task",
                execution_result={'success': False}
            )
            
            # 保存
            saved_path = collector.save_failure_data(failure_data)
            assert saved_path is not None
            assert saved_path.exists()
            
            # 获取failure_id
            failure_id = saved_path.parent.name
            
            # 加载
            loaded_data = collector.load_failure_data(failure_id)
            assert loaded_data is not None
            assert loaded_data['task_description'] == "test task"
        finally:
            Path(config_path).unlink(missing_ok=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

