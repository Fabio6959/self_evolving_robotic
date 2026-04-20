"""
失败检测模块的测试
"""

import pytest
import numpy as np
from src.failure_analyzer import FailureDetector


def test_detect_failure_from_success_flag():
    """测试从success标志检测失败"""
    detector = FailureDetector()
    
    # 成功的任务
    success_result = {'success': True}
    assert detector.detect_failure(success_result) == False
    
    # 失败的任务
    failure_result = {'success': False}
    assert detector.detect_failure(failure_result) == True


def test_detect_failure_from_success_array():
    """测试从success_array检测失败"""
    detector = FailureDetector()
    
    # 全部成功
    success_result = {'success_array': [True, True, True]}
    assert detector.detect_failure(success_result) == False
    
    # 有失败
    failure_result = {'success_array': [True, False, True]}
    assert detector.detect_failure(failure_result) == True


def test_detect_failure_from_invalid_actions():
    """测试从无效动作检测失败"""
    detector = FailureDetector()
    
    # 有效的动作序列
    valid_actions = np.random.randn(10, 7).astype(np.float32)
    result = {'actions': valid_actions}
    assert detector.detect_failure(result) == False
    
    # 包含NaN的动作序列
    invalid_actions = np.array([[1.0, 2.0], [np.nan, 4.0]])
    result = {'actions': invalid_actions}
    assert detector.detect_failure(result) == True


def test_detect_failure_from_max_steps():
    """测试从最大步数检测失败"""
    detector = FailureDetector()
    
    # 未达到最大步数
    result = {'episode_steps': 100}
    assert detector.detect_failure(result) == False
    
    # 达到最大步数
    result = {'episode_steps': 250}  # 超过默认的240
    assert detector.detect_failure(result) == True


def test_check_maniagent_result():
    """测试检查ManiAgent结果"""
    detector = FailureDetector()
    
    # 成功的评估结果
    success_result = {
        'success_rate': 1.0,
        'success_array': [True, True]
    }
    assert detector.check_maniagent_result(success_result) == False
    
    # 有失败的评估结果
    failure_result = {
        'success_rate': 0.5,
        'success_array': [True, False]
    }
    assert detector.check_maniagent_result(failure_result) == True


def test_get_failure_reason():
    """测试获取失败原因"""
    detector = FailureDetector()
    
    # 成功的任务
    success_result = {'success': True}
    assert detector.get_failure_reason(success_result) is None
    
    # 失败的任务
    failure_result = {'success': False}
    reason = detector.get_failure_reason(failure_result)
    assert reason is not None
    assert len(reason) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

