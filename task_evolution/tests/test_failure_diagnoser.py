"""
失败诊断模块的测试
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from src.failure_analyzer import FailureDiagnoser


def test_failure_diagnoser_initialization():
    """测试失败诊断器初始化"""
    # 测试在没有API key的情况下初始化
    diagnoser = FailureDiagnoser()
    
    # 应该能初始化，但openai_client可能为None
    assert diagnoser is not None
    assert diagnoser.vlm_model is not None


@patch('src.failure_analyzer.failure_diagnoser.OpenAI')
def test_diagnose_with_mock_vlm(mock_openai):
    """测试使用模拟VLM进行诊断"""
    # 模拟OpenAI客户端
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = '''
    {
        "root_cause": "物体在抓取点因摩擦力不足而滑落",
        "symptoms": ["物体从夹爪中滑落", "抓取力不足"],
        "suggested_fix": "增加抓取力或调整抓取位置",
        "confidence": 0.85
    }
    '''
    mock_client.chat.completions.create.return_value = mock_response
    mock_openai.return_value = mock_client
    
    # 创建诊断器
    diagnoser = FailureDiagnoser()
    diagnoser.openai_client = mock_client
    
    # 准备失败数据
    failure_data = {
        'task_description': 'pick up the cup',
        'execution_result': {
            'success': False,
            'failure_reason': '物体滑落'
        },
        'images': [np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)],
        'proprioceptive_data': {'force': 1.0},
        'log_data': {}
    }
    
    # 执行诊断
    result = diagnoser.diagnose(failure_data, 'pick up the cup')
    
    # 验证结果
    assert result is not None
    assert 'root_cause' in result
    assert 'symptoms' in result
    assert 'suggested_fix' in result
    assert 'confidence' in result
    assert result['confidence'] > 0


def test_diagnose_simple():
    """测试简化诊断接口"""
    diagnoser = FailureDiagnoser()
    
    # 使用模拟来测试，避免实际调用API
    with patch.object(diagnoser, '_call_vlm') as mock_call:
        mock_call.return_value = '''
        {
            "root_cause": "测试根本原因",
            "symptoms": ["症状1"],
            "suggested_fix": "修复方法",
            "confidence": 0.8
        }
        '''
        
        # 确保openai_client不为None（即使没有实际API key，也可以测试逻辑）
        if diagnoser.openai_client is None:
            diagnoser.openai_client = Mock()  # 使用Mock对象
        
        result = diagnoser.diagnose_simple(
            task_description="pick up the cup",
            failure_reason="物体滑落"
        )
        
        assert result is not None
        assert 'root_cause' in result
        assert result['root_cause'] == "测试根本原因"


def test_parse_diagnosis_result():
    """测试解析诊断结果"""
    diagnoser = FailureDiagnoser()
    
    # 测试正常JSON格式
    json_response = '''
    {
        "root_cause": "物体滑落",
        "symptoms": ["症状1", "症状2"],
        "suggested_fix": "增加抓取力",
        "confidence": 0.9
    }
    '''
    result = diagnoser._parse_diagnosis_result(json_response)
    assert result['root_cause'] == "物体滑落"
    assert len(result['symptoms']) == 2
    assert result['confidence'] == 0.9
    
    # 测试非JSON格式
    text_response = "物体在抓取时滑落，原因是摩擦力不足"
    result = diagnoser._parse_diagnosis_result(text_response)
    assert 'root_cause' in result
    assert len(result['root_cause']) > 0
    
    # 测试None
    result = diagnoser._parse_diagnosis_result(None)
    assert result['confidence'] == 0.0


def test_prepare_images():
    """测试准备图像数据"""
    diagnoser = FailureDiagnoser()
    
    # 测试有图像的情况
    failure_data = {
        'images': [np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)]
    }
    images = diagnoser._prepare_images(failure_data)
    assert len(images) > 0
    assert isinstance(images[0], str)  # base64字符串
    
    # 测试无图像的情况
    failure_data = {}
    images = diagnoser._prepare_images(failure_data)
    assert len(images) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

