"""
元指令生成器模块的测试
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from src.meta_instruction import MetaInstructionGenerator


def test_meta_instruction_generator_initialization():
    """测试元指令生成器初始化"""
    generator = MetaInstructionGenerator()
    
    assert generator is not None
    assert generator.max_candidates > 0
    assert generator.temperature >= 0


@patch('src.meta_instruction.meta_instruction_generator.requests.post')
def test_generate_meta_instructions_with_mock(mock_post):
    """测试使用模拟LLM生成元指令"""
    generator = MetaInstructionGenerator()
    
    # 模拟OpenAI客户端
    if generator.openai_client is None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '''
        {
            "candidates": [
                {
                    "meta_instruction": "carefully slide the object to the edge",
                    "reasoning": "通过滑动避免摩擦力不足",
                    "expected_outcome": "物体移动到边缘，更容易抓取",
                    "confidence": 0.85
                },
                {
                    "meta_instruction": "apply lateral force to test stability",
                    "reasoning": "测试物体稳定性",
                    "expected_outcome": "确认物体是否稳定",
                    "confidence": 0.75
                }
            ]
        }
        '''
        mock_client.chat.completions.create.return_value = mock_response
        generator.openai_client = mock_client
    
    # 准备失败诊断
    failure_diagnosis = {
        'root_cause': '物体在抓取点因摩擦力不足而滑落',
        'symptoms': ['物体滑落', '抓取力不足'],
        'suggested_fix': '增加抓取力或调整抓取位置',
        'confidence': 0.85
    }
    
    # 使用模拟
    with patch.object(generator, '_call_direct_openai') as mock_call:
        mock_call.return_value = [
            {
                "meta_instruction": "carefully slide the object to the edge",
                "reasoning": "通过滑动避免摩擦力不足",
                "expected_outcome": "物体移动到边缘，更容易抓取",
                "confidence": 0.85
            }
        ]
        
        candidates = generator.generate_meta_instructions(
            task_description="pick up the cup",
            failure_diagnosis=failure_diagnosis
        )
        
        assert len(candidates) > 0
        assert 'meta_instruction' in candidates[0]
        assert 'reasoning' in candidates[0]
        assert 'confidence' in candidates[0]


def test_validate_candidates():
    """测试验证候选"""
    generator = MetaInstructionGenerator()
    
    # 有效的候选
    valid_candidates = [
        {
            "meta_instruction": "carefully grasp the object",
            "reasoning": "test",
            "expected_outcome": "test",
            "confidence": 0.8
        }
    ]
    
    validated = generator._validate_candidates(valid_candidates)
    assert len(validated) == 1
    
    # 无效的候选（缺少字段）
    invalid_candidates = [
        {
            "reasoning": "test"
        }
    ]
    
    validated = generator._validate_candidates(invalid_candidates)
    assert len(validated) == 0
    
    # 物理上不可能的候选
    impossible_candidates = [
        {
            "meta_instruction": "turn off gravity and lift the object",
            "reasoning": "test",
            "expected_outcome": "test",
            "confidence": 0.8
        }
    ]
    
    validated = generator._validate_candidates(impossible_candidates)
    # 如果启用了物理检查，应该被过滤掉
    if generator.enable_physics_check:
        assert len(validated) == 0


def test_check_physics_feasibility():
    """测试物理可行性检查"""
    generator = MetaInstructionGenerator()
    
    # 可行的指令
    assert generator._check_physics_feasibility("carefully grasp the object") == True
    assert generator._check_physics_feasibility("slide the object to the edge") == True
    
    # 不可行的指令
    assert generator._check_physics_feasibility("turn off gravity") == False
    assert generator._check_physics_feasibility("disable physics and lift") == False


def test_generate_single_meta_instruction():
    """测试生成单个最佳元指令"""
    generator = MetaInstructionGenerator()
    
    failure_diagnosis = {
        'root_cause': '物体滑落',
        'symptoms': [],
        'suggested_fix': '增加抓取力',
        'confidence': 0.8
    }
    
    with patch.object(generator, 'generate_meta_instructions') as mock_gen:
        mock_gen.return_value = [
            {
                "meta_instruction": "test instruction",
                "confidence": 0.9
            }
        ]
        
        result = generator.generate_single_meta_instruction(
            task_description="pick up the cup",
            failure_diagnosis=failure_diagnosis
        )
        
        assert result is not None
        assert result['meta_instruction'] == "test instruction"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

