"""
配置管理模块与ManiAgent集成的测试
"""

import pytest
import tempfile
import yaml
import os
from pathlib import Path
from src.utils.config import Config, load_config


def test_load_controller_config():
    """测试加载Controller配置"""
    config = Config(load_maniagent=True)
    controller_config = config.get_maniagent_controller_config()
    
    assert controller_config is not None
    assert "openai" in controller_config
    assert "detection_service" in controller_config
    assert "prompt_service" in controller_config
    
    # 检查OpenAI配置
    openai_config = controller_config["openai"]
    assert "api_key" in openai_config
    assert "base_url" in openai_config
    assert "model" in openai_config


def test_get_controller_url():
    """测试获取Controller URL"""
    config = Config(load_maniagent=True)
    url = config.get_controller_url()
    assert url == "http://localhost:9500"
    assert url.startswith("http://")


def test_get_detector_url():
    """测试获取Detector URL"""
    config = Config(load_maniagent=True)
    url = config.get_detector_url()
    assert url.startswith("http://")
    assert "4399" in url or "localhost" in url


def test_get_prompt_manager_url():
    """测试获取Prompt Manager URL"""
    config = Config(load_maniagent=True)
    url = config.get_prompt_manager_url()
    assert url.startswith("http://")
    assert "4599" in url or "localhost" in url


def test_get_openai_config():
    """测试获取OpenAI配置"""
    config = Config(load_maniagent=True)
    openai_config = config.get_openai_config()
    
    assert "api_key" in openai_config
    assert "base_url" in openai_config
    assert "model" in openai_config
    assert "model_detect" in openai_config


def test_environment_variable_integration():
    """测试环境变量集成"""
    # 保存原始值
    original_key = os.getenv('OPENAI_API_KEY')
    original_url = os.getenv('OPENAI_BASE_URL')
    
    try:
        # 设置测试环境变量
        os.environ['OPENAI_API_KEY'] = 'test_key_123'
        os.environ['OPENAI_BASE_URL'] = 'https://test.example.com/v1'
        
        # 重新加载配置
        config = Config(load_maniagent=True)
        openai_config = config.get_openai_config()
        
        # 验证环境变量被正确读取
        assert openai_config["api_key"] == 'test_key_123'
        assert openai_config["base_url"] == 'https://test.example.com/v1'
    finally:
        # 恢复原始值
        if original_key:
            os.environ['OPENAI_API_KEY'] = original_key
        elif 'OPENAI_API_KEY' in os.environ:
            del os.environ['OPENAI_API_KEY']
        
        if original_url:
            os.environ['OPENAI_BASE_URL'] = original_url
        elif 'OPENAI_BASE_URL' in os.environ:
            del os.environ['OPENAI_BASE_URL']


def test_evaluation_config_loading():
    """测试Evaluation配置加载"""
    config = Config(load_maniagent=True)
    eval_config = config.get_maniagent_evaluation_config()
    
    # 如果evaluation配置文件存在，应该能加载
    # 如果不存在，返回None也是正常的
    if eval_config is not None:
        # 验证是OmegaConf对象
        from omegaconf import DictConfig
        assert isinstance(eval_config, DictConfig)
        # 检查一些常见的配置项
        assert hasattr(eval_config, 'get') or hasattr(eval_config, 'policy_model')


def test_config_without_maniagent():
    """测试不加载ManiAgent配置的情况"""
    config = Config(load_maniagent=False)
    
    # 应该能正常访问自己的配置
    assert config._config is not None
    
    # ManiAgent配置应该为None
    assert config._maniagent_config is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

