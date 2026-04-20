"""
配置管理模块的测试

这是第一个测试文件，用于验证配置管理功能。
"""

import pytest
import tempfile
import yaml
from pathlib import Path
from src.utils.config import Config, load_config


def test_config_initialization():
    """测试配置初始化"""
    # 创建临时配置文件
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {
            'project': {
                'name': 'test_project',
                'version': '1.0.0'
            },
            'logging': {
                'level': 'DEBUG'
            }
        }
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        assert config is not None
        assert config.get('project.name') == 'test_project'
        assert config.get('project.version') == '1.0.0'
        assert config.get('logging.level') == 'DEBUG'
    finally:
        Path(config_path).unlink()


def test_config_get_with_default():
    """测试配置获取（带默认值）"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {'project': {'name': 'test'}}
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        # 测试存在的键
        assert config.get('project.name') == 'test'
        # 测试不存在的键（使用默认值）
        assert config.get('project.version', 'unknown') == 'unknown'
        assert config.get('nonexistent.key', 'default') == 'default'
    finally:
        Path(config_path).unlink()


def test_config_set():
    """测试配置设置"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {'project': {'name': 'test'}}
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        # 设置新值
        config.set('project.version', '2.0.0')
        assert config.get('project.version') == '2.0.0'
        
        # 修改现有值
        config.set('project.name', 'updated')
        assert config.get('project.name') == 'updated'
    finally:
        Path(config_path).unlink()


def test_config_dict_access():
    """测试字典式访问"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {'project': {'name': 'test'}}
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        # 测试字典式访问
        assert config['project.name'] == 'test'
        
        # 测试字典式设置
        config['project.version'] = '1.0.0'
        assert config['project.version'] == '1.0.0'
    finally:
        Path(config_path).unlink()


def test_config_to_dict():
    """测试转换为字典"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {
            'project': {'name': 'test', 'version': '1.0.0'},
            'logging': {'level': 'INFO'}
        }
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        config_dict = config.to_dict()
        assert isinstance(config_dict, dict)
        assert config_dict['project']['name'] == 'test'
        assert config_dict['logging']['level'] == 'INFO'
    finally:
        Path(config_path).unlink()


def test_load_config_function():
    """测试load_config便捷函数"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {'project': {'name': 'test'}}
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = load_config(config_path)
        assert isinstance(config, Config)
        assert config.get('project.name') == 'test'
    finally:
        Path(config_path).unlink()


def test_default_config_path():
    """测试默认配置文件路径"""
    # 这个测试需要默认配置文件存在
    # 如果不存在，应该抛出FileNotFoundError
    try:
        config = Config()  # 使用默认路径
        # 如果成功加载，至少应该有一些基本配置
        assert config is not None
    except FileNotFoundError:
        # 如果默认配置文件不存在，这是预期的
        pytest.skip("默认配置文件不存在，跳过此测试")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

