"""
日志系统模块的测试
"""

import pytest
import tempfile
import yaml
from pathlib import Path
from src.utils.config import Config
from src.utils.logger import TaskEvolutionLogger, get_logger, setup_logging


def test_logger_initialization():
    """测试日志系统初始化"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {
            'logging': {
                'level': 'DEBUG',
                'format': '{time} | {level} | {message}',
                'file': 'test_logs/test.log'
            }
        }
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        logger = TaskEvolutionLogger(config)
        
        assert logger is not None
        assert logger.config is not None
        assert logger.logger is not None
    finally:
        Path(config_path).unlink()


def test_logger_with_default_config():
    """测试使用默认配置初始化日志系统"""
    try:
        logger = TaskEvolutionLogger()
        assert logger is not None
        assert logger.logger is not None
    except FileNotFoundError:
        # 如果默认配置文件不存在，这是预期的
        pytest.skip("默认配置文件不存在，跳过此测试")


def test_logger_methods():
    """测试日志记录方法"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {
            'logging': {
                'level': 'DEBUG',
                'format': '{time} | {level} | {message}',
                'file': 'test_logs/test.log'
            }
        }
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        logger = TaskEvolutionLogger(config)
        
        # 测试各种日志级别（不应该抛出异常）
        logger.debug("Debug message")
        logger.info("Info message")
        logger.warning("Warning message")
        logger.error("Error message")
        logger.critical("Critical message")
        
        # 测试异常记录
        try:
            raise ValueError("Test exception")
        except Exception:
            logger.exception("Exception occurred")
        
        assert True  # 如果到这里说明没有异常
    finally:
        Path(config_path).unlink()


def test_get_logger_singleton():
    """测试get_logger单例模式"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {
            'logging': {
                'level': 'INFO',
                'format': '{time} | {level} | {message}',
                'file': 'test_logs/test.log'
            }
        }
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        
        # 第一次调用
        logger1 = get_logger(config)
        assert logger1 is not None
        
        # 第二次调用应该返回同一个实例
        logger2 = get_logger()
        assert logger1 is logger2
    finally:
        Path(config_path).unlink()


def test_setup_logging():
    """测试setup_logging便捷函数"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {
            'logging': {
                'level': 'INFO',
                'format': '{time} | {level} | {message}',
                'file': 'test_logs/test.log'
            }
        }
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        logger = setup_logging(config)
        
        assert logger is not None
        assert isinstance(logger, TaskEvolutionLogger)
    finally:
        Path(config_path).unlink()


def test_log_file_creation():
    """测试日志文件创建"""
    import os
    import shutil
    
    log_dir = Path("test_logs_logger")
    log_file = log_dir / "test.log"
    
    try:
        # 清理旧文件
        if log_dir.exists():
            shutil.rmtree(log_dir)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            test_config = {
                'logging': {
                    'level': 'INFO',
                    'format': '{time} | {level} | {message}',
                    'file': str(log_file)
                }
            }
            yaml.dump(test_config, f)
            config_path = f.name
        
        try:
            config = Config(config_path)
            logger = TaskEvolutionLogger(config)
            
            # 记录一些日志
            logger.info("Test log message")
            logger.warning("Test warning message")
            
            # 检查日志文件是否创建
            assert log_file.exists(), "日志文件应该被创建"
            
            # 检查日志内容
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
                assert "Test log message" in content or "Test warning message" in content
        finally:
            Path(config_path).unlink()
    finally:
        # 清理
        if log_dir.exists():
            shutil.rmtree(log_dir)


def test_log_levels():
    """测试不同日志级别"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {
            'logging': {
                'level': 'WARNING',  # 只记录WARNING及以上级别
                'format': '{time} | {level} | {message}',
                'file': 'test_logs/test.log'
            }
        }
        yaml.dump(test_config, f)
        config_path = f.name
    
    try:
        config = Config(config_path)
        logger = TaskEvolutionLogger(config)
        
        # 这些应该被记录
        logger.warning("Warning message")
        logger.error("Error message")
        
        # DEBUG和INFO级别在WARNING级别下不应该被记录（但不会报错）
        logger.debug("Debug message")
        logger.info("Info message")
        
        assert True  # 如果到这里说明没有异常
    finally:
        Path(config_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

