"""
日志系统模块

提供统一的日志管理功能，与ManiAgent项目集成。
支持与ManiAgent的日志系统兼容。
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger
from src.utils.config import Config


class TaskEvolutionLogger:
    """任务演化项目的日志系统，与ManiAgent兼容"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化日志系统
        
        Args:
            config: 配置对象，如果为None则创建默认配置
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """配置日志系统"""
        # 移除默认的logger
        logger.remove()
        
        # 获取日志配置
        log_level = self.config.get("logging.level", "INFO")
        log_format = self.config.get("logging.format", 
                                     "{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")
        log_file = self.config.get("logging.file", "logs/task_evolution.log")
        
        # 如果配置了ManiAgent，可以使用ManiAgent的日志目录
        if self.config.get("maniagent.enabled", False):
            # 尝试使用ManiAgent Controller的日志目录
            maniagent_log_dir = Path(__file__).parent.parent.parent.parent / "controller" / "logs"
            if maniagent_log_dir.exists():
                log_file = str(maniagent_log_dir / "task_evolution.log")
        
        # 创建日志目录
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 添加控制台输出
        logger.add(
            sys.stderr,
            format=log_format,
            level=log_level,
            colorize=True,
            backtrace=True,
            diagnose=True
        )
        
        # 添加文件输出
        logger.add(
            log_file,
            format=log_format,
            level=log_level,
            rotation="10 MB",  # 日志文件大小超过10MB时轮转
            retention="7 days",  # 保留7天的日志
            compression="zip",  # 压缩旧日志
            backtrace=True,
            diagnose=True
        )
        
        # 保存logger实例供外部使用
        self.logger = logger
    
    def get_logger(self):
        """
        获取logger实例
        
        Returns:
            loguru.logger实例
        """
        return self.logger
    
    def debug(self, message: str, *args, **kwargs):
        """记录DEBUG级别日志"""
        self.logger.debug(message, *args, **kwargs)
    
    def info(self, message: str, *args, **kwargs):
        """记录INFO级别日志"""
        self.logger.info(message, *args, **kwargs)
    
    def warning(self, message: str, *args, **kwargs):
        """记录WARNING级别日志"""
        self.logger.warning(message, *args, **kwargs)
    
    def error(self, message: str, *args, **kwargs):
        """记录ERROR级别日志"""
        self.logger.error(message, *args, **kwargs)
    
    def critical(self, message: str, *args, **kwargs):
        """记录CRITICAL级别日志"""
        self.logger.critical(message, *args, **kwargs)
    
    def exception(self, message: str, *args, **kwargs):
        """记录异常信息（ERROR级别，包含堆栈跟踪）"""
        self.logger.exception(message, *args, **kwargs)
    
    def log_maniagent_integration(self, action: str, details: dict = None):
        """
        记录与ManiAgent集成的操作
        
        Args:
            action: 操作名称（如 "call_controller", "read_evaluation_config"）
            details: 详细信息字典
        """
        if details:
            self.info(f"[ManiAgent集成] {action}: {details}")
        else:
            self.info(f"[ManiAgent集成] {action}")


# 全局logger实例
_global_logger: Optional[TaskEvolutionLogger] = None


def get_logger(config: Optional[Config] = None) -> TaskEvolutionLogger:
    """
    获取全局logger实例（单例模式）
    
    Args:
        config: 配置对象，仅在首次调用时使用
    
    Returns:
        TaskEvolutionLogger实例
    """
    global _global_logger
    if _global_logger is None:
        _global_logger = TaskEvolutionLogger(config)
    return _global_logger


def setup_logging(config: Optional[Config] = None) -> TaskEvolutionLogger:
    """
    设置日志系统（便捷函数）
    
    Args:
        config: 配置对象
    
    Returns:
        TaskEvolutionLogger实例
    """
    return get_logger(config)
