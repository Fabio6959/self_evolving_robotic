"""
配置管理模块

这是第一个实现的功能模块，用于管理项目配置。
支持与ManiAgent项目的配置系统集成。
"""

from pathlib import Path
from typing import Any, Dict, Optional
import os
import sys
import yaml
from omegaconf import OmegaConf, DictConfig

# 添加ManiAgent项目路径到sys.path
MANIAGENT_ROOT = Path(__file__).parent.parent.parent.parent
if str(MANIAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(MANIAGENT_ROOT))


class Config:
    """配置管理类，支持与ManiAgent集成"""
    
    def __init__(self, config_path: Optional[str] = None, 
                 load_maniagent: bool = True):
        """
        初始化配置
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认配置
            load_maniagent: 是否加载ManiAgent的配置（Controller和Evaluation）
        """
        if config_path is None:
            config_path = self._get_default_config_path()
        
        self.config_path = Path(config_path)
        self._config: DictConfig = self._load_config()
        
        self.enable_task_evolution_loop = self.get("ablation_study.enable_task_evolution_loop", True)
        self.enable_skill_graph_save = self.get("ablation_study.enable_skill_graph_save", True)
        self.enable_skill_graph_load = self.get("ablation_study.enable_skill_graph_load", True)
        
        self._maniagent_config: Optional[Dict[str, Any]] = None
        if load_maniagent:
            self._load_maniagent_config()
    
    def _get_default_config_path(self) -> Path:
        """获取默认配置文件路径"""
        project_root = Path(__file__).parent.parent.parent
        return project_root / "configs" / "default_config.yaml"
    
    def _load_config(self) -> DictConfig:
        """加载配置文件"""
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"配置文件不存在: {self.config_path}"
            )
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        return OmegaConf.create(config_dict)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            key: 配置键，支持点号分隔的嵌套键（如 "logging.level"）
            default: 默认值
        
        Returns:
            配置值
        """
        try:
            return OmegaConf.select(self._config, key, default=default)
        except Exception:
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        设置配置值
        
        Args:
            key: 配置键
            value: 配置值
        """
        # OmegaConf 2.x 使用 OmegaConf.set()，但需要确保结构存在
        # 如果键不存在，需要先创建路径
        keys = key.split('.')
        current = self._config
        
        # 创建嵌套结构（如果需要）
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        
        # 设置最终值
        current[keys[-1]] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return OmegaConf.to_container(self._config, resolve=True)
    
    def __getitem__(self, key: str) -> Any:
        """支持字典式访问"""
        return self.get(key)
    
    def __setitem__(self, key: str, value: Any) -> None:
        """支持字典式设置"""
        self.set(key, value)
    
    def _load_maniagent_config(self) -> None:
        """加载ManiAgent的配置（Controller和Evaluation）"""
        self._maniagent_config = {
            "controller": self._load_controller_config(),
            "evaluation": self._load_evaluation_config()
        }
    
    def _load_controller_config(self) -> Dict[str, Any]:
        """
        加载ManiAgent Controller的配置
        
        Controller配置从环境变量和默认值读取
        """
        return {
            "openai": {
                "api_key": os.getenv('OPENAI_API_KEY'),
                "base_url": os.getenv('OPENAI_BASE_URL', "https://api.openai.com/v1"),
                "model": "gpt-5-2025-08-07",
                "model_detect": "gpt-5-2025-08-07"
            },
            "use_cache": False,
            "detection_service": {
                "host": "localhost",
                "port": 4399
            },
            "prompt_service": {
                "host": "localhost",
                "port": 4599
            },
            "grasper_service": {
                "host": "localhost",
                "port": 4499
            },
            "action_correct_service": {
                "host": "localhost",
                "port": 4699
            },
            "judger_service": {
                "host": "localhost",
                "port": 4799
            }
        }
    
    def _load_evaluation_config(self) -> Optional[DictConfig]:
        """
        加载ManiAgent Evaluation的配置
        
        尝试从默认路径加载evaluation配置文件
        """
        eval_config_paths = [
            MANIAGENT_ROOT / "benchmark" / "evaluation" / "configs" / "simpler" / "example_simpler.yaml",
            MANIAGENT_ROOT / "benchmark" / "evaluation" / "configs" / "simpler" / "base_config.yaml"
        ]
        
        for config_path in eval_config_paths:
            if config_path.exists():
                try:
                    return OmegaConf.load(str(config_path))
                except Exception as e:
                    print(f"Warning: Failed to load evaluation config from {config_path}: {e}")
        
        return None
    
    def get_maniagent_controller_config(self) -> Dict[str, Any]:
        """
        获取ManiAgent Controller的配置
        
        Returns:
            Controller配置字典
        """
        if self._maniagent_config is None:
            self._load_maniagent_config()
        return self._maniagent_config["controller"]
    
    def get_maniagent_evaluation_config(self) -> Optional[DictConfig]:
        """
        获取ManiAgent Evaluation的配置
        
        Returns:
            Evaluation配置（OmegaConf对象），如果不存在则返回None
        """
        if self._maniagent_config is None:
            self._load_maniagent_config()
        return self._maniagent_config["evaluation"]
    
    def get_controller_url(self) -> str:
        """获取Controller服务的URL"""
        controller_config = self.get_maniagent_controller_config()
        # Controller默认运行在9500端口
        return f"http://localhost:9500"
    
    def get_detector_url(self) -> str:
        """获取Detector服务的URL"""
        controller_config = self.get_maniagent_controller_config()
        det = controller_config["detection_service"]
        return f"http://{det['host']}:{det['port']}"
    
    def get_prompt_manager_url(self) -> str:
        """获取Prompt Manager服务的URL"""
        controller_config = self.get_maniagent_controller_config()
        prompt = controller_config["prompt_service"]
        return f"http://{prompt['host']}:{prompt['port']}"
    
    def get_openai_config(self) -> Dict[str, Any]:
        """获取OpenAI配置（API key, base_url, model等）"""
        controller_config = self.get_maniagent_controller_config()
        return controller_config["openai"]


def load_config(config_path: Optional[str] = None) -> Config:
    """
    加载配置的便捷函数
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        Config实例
    """
    return Config(config_path)

