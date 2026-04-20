"""
失败数据收集模块

收集失败时的多模态数据（视频、图像、本体感觉数据、日志等）。
"""

from typing import Dict, Any, Optional, List
from pathlib import Path
import numpy as np
from src.utils.config import Config
from src.utils.logger import get_logger
from src.utils.file_io import ensure_dir, save_dict_to_json
from src.utils.validation import validate_failure_data

logger = get_logger()


class FailureCollector:
    """失败数据收集器，收集失败时的多模态数据"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化失败数据收集器
        
        Args:
            config: 配置对象
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        self.failures_dir = Path(config.get("paths.failures_dir", "data/failures"))
        ensure_dir(self.failures_dir)
    
    def collect_failure_data(
        self,
        task_description: str,
        execution_result: Dict[str, Any],
        video_path: Optional[str] = None,
        images: Optional[List[np.ndarray]] = None,
        proprioceptive_data: Optional[Dict[str, Any]] = None,
        log_data: Optional[Dict[str, Any]] = None,
        additional_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        收集失败数据
        
        Args:
            task_description: 任务描述
            execution_result: 执行结果字典
            video_path: 视频文件路径（可选）
            images: 图像列表（可选）
            proprioceptive_data: 本体感觉数据（可选）
            log_data: 日志数据（可选）
            additional_info: 额外信息（可选）
        
        Returns:
            失败数据字典
        """
        failure_data = {
            'task_description': task_description,
            'execution_result': execution_result,
            'video_path': video_path,
            'images': images if images else [],
            'proprioceptive_data': proprioceptive_data if proprioceptive_data else {},
            'log_data': log_data if log_data else {},
            'additional_info': additional_info if additional_info else {},
            'timestamp': self._get_timestamp(),
        }
        
        # 验证数据格式
        if not validate_failure_data(failure_data):
            logger.warning("失败数据格式验证失败，但继续保存")
        
        return failure_data
    
    def save_failure_data(
        self,
        failure_data: Dict[str, Any],
        failure_id: Optional[str] = None
    ) -> Optional[Path]:
        """
        保存失败数据到文件
        
        Args:
            failure_data: 失败数据字典
            failure_id: 失败ID，如果为None则自动生成
        
        Returns:
            保存的文件路径，如果失败返回None
        """
        try:
            if failure_id is None:
                failure_id = self._generate_failure_id()
            
            # 创建失败数据目录
            failure_dir = self.failures_dir / failure_id
            ensure_dir(failure_dir)
            
            # 保存主要数据（不包含图像，图像单独保存）
            save_data = failure_data.copy()
            
            # 如果有图像，保存图像文件
            if 'images' in save_data and save_data['images']:
                image_paths = []
                for i, image in enumerate(save_data['images']):
                    image_path = failure_dir / f"image_{i:04d}.png"
                    from src.utils.file_io import save_image
                    if save_image(image, image_path):
                        image_paths.append(str(image_path))
                
                # 替换图像列表为路径列表
                save_data['images'] = image_paths
            
            # 保存JSON数据
            json_path = failure_dir / "failure_data.json"
            if save_dict_to_json(save_data, json_path):
                logger.info(f"失败数据已保存: {json_path}")
                return json_path
            else:
                logger.error(f"保存失败数据失败: {json_path}")
                return None
        
        except Exception as e:
            logger.exception(f"保存失败数据时出错: {e}")
            return None
    
    def _generate_failure_id(self) -> str:
        """
        生成失败ID
        
        Returns:
            失败ID字符串
        """
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return f"failure_{timestamp}"
    
    def _get_timestamp(self) -> str:
        """获取时间戳"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def load_failure_data(self, failure_id: str) -> Optional[Dict[str, Any]]:
        """
        加载失败数据
        
        Args:
            failure_id: 失败ID
        
        Returns:
            失败数据字典，如果失败返回None
        """
        try:
            failure_dir = self.failures_dir / failure_id
            json_path = failure_dir / "failure_data.json"
            
            if not json_path.exists():
                logger.warning(f"失败数据文件不存在: {json_path}")
                return None
            
            from src.utils.file_io import load_dict_from_json
            failure_data = load_dict_from_json(json_path)
            
            # 加载图像
            if 'images' in failure_data and isinstance(failure_data['images'], list):
                image_paths = failure_data['images']
                images = []
                for img_path in image_paths:
                    from src.utils.file_io import load_image
                    img = load_image(img_path)
                    if img is not None:
                        images.append(np.array(img))
                failure_data['images'] = images
            
            return failure_data
        
        except Exception as e:
            logger.exception(f"加载失败数据时出错: {e}")
            return None

