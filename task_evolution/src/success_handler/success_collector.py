"""
成功数据收集模块

收集成功执行时的数据，用于创建Learning Contract。
"""

from typing import Dict, Any, Optional, List
from pathlib import Path
import numpy as np
from src.utils.config import Config
from src.utils.logger import get_logger
from src.utils.file_io import ensure_dir, save_dict_to_json

logger = get_logger()


class SuccessCollector:
    """成功数据收集器，收集成功执行时的数据"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化成功数据收集器
        
        Args:
            config: 配置对象
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        self.successes_dir = Path(config.get("paths.successes_dir", "data/successes"))
        ensure_dir(self.successes_dir)
    
    def collect_success_data(
        self,
        task_description: str,
        execution_result: Dict[str, Any],
        meta_instruction: Optional[str] = None,
        video_path: Optional[str] = None,
        images: Optional[List[np.ndarray]] = None,
        proprioceptive_data: Optional[Dict[str, Any]] = None,
        log_data: Optional[Dict[str, Any]] = None,
        additional_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        收集成功数据
        
        Args:
            task_description: 任务描述（原始或Meta-Instruction）
            execution_result: 执行结果字典
            meta_instruction: 如果使用了Meta-Instruction，记录它
            video_path: 视频文件路径（可选）
            images: 图像列表（可选）
            proprioceptive_data: 本体感觉数据（可选）
            log_data: 日志数据（可选）
            additional_info: 额外信息（可选）
        
        Returns:
            成功数据字典
        """
        success_data = {
            'task_description': task_description,
            'meta_instruction': meta_instruction,  # 如果使用了Meta-Instruction
            'execution_result': execution_result,
            'video_path': video_path,
            'images': images if images else [],
            'proprioceptive_data': proprioceptive_data if proprioceptive_data else {},
            'log_data': log_data if log_data else {},
            'additional_info': additional_info if additional_info else {},
            'timestamp': self._get_timestamp(),
            'success': True,  # 明确标记为成功
        }
        
        return success_data
    
    def save_success_data(
        self,
        success_data: Dict[str, Any],
        success_id: Optional[str] = None
    ) -> Optional[Path]:
        """
        保存成功数据到文件
        
        Args:
            success_data: 成功数据字典
            success_id: 成功ID，如果为None则自动生成
        
        Returns:
            保存的文件路径，如果失败返回None
        """
        try:
            if success_id is None:
                success_id = self._generate_success_id()
            
            # 创建成功数据目录
            success_dir = self.successes_dir / success_id
            ensure_dir(success_dir)
            
            # 保存主要数据（不包含图像，图像单独保存）
            save_data = success_data.copy()
            
            # 如果有图像，保存图像文件
            if 'images' in save_data and save_data['images']:
                image_paths = []
                for i, image in enumerate(save_data['images']):
                    image_path = success_dir / f"image_{i:04d}.png"
                    from src.utils.file_io import save_image
                    if save_image(image, image_path):
                        image_paths.append(str(image_path))
                
                # 替换图像列表为路径列表
                save_data['images'] = image_paths
            
            # 保存JSON数据（需要转换numpy类型）
            # 转换numpy类型为Python原生类型
            save_data_serializable = self._convert_to_serializable(save_data)
            json_path = success_dir / "success_data.json"
            if save_dict_to_json(save_data_serializable, json_path):
                logger.info(f"成功数据已保存: {json_path}")
                return json_path
            else:
                logger.error(f"保存成功数据失败: {json_path}")
                return None
        
        except Exception as e:
            logger.exception(f"保存成功数据时出错: {e}")
            return None
    
    def _generate_success_id(self) -> str:
        """
        生成成功ID
        
        Returns:
            成功ID字符串
        """
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return f"success_{timestamp}"
    
    def _get_timestamp(self) -> str:
        """获取时间戳"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def _convert_to_serializable(self, obj):
        """转换对象为JSON可序列化格式"""
        import numpy as np
        
        if isinstance(obj, dict):
            return {k: self._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, np.generic):
            return obj.item()
        else:
            return obj

