"""
文件I/O工具模块

提供文件读写功能，与ManiAgent的数据格式兼容。
"""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np
from PIL import Image
import io
from src.utils.logger import get_logger

logger = get_logger()


def save_dict_to_json(data: dict, file_path: Union[str, Path], 
                     indent: int = 4, ensure_ascii: bool = False) -> bool:
    """
    保存字典到JSON文件（与ManiAgent Controller兼容）
    
    Args:
        data: 要保存的字典
        file_path: 文件路径
        indent: JSON缩进空格数，0表示不格式化
        ensure_ascii: 是否确保ASCII编码（False保留非ASCII字符如中文）
    
    Returns:
        True如果保存成功，False否则
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(
                data,
                f,
                indent=indent,
                ensure_ascii=ensure_ascii,
                sort_keys=False  # 不排序键，保持原始顺序
            )
        logger.debug(f"字典已保存到: {file_path}")
        return True
    
    except TypeError as e:
        logger.error(f"保存失败: 字典包含JSON不支持的数据类型 - {e}")
    except PermissionError:
        logger.error(f"保存失败: 无权限写入文件 {file_path}")
    except Exception as e:
        logger.error(f"保存失败: 未知错误 - {e}")
    
    return False


def load_dict_from_json(file_path: Union[str, Path], 
                        default: Optional[dict] = None) -> dict:
    """
    从JSON文件加载数据并转换为字典（与ManiAgent Controller兼容）
    
    Args:
        file_path: JSON文件路径
        default: 如果文件不存在或读取失败时的默认值（默认为空字典）
    
    Returns:
        如果加载成功返回字典，否则返回default
    """
    if default is None:
        default = {}
    
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            logger.warning(f"文件不存在: {file_path}")
            return default
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, dict):
            logger.warning(f"JSON文件内容不是字典类型: {file_path}")
            return default
        
        logger.debug(f"从文件加载字典: {file_path}")
        return data
    
    except json.JSONDecodeError as e:
        logger.error(f"加载失败: JSON格式错误 - {e}")
    except PermissionError:
        logger.error(f"加载失败: 无权限读取文件 {file_path}")
    except Exception as e:
        logger.error(f"加载失败: 未知错误 - {e}")
    
    return default


def save_pickle(data: Any, file_path: Union[str, Path]) -> bool:
    """
    保存数据到pickle文件
    
    Args:
        data: 要保存的数据（可以是任意Python对象）
        file_path: 文件路径
    
    Returns:
        True如果保存成功，False否则
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.debug(f"数据已保存到pickle文件: {file_path}")
        return True
    except Exception as e:
        logger.error(f"保存pickle文件失败: {e}")
        return False


def load_pickle(file_path: Union[str, Path], default: Any = None) -> Any:
    """
    从pickle文件加载数据
    
    Args:
        file_path: pickle文件路径
        default: 如果加载失败时的默认值
    
    Returns:
        加载的数据，如果失败返回default
    """
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            logger.warning(f"pickle文件不存在: {file_path}")
            return default
        
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        logger.debug(f"从pickle文件加载数据: {file_path}")
        return data
    except Exception as e:
        logger.error(f"加载pickle文件失败: {e}")
        return default


def save_image(image: Union[np.ndarray, Image.Image], 
               file_path: Union[str, Path], 
               format: str = 'PNG') -> bool:
    """
    保存图像到文件
    
    Args:
        image: 图像数据（numpy数组或PIL Image）
        file_path: 保存路径
        format: 图像格式（PNG, JPEG等）
    
    Returns:
        True如果保存成功，False否则
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 如果是numpy数组，转换为PIL Image
        if isinstance(image, np.ndarray):
            # 处理不同的数组形状
            if image.dtype != np.uint8:
                # 归一化到0-255
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            
            # 处理RGB/RGBA/灰度图
            if len(image.shape) == 2:
                # 灰度图
                pil_image = Image.fromarray(image, mode='L')
            elif len(image.shape) == 3:
                if image.shape[2] == 3:
                    pil_image = Image.fromarray(image, mode='RGB')
                elif image.shape[2] == 4:
                    pil_image = Image.fromarray(image, mode='RGBA')
                else:
                    raise ValueError(f"不支持的图像通道数: {image.shape[2]}")
            else:
                raise ValueError(f"不支持的图像形状: {image.shape}")
        elif isinstance(image, Image.Image):
            pil_image = image
        else:
            raise TypeError(f"不支持的图像类型: {type(image)}")
        
        pil_image.save(file_path, format=format)
        logger.debug(f"图像已保存: {file_path}")
        return True
    
    except Exception as e:
        logger.error(f"保存图像失败: {e}")
        return False


def load_image(file_path: Union[str, Path]) -> Optional[Image.Image]:
    """
    从文件加载图像
    
    Args:
        file_path: 图像文件路径
    
    Returns:
        PIL Image对象，如果失败返回None
    """
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            logger.warning(f"图像文件不存在: {file_path}")
            return None
        
        image = Image.open(file_path)
        logger.debug(f"图像已加载: {file_path}")
        return image
    
    except Exception as e:
        logger.error(f"加载图像失败: {e}")
        return None


def image_to_base64(image: Union[np.ndarray, Image.Image], 
                    format: str = 'PNG') -> Optional[str]:
    """
    将图像转换为base64编码字符串（用于API传输）
    
    Args:
        image: 图像数据
        format: 图像格式
    
    Returns:
        base64编码的字符串，如果失败返回None
    """
    try:
        import base64
        
        # 转换为PIL Image
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            
            if len(image.shape) == 2:
                pil_image = Image.fromarray(image, mode='L')
            elif len(image.shape) == 3:
                if image.shape[2] == 3:
                    pil_image = Image.fromarray(image, mode='RGB')
                elif image.shape[2] == 4:
                    pil_image = Image.fromarray(image, mode='RGBA')
                else:
                    raise ValueError(f"不支持的图像通道数: {image.shape[2]}")
        elif isinstance(image, Image.Image):
            pil_image = image
        else:
            raise TypeError(f"不支持的图像类型: {type(image)}")
        
        # 转换为base64
        buffer = io.BytesIO()
        pil_image.save(buffer, format=format)
        img_bytes = buffer.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        
        return img_base64
    
    except Exception as e:
        logger.error(f"图像转base64失败: {e}")
        return None


def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """
    确保目录存在，如果不存在则创建
    
    Args:
        dir_path: 目录路径
    
    Returns:
        Path对象
    """
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path

