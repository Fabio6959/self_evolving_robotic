"""
ManiAgent Controller客户端集成模块

提供与ManiAgent Controller的实际集成，用于执行任务。
"""

from typing import Dict, Any, Optional, List
import requests
import json
from pathlib import Path
import numpy as np
from PIL import Image
import io
import base64
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger()


class ControllerClient:
    """ManiAgent Controller客户端，用于执行任务"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化Controller客户端
        
        Args:
            config: 配置对象
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        self.controller_url = config.get_controller_url()
        self.timeout = config.get("integration.controller_timeout", 300.0)
    
    def execute_task(
        self,
        task_description: str,
        scene_info: Optional[Dict[str, Any]] = None,
        images: Optional[Dict[str, np.ndarray]] = None,
        depth_images: Optional[Dict[str, np.ndarray]] = None,
        camera_params: Optional[Dict[str, Any]] = None,
        task_type: str = "default",
        use_cache: bool = False
    ) -> Dict[str, Any]:
        """
        执行任务（通过Controller API）
        
        这是主要接口，用于执行任务并返回结果。
        
        Args:
            task_description: 任务描述
            scene_info: 场景信息（包含检测到的对象等）
            images: RGB图像字典 {camera_name: image_array}
            depth_images: 深度图像字典 {camera_name: depth_array}（可选）
            camera_params: 相机参数（可选）
            task_type: 任务类型
            use_cache: 是否使用缓存
        
        Returns:
            执行结果字典，包含：
                - success: 是否成功（根据执行结果判断）
                - execution_result: 执行结果详情
                - control_plan: 控制计划
                - response: 动作序列
                - metadata: 元数据
        """
        try:
            # 方法1: 如果有图像，使用/process_frame接口
            if images:
                return self._execute_with_images(
                    task_description=task_description,
                    scene_info=scene_info,
                    images=images,
                    depth_images=depth_images,
                    camera_params=camera_params,
                    task_type=task_type,
                    use_cache=use_cache
                )
            else:
                # 方法2: 如果没有图像，使用简化的控制序列生成
                return self._execute_without_images(
                    task_description=task_description,
                    scene_info=scene_info or {},
                    task_type=task_type,
                    use_cache=use_cache
                )
        
        except Exception as e:
            logger.exception(f"执行任务时出错: {e}")
            return {
                'success': False,
                'error': str(e),
                'execution_result': {
                    'task_description': task_description,
                    'error': str(e)
                }
            }
    
    def _execute_with_images(
        self,
        task_description: str,
        scene_info: Optional[Dict[str, Any]],
        images: Dict[str, np.ndarray],
        depth_images: Optional[Dict[str, np.ndarray]] = None,
        camera_params: Optional[Dict[str, Any]] = None,
        task_type: str = "default",
        use_cache: bool = False
    ) -> Dict[str, Any]:
        """
        通过/process_frame接口执行任务（需要图像）
        
        Args:
            task_description: 任务描述
            scene_info: 场景信息
            images: RGB图像字典
            depth_images: 深度图像字典
            camera_params: 相机参数
            task_type: 任务类型
            use_cache: 是否使用缓存
        
        Returns:
            执行结果字典
        """
        try:
            # 准备multipart/form-data请求
            files = {}
            form_data = {
                'text': task_description,
                'task_type': task_type,
                'use_cache': str(use_cache).lower(),
                'recording_state': 'idle'
            }
            
            # 添加RGB图像
            # 注意：Controller使用request.files.getlist('image')，所以多个图像可以用相同的键
            # requests库需要将多个同名文件作为元组列表传递
            image_file_list = []
            for camera_name, image_array in images.items():
                # 转换numpy数组为PIL Image
                if isinstance(image_array, np.ndarray):
                    if image_array.dtype != np.uint8:
                        # 归一化到0-255
                        image_array = (image_array * 255).astype(np.uint8)
                    
                    # 处理不同的图像格式
                    if len(image_array.shape) == 3:
                        pil_image = Image.fromarray(image_array)
                    else:
                        logger.warning(f"图像格式不支持: {image_array.shape}")
                        continue
                else:
                    pil_image = image_array
                
                # 保存到BytesIO
                img_buffer = io.BytesIO()
                pil_image.save(img_buffer, format='PNG')
                img_buffer.seek(0)
                
                # 添加到文件列表
                image_file_list.append((f'image', (f'{camera_name}.png', img_buffer, 'image/png')))
            
            # 添加深度图像（如果有）
            depth_file_list = []
            if depth_images:
                import pickle
                for camera_name, depth_array in depth_images.items():
                    depth_buffer = io.BytesIO()
                    pickle.dump(depth_array, depth_buffer)
                    depth_buffer.seek(0)
                    depth_file_list.append((f'depth', (f'{camera_name}_depth.pkl', depth_buffer, 'application/octet-stream')))
            
            # 合并所有文件（使用列表以支持多个同名文件）
            files = image_file_list + depth_file_list
            
            # 添加相机参数（如果有）
            if camera_params:
                form_data['camera_params'] = json.dumps(camera_params)
            
            # 发送请求
            response = requests.post(
                f"{self.controller_url}/process_frame",
                files=files,
                data=form_data,
                timeout=self.timeout
            )
            
            if response.status_code != 200:
                error_msg = response.text
                logger.error(f"Controller返回错误: {error_msg}")
                return {
                    'success': False,
                    'error': f"Controller API错误: {error_msg}",
                    'execution_result': {
                        'task_description': task_description,
                        'error': error_msg
                    }
                }
            
            result = response.json()
            
            # 解析结果
            return self._parse_controller_response(result, task_description)
        
        except Exception as e:
            logger.exception(f"通过图像接口执行任务时出错: {e}")
            raise
    
    def _execute_without_images(
        self,
        task_description: str,
        scene_info: Dict[str, Any],
        task_type: str = "default",
        use_cache: bool = False
    ) -> Dict[str, Any]:
        """
        执行任务（不需要图像，直接生成控制序列）
        
        这个方法通过调用Controller的内部逻辑来生成控制序列。
        注意：这需要Controller服务运行，并且我们通过HTTP调用。
        
        Args:
            task_description: 任务描述
            scene_info: 场景信息
            task_type: 任务类型
            use_cache: 是否使用缓存
        
        Returns:
            执行结果字典
        """
        try:
            # 注意：Controller没有直接的API来只生成控制序列而不需要图像
            # 所以我们创建一个简化的场景信息，然后调用Controller
            
            # 实际上，如果没有图像，我们可能需要通过其他方式
            # 这里我们返回一个提示，说明需要图像
            logger.warning("执行任务需要图像数据，但未提供图像")
            
            return {
                'success': False,
                'error': 'images_required',
                'execution_result': {
                    'task_description': task_description,
                    'error': 'Controller执行任务需要图像数据，请提供images参数'
                },
                'message': '请使用execute_task()方法并提供images参数'
            }
        
        except Exception as e:
            logger.exception(f"执行任务时出错: {e}")
            raise
    
    def _parse_controller_response(
        self,
        controller_response: Dict[str, Any],
        task_description: str
    ) -> Dict[str, Any]:
        """
        解析Controller返回的响应
        
        Args:
            controller_response: Controller的响应字典
            task_description: 原始任务描述
        
        Returns:
            标准化的执行结果字典
        """
        try:
            # Controller返回的格式
            status = controller_response.get('status', 'unknown')
            control_plan = controller_response.get('control_plan', {})
            response_actions = controller_response.get('response', [])
            metadata = controller_response.get('metadata', {})
            
            # 判断是否成功（根据动作序列是否为空）
            # 注意：实际的success应该由evaluation来判断
            # 这里我们只是检查是否有有效的动作序列
            has_valid_actions = (
                response_actions is not None and 
                len(response_actions) > 0 and
                response_actions != []
            )
            
            execution_result = {
                'task_description': task_description,
                'status': status,
                'control_plan': control_plan,
                'actions': response_actions,
                'metadata': metadata,
                'has_valid_actions': has_valid_actions
            }
            
            # 注意：这里的success只是表示Controller成功生成了计划
            # 实际的执行成功需要由evaluation来判断
            return {
                'success': has_valid_actions and status == 'success',
                'execution_result': execution_result,
                'control_plan': control_plan,
                'response': response_actions,
                'metadata': metadata
            }
        
        except Exception as e:
            logger.exception(f"解析Controller响应时出错: {e}")
            return {
                'success': False,
                'error': f"解析响应失败: {e}",
                'execution_result': {
                    'task_description': task_description,
                    'error': str(e)
                }
            }
    
    def check_health(self) -> Dict[str, Any]:
        """
        检查Controller服务健康状态
        
        Returns:
            健康状态字典
        """
        try:
            response = requests.get(
                f"{self.controller_url}/health",
                timeout=10.0
            )
            
            if response.status_code == 200:
                return {
                    'status': 'healthy',
                    'details': response.json()
                }
            else:
                return {
                    'status': 'unhealthy',
                    'error': f"HTTP {response.status_code}"
                }
        
        except Exception as e:
            logger.warning(f"检查Controller健康状态失败: {e}")
            return {
                'status': 'unreachable',
                'error': str(e)
            }

