"""
Controller集成测试

测试ControllerClient和TaskEvolutionLoop与Controller的集成。
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import json
from src.integration.controller_client import ControllerClient
from src.task_evolution_loop import TaskEvolutionLoop
from src.utils.config import Config


class TestControllerClient(unittest.TestCase):
    """测试ControllerClient"""
    
    def setUp(self):
        """设置测试环境"""
        self.config = Config()
        self.client = ControllerClient(self.config)
    
    @patch('requests.get')
    def test_check_health_success(self, mock_get):
        """测试健康检查成功"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {'status': 'ok'}
        mock_get.return_value = mock_response
        
        result = self.client.check_health()
        
        self.assertEqual(result['status'], 'healthy')
        mock_get.assert_called_once()
    
    @patch('requests.get')
    def test_check_health_failure(self, mock_get):
        """测试健康检查失败"""
        mock_get.side_effect = Exception("Connection error")
        
        result = self.client.check_health()
        
        self.assertEqual(result['status'], 'unreachable')
        self.assertIn('error', result)
    
    @patch('requests.post')
    def test_execute_task_with_images(self, mock_post):
        """测试使用图像执行任务"""
        # 模拟Controller响应
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'status': 'success',
            'control_plan': {'sequence': []},
            'response': [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]],
            'metadata': {'task_type': 'default'}
        }
        mock_post.return_value = mock_response
        
        # 准备测试数据
        images = {
            'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        }
        
        result = self.client.execute_task(
            task_description="pick up the cup",
            scene_info={'objects': []},
            images=images,
            task_type='default'
        )
        
        self.assertTrue(mock_post.called)
        self.assertIn('success', result)
        self.assertIn('execution_result', result)
    
    @patch('requests.post')
    def test_execute_task_api_error(self, mock_post):
        """测试API错误处理"""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_post.return_value = mock_response
        
        images = {
            'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        }
        
        result = self.client.execute_task(
            task_description="pick up the cup",
            scene_info={},
            images=images
        )
        
        self.assertFalse(result['success'])
        self.assertIn('error', result)
    
    def test_execute_task_without_images(self):
        """测试没有图像时的处理"""
        result = self.client.execute_task(
            task_description="pick up the cup",
            scene_info={}
        )
        
        self.assertFalse(result['success'])
        self.assertEqual(result['error'], 'images_required')


class TestTaskEvolutionLoopWithController(unittest.TestCase):
    """测试TaskEvolutionLoop与Controller的集成"""
    
    def setUp(self):
        """设置测试环境"""
        self.config = Config()
        # 启用Controller
        self.config.set('task_evolution.use_controller', True)
        self.evolution_loop = TaskEvolutionLoop(self.config)
    
    @patch.object(ControllerClient, 'check_health')
    @patch.object(ControllerClient, 'execute_task')
    @patch('src.failure_analyzer.failure_diagnoser.FailureDiagnoser.diagnose')
    @patch('src.meta_instruction.meta_instruction_generator.MetaInstructionGenerator.generate_meta_instructions')
    def test_execute_task_uses_controller(self, mock_gen_meta, mock_diagnose, mock_execute, mock_health):
        """测试TaskEvolutionLoop使用Controller"""
        # 模拟健康检查
        mock_health.return_value = {'status': 'healthy'}
        
        # 模拟Controller执行结果（失败，触发演化流程）
        mock_execute.return_value = {
            'success': False,
            'execution_result': {
                'task_description': 'pick up the cup',
                'has_valid_actions': False,
                'error': 'simulated_failure'
            }
        }
        
        # 模拟诊断结果
        mock_diagnose.return_value = {
            'root_cause': 'test failure',
            'symptoms': [],
            'suggested_fix': '',
            'confidence': 0.5
        }
        
        # 模拟Meta-Instruction生成（返回空，避免递归）
        mock_gen_meta.return_value = []
        
        # 准备场景信息
        scene_info = {
            'images': {
                'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            },
            'objects': []
        }
        
        # 执行任务（不提供callback，应该使用Controller）
        result = self.evolution_loop.execute_task(
            task_description="pick up the cup",
            scene_info=scene_info
        )
        
        # 验证Controller被调用
        self.assertTrue(mock_execute.called)
        
        # 验证传递的参数
        call_args = mock_execute.call_args
        self.assertEqual(call_args[1]['task_description'], "pick up the cup")
        self.assertIn('images', call_args[1])
    
    @patch.object(ControllerClient, 'execute_task')
    @patch('src.failure_analyzer.failure_diagnoser.FailureDiagnoser.diagnose')
    @patch('src.meta_instruction.meta_instruction_generator.MetaInstructionGenerator.generate_meta_instructions')
    def test_execute_task_with_custom_callback(self, mock_gen_meta, mock_diagnose, mock_execute):
        """测试使用自定义回调时不会调用Controller"""
        # 定义自定义回调
        def custom_callback(task_desc, scene_info):
            return {
                'success': False,
                'execution_result': {'error': 'custom'}
            }
        
        # 模拟诊断和Meta-Instruction生成
        mock_diagnose.return_value = {
            'root_cause': 'test',
            'symptoms': [],
            'suggested_fix': '',
            'confidence': 0.5
        }
        mock_gen_meta.return_value = []
        
        scene_info = {
            'images': {'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)}
        }
        
        # 执行任务（提供自定义回调）
        result = self.evolution_loop.execute_task(
            task_description="pick up the cup",
            scene_info=scene_info,
            execution_callback=custom_callback
        )
        
        # 验证Controller未被调用（因为提供了自定义回调）
        self.assertFalse(mock_execute.called)
    
    @patch.object(ControllerClient, 'execute_task')
    def test_scene_info_extraction(self, mock_execute):
        """测试从scene_info中正确提取图像等信息"""
        mock_execute.return_value = {
            'success': True,
            'execution_result': {'has_valid_actions': True}
        }
        
        scene_info = {
            'images': {
                'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
                'side': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            },
            'depth_images': {
                'front': np.random.rand(480, 640).astype(np.float32)
            },
            'camera_params': {'fov': 60},
            'objects': [{'name': 'cup'}],
            'task_type': 'grasp',
            'use_cache': True,
            'other_data': 'should_be_passed'
        }
        
        self.evolution_loop.execute_task(
            task_description="test",
            scene_info=scene_info
        )
        
        # 验证调用参数
        call_kwargs = mock_execute.call_args[1]
        
        # 验证图像被传递
        self.assertIn('images', call_kwargs)
        self.assertEqual(len(call_kwargs['images']), 2)
        
        # 验证深度图像被传递
        self.assertIn('depth_images', call_kwargs)
        
        # 验证相机参数被传递
        self.assertEqual(call_kwargs['camera_params'], {'fov': 60})
        
        # 验证scene_info中的其他数据被传递（排除images等）
        clean_scene_info = call_kwargs['scene_info']
        self.assertIn('objects', clean_scene_info)
        self.assertIn('other_data', clean_scene_info)
        self.assertNotIn('images', clean_scene_info)
        self.assertNotIn('depth_images', clean_scene_info)
        
        # 验证task_type和use_cache被正确传递
        self.assertEqual(call_kwargs['task_type'], 'grasp')
        self.assertEqual(call_kwargs['use_cache'], True)


class TestControllerImageHandling(unittest.TestCase):
    """测试Controller图像处理"""
    
    def setUp(self):
        """设置测试环境"""
        self.config = Config()
        self.client = ControllerClient(self.config)
    
    def test_image_format_conversion_uint8(self):
        """测试uint8图像格式（无需转换）"""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # 应该可以直接使用
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape, (480, 640, 3))
    
    def test_image_format_conversion_float(self):
        """测试float图像格式（需要转换）"""
        image = np.random.rand(480, 640, 3).astype(np.float32)
        
        # 应该转换为uint8
        self.assertEqual(image.dtype, np.float32)
        # 转换后应该是uint8
        converted = (image * 255).astype(np.uint8)
        self.assertEqual(converted.dtype, np.uint8)
    
    @patch('requests.post')
    def test_multiple_images(self, mock_post):
        """测试多个图像的处理"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'status': 'success',
            'response': []
        }
        mock_post.return_value = mock_response
        
        images = {
            'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            'side': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            'top': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        }
        
        result = self.client.execute_task(
            task_description="test",
            scene_info={},
            images=images
        )
        
        # 验证请求被发送
        self.assertTrue(mock_post.called)
        
        # 验证文件被正确传递（检查files参数）
        call_kwargs = mock_post.call_args[1]
        files = call_kwargs.get('files', [])
        
        # 应该有3个图像文件
        image_files = [f for f in files if f[0] == 'image']
        self.assertEqual(len(image_files), 3)


class TestControllerErrorHandling(unittest.TestCase):
    """测试Controller错误处理"""
    
    def setUp(self):
        """设置测试环境"""
        self.config = Config()
        self.client = ControllerClient(self.config)
    
    @patch('requests.post')
    def test_network_timeout(self, mock_post):
        """测试网络超时"""
        import requests
        mock_post.side_effect = requests.Timeout("Request timeout")
        
        images = {'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)}
        
        result = self.client.execute_task(
            task_description="test",
            scene_info={},
            images=images
        )
        
        self.assertFalse(result['success'])
        self.assertIn('error', result)
    
    @patch('requests.post')
    def test_invalid_json_response(self, mock_post):
        """测试无效的JSON响应"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
        mock_post.return_value = mock_response
        
        images = {'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)}
        
        result = self.client.execute_task(
            task_description="test",
            scene_info={},
            images=images
        )
        
        self.assertFalse(result['success'])
        self.assertIn('error', result)


if __name__ == '__main__':
    unittest.main()

