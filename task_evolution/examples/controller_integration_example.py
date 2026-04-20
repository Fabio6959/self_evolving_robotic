"""
Controller集成使用示例

展示如何使用TaskEvolutionLoop与ManiAgent Controller集成执行任务。
"""

import numpy as np
from src.task_evolution_loop import TaskEvolutionLoop
from src.integration.controller_client import ControllerClient
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger()


def example_with_controller():
    """示例：使用Controller客户端执行任务"""
    
    # 加载配置
    config = load_config()
    
    # 创建Task Evolution Loop（会自动使用Controller）
    evolution_loop = TaskEvolutionLoop(config)
    
    # 检查Controller健康状态
    health = evolution_loop.controller_client.check_health()
    logger.info(f"Controller健康状态: {health}")
    
    if health['status'] != 'healthy':
        logger.warning("Controller服务不可用，请确保Controller服务正在运行")
        return
    
    # 定义任务
    task_description = "pick up the red cup"
    
    # 准备场景信息（包含图像）
    # 注意：实际使用时，图像应该从相机或环境中获取
    scene_info = {
        'images': {
            'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),  # 示例图像
            # 'side': ...  # 可以添加更多视角
        },
        'objects': [
            {'name': 'cup', 'color': 'red', 'position': [0.5, 0.0, 0.3]}
        ],
        'task_type': 'default',
        'use_cache': False
    }
    
    # 执行任务演化流程
    logger.info("=" * 60)
    logger.info("开始任务演化流程（使用Controller）")
    logger.info("=" * 60)
    
    result = evolution_loop.execute_task(
        task_description=task_description,
        scene_info=scene_info
        # 注意：不提供execution_callback，会自动使用Controller
    )
    
    # 输出结果
    logger.info("=" * 60)
    logger.info("任务演化结果:")
    logger.info("=" * 60)
    logger.info(f"成功: {result.get('success')}")
    logger.info(f"递归深度: {result.get('recursion_depth', 0)}")
    
    if result.get('success'):
        logger.info(f"使用的Meta-Instruction: {result.get('meta_instruction_used')}")
        logger.info(f"创建的技能ID: {result.get('skill_id')}")
    else:
        logger.info(f"错误: {result.get('error')}")


def example_with_custom_callback():
    """示例：使用自定义回调函数（用于测试或特殊场景）"""
    
    config = load_config()
    evolution_loop = TaskEvolutionLoop(config)
    
    # 定义自定义执行回调
    def custom_execution_callback(task_description: str, scene_info: dict = None):
        """
        自定义执行回调函数
        
        这个函数可以：
        1. 调用其他执行系统
        2. 模拟执行（用于测试）
        3. 添加额外的处理逻辑
        """
        logger.info(f"[自定义回调] 执行任务: {task_description}")
        
        # 这里可以调用其他系统，或者模拟执行
        # 示例：模拟执行结果
        return {
            'success': False,  # 模拟失败
            'execution_result': {
                'task_description': task_description,
                'actions_executed': [],
                'final_state': {},
                'error': 'simulated_failure_for_testing'
            }
        }
    
    # 使用自定义回调执行
    result = evolution_loop.execute_task(
        task_description="pick up the cup",
        scene_info={},
        execution_callback=custom_execution_callback  # 提供自定义回调
    )
    
    logger.info(f"执行结果: {result.get('success')}")


def example_controller_client_direct():
    """示例：直接使用Controller客户端（不通过TaskEvolutionLoop）"""
    
    config = load_config()
    controller_client = ControllerClient(config)
    
    # 检查健康状态
    health = controller_client.check_health()
    logger.info(f"Controller健康状态: {health}")
    
    if health['status'] != 'healthy':
        logger.warning("Controller服务不可用")
        return
    
    # 直接执行任务
    result = controller_client.execute_task(
        task_description="pick up the red cup",
        scene_info={
            'objects': [{'name': 'cup', 'color': 'red'}]
        },
        images={
            'front': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        },
        task_type='default',
        use_cache=False
    )
    
    logger.info(f"执行结果: {result.get('success')}")
    logger.info(f"动作序列长度: {len(result.get('response', []))}")


if __name__ == "__main__":
    # 运行示例
    logger.info("运行Controller集成示例...")
    
    # 示例1: 使用Controller（推荐）
    try:
        example_with_controller()
    except Exception as e:
        logger.exception(f"示例1失败: {e}")
    
    # 示例2: 使用自定义回调
    try:
        example_with_custom_callback()
    except Exception as e:
        logger.exception(f"示例2失败: {e}")
    
    # 示例3: 直接使用Controller客户端
    try:
        example_controller_client_direct()
    except Exception as e:
        logger.exception(f"示例3失败: {e}")

