"""
Task Evolution Loop 基本使用示例

展示如何使用TaskEvolutionLoop执行任务演化流程
"""

from src.task_evolution_loop import TaskEvolutionLoop
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger()


def example_execution_callback(task_description: str, scene_info: dict = None):
    """
    示例执行回调函数
    
    在实际使用中，这个函数应该：
    1. 调用ManiAgent Controller执行任务
    2. 返回执行结果（包含success标志、执行数据等）
    
    Args:
        task_description: 任务描述
        scene_info: 场景信息
    
    Returns:
        执行结果字典，应该包含：
            - success: bool, 是否成功
            - execution_result: dict, 执行结果详情
            - 其他相关数据
    """
    # 这里是示例实现，实际应该调用ManiAgent
    logger.info(f"执行任务: {task_description}")
    
    # 模拟执行结果
    # 在实际使用中，这里应该调用ManiAgent Controller
    return {
        'success': False,  # 模拟失败
        'execution_result': {
            'task_description': task_description,
            'actions_executed': [],
            'final_state': {},
            'error': 'simulated_failure'
        },
        'scene_info': scene_info
    }


def main():
    """主函数示例"""
    # 加载配置
    config = load_config()
    
    # 创建Task Evolution Loop
    evolution_loop = TaskEvolutionLoop(config)
    
    # 定义任务
    task_description = "pick up the red cup"
    scene_info = {
        'objects': [
            {'name': 'cup', 'color': 'red', 'position': [0.5, 0.0, 0.3]}
        ],
        'robot_state': {}
    }
    
    # 执行任务演化流程
    logger.info("=" * 60)
    logger.info("开始任务演化流程")
    logger.info("=" * 60)
    
    result = evolution_loop.execute_task(
        task_description=task_description,
        scene_info=scene_info,
        execution_callback=example_execution_callback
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
    
    # 输出Skill Graph统计信息
    stats = evolution_loop.get_skill_graph_statistics()
    logger.info("=" * 60)
    logger.info("Skill Graph统计信息:")
    logger.info("=" * 60)
    logger.info(f"节点数: {stats.get('node_count', 0)}")
    logger.info(f"边数: {stats.get('edge_count', 0)}")
    logger.info(f"总使用次数: {stats.get('total_uses', 0)}")
    logger.info(f"总成功次数: {stats.get('total_successes', 0)}")
    logger.info(f"总失败次数: {stats.get('total_failures', 0)}")
    logger.info(f"总体成功率: {stats.get('overall_success_rate', 0.0):.2%}")


if __name__ == "__main__":
    main()

