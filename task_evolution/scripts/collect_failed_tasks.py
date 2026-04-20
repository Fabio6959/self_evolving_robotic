#!/usr/bin/env python3
"""
收集失败任务的脚本

从评估结果中提取失败的任务，或者运行评估来收集失败任务。
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logger import get_logger

logger = get_logger()


def extract_failed_tasks_from_results(results_dir: Path) -> List[Dict[str, Any]]:
    """
    从评估结果中提取失败的任务
    
    Args:
        results_dir: 评估结果目录
        
    Returns:
        失败任务列表
    """
    failed_tasks = []
    
    # 查找所有results.json文件
    for results_file in results_dir.rglob("results.json"):
        try:
            with open(results_file, 'r') as f:
                results = json.load(f)
            
            # 检查episode结果
            episode_results = results.get('episode_results', [])
            for ep_result in episode_results:
                if not ep_result.get('success', True):
                    task_desc = ep_result.get('task_description', 'Unknown')
                    error = ep_result.get('error', 'Unknown')
                    
                    failed_tasks.append({
                        'task_description': task_desc,
                        'error': error,
                        'recursion_depth': ep_result.get('recursion_depth', 0),
                        'failure_diagnosis': ep_result.get('failure_diagnosis', {}),
                        'source_file': str(results_file)
                    })
        except Exception as e:
            logger.warning(f"读取结果文件失败 {results_file}: {e}")
    
    return failed_tasks


def create_failure_test_config(
    task_description: str,
    failure_type: str = "timeout",
    max_episode_steps: int = 20,
    output_path: Path = None
) -> Dict[str, Any]:
    """
    创建故意会失败的任务配置
    
    Args:
        task_description: 任务描述
        failure_type: 失败类型
            - "timeout": 超时失败（减少步数）
            - "difficult_task": 困难任务（使用困难的任务描述）
            - "difficult_position": 困难位置（物体在困难位置）
            - "difficult_environment": 困难环境（使用困难的环境配置）
            - "combined": 组合多种困难因素
        max_episode_steps: 最大步数（仅用于timeout类型）
        output_path: 输出配置文件路径
        
    Returns:
        配置字典
    """
    # 基础配置
    config = {
        'env_name': 'GraspSingleBridgeSpoonInScene-v0',
        'scene_name': 'bridge_table_1_v1',
        'task_description': task_description,
        'robot_init_x_range': [0.35, 0.35, 1],
        'robot_init_y_range': [0.20, 0.20, 1],
        'obj_episode_range': [0, 1],
        'rgb_overlay_path': '',
        'policy_model': 'vla',
        'robot': 'widowx',
    }
    
    # 根据失败类型调整配置
    if failure_type == "timeout":
        # 超时失败：减少步数限制
        config['max_episode_steps'] = max_episode_steps
        config['failure_reason'] = 'timeout'
        logger.info(f"创建超时失败配置: max_episode_steps={max_episode_steps}")
    
    elif failure_type == "difficult_task":
        # 困难任务：使用困难的任务描述，保持正常步数
        config['max_episode_steps'] = 240  # 正常步数
        config['task_description'] = task_description  # 应该已经是困难任务
        config['failure_reason'] = 'difficult_task_description'
        logger.info(f"创建困难任务配置: task={task_description}")
    
    elif failure_type == "difficult_position":
        # 困难位置：物体在更困难的位置
        config['max_episode_steps'] = 240  # 正常步数
        config['obj_init_x_range'] = [0.5, 0.5, 1]  # 物体在更远的位置
        config['obj_init_y_range'] = [0.4, 0.4, 1]  # 物体在更远的位置
        config['robot_init_x_range'] = [0.2, 0.2, 1]  # 机器人起始位置更远
        config['robot_init_y_range'] = [0.1, 0.1, 1]  # 机器人起始位置更远
        config['failure_reason'] = 'difficult_object_position'
        logger.info("创建困难位置配置: 物体和机器人起始位置更远")
    
    elif failure_type == "difficult_environment":
        # 困难环境：使用更困难的环境配置
        config['max_episode_steps'] = 240  # 正常步数
        config['scene_name'] = 'bridge_table_1_v2'  # 可能更困难的场景
        config['failure_reason'] = 'difficult_environment'
        logger.info("创建困难环境配置: 使用更困难的场景")
    
    elif failure_type == "combined":
        # 组合：多种困难因素
        config['max_episode_steps'] = 30  # 稍微减少步数
        config['obj_init_x_range'] = [0.45, 0.45, 1]  # 物体位置稍微困难
        config['obj_init_y_range'] = [0.35, 0.35, 1]  # 物体位置稍微困难
        config['failure_reason'] = 'combined_difficulties'
        logger.info("创建组合困难配置: 多种困难因素组合")
    
    else:
        logger.warning(f"未知的失败类型: {failure_type}，使用默认配置")
        config['max_episode_steps'] = max_episode_steps
        config['failure_reason'] = 'unknown'
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f"失败测试配置已保存: {output_path}")
    
    return config


def list_failed_tasks(results_dir: Path = None):
    """
    列出所有失败的任务
    
    Args:
        results_dir: 评估结果目录，如果为None则使用默认路径
    """
    if results_dir is None:
        results_dir = project_root / "result_simpler_gpt-5"
    
    results_dir = Path(results_dir)
    if not results_dir.exists():
        logger.warning(f"评估结果目录不存在: {results_dir}")
        return
    
    failed_tasks = extract_failed_tasks_from_results(results_dir)
    
    print("=" * 80)
    print(f"找到 {len(failed_tasks)} 个失败任务")
    print("=" * 80)
    print()
    
    for i, task in enumerate(failed_tasks, 1):
        print(f"{i}. 任务: {task['task_description']}")
        print(f"   错误: {task['error']}")
        print(f"   递归深度: {task['recursion_depth']}")
        print(f"   来源: {task['source_file']}")
        print()
    
    return failed_tasks


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="收集失败任务")
    parser.add_argument(
        '--list',
        action='store_true',
        help='列出所有失败的任务'
    )
    parser.add_argument(
        '--create-test',
        type=str,
        help='创建失败测试配置，指定任务描述'
    )
    parser.add_argument(
        '--failure-type',
        type=str,
        default='timeout',
        choices=['timeout', 'difficult_task', 'difficult_position', 'difficult_environment', 'combined'],
        help='失败类型: timeout(超时), difficult_task(困难任务), difficult_position(困难位置), difficult_environment(困难环境), combined(组合)'
    )
    parser.add_argument(
        '--max-steps',
        type=int,
        default=20,
        help='最大步数（默认20，仅用于timeout类型）'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='输出配置文件路径'
    )
    parser.add_argument(
        '--results-dir',
        type=str,
        help='评估结果目录'
    )
    
    args = parser.parse_args()
    
    if args.list:
        results_dir = Path(args.results_dir) if args.results_dir else None
        list_failed_tasks(results_dir)
    
    elif args.create_test:
        output_path = Path(args.output) if args.output else project_root / "configs" / f"failure_test_{args.failure_type}_config.json"
        config = create_failure_test_config(
            task_description=args.create_test,
            failure_type=args.failure_type,
            max_episode_steps=args.max_steps,
            output_path=output_path
        )
        print(f"✅ 失败测试配置已创建: {output_path}")
        print(f"   任务: {args.create_test}")
        print(f"   失败类型: {args.failure_type}")
        print(f"   失败原因: {config.get('failure_reason', 'unknown')}")
        if args.failure_type == 'timeout':
            print(f"   最大步数: {args.max_steps}")
        else:
            print(f"   最大步数: {config.get('max_episode_steps', 240)}")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

