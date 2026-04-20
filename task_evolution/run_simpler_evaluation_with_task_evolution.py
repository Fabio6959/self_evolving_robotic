#!/usr/bin/env python3
"""
Task Evolution Simpler Evaluation Runner

兼容ManiAgent的run_simpler_evaluation.py启动方式，但使用Task Evolution流程。
可以直接替换run_simpler_evaluation.py使用。
"""

import sys
import os
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import argparse
import json
import logging
import shutil
from typing import Dict, Any
from omegaconf import OmegaConf

# 导入ManiAgent的工具函数
# 添加benchmark路径
benchmark_path = project_root / "benchmark"
sys.path.insert(0, str(benchmark_path))

from evaluation.utils.tools import (
    load_config, 
    merge_config_with_args, 
    create_default_config, 
    setup_logging,
    create_evaluation_output_structure,
    setup_evaluation_logging,
    save_evaluation_results,
    save_evaluation_config
)

# 导入Task Evolution Evaluator
from src.evaluation.task_evolution_simpler_evaluator import TaskEvolutionSimplerEvaluator

logger = logging.getLogger(__name__)


def _parse_bool_value(value: str) -> bool:
    """
    将字符串值转换为布尔值
    
    Args:
        value: 字符串值（如 "true", "false", "True", "False", "1", "0"）
    
    Returns:
        布尔值
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in ('true', '1', 'yes', 'on')
    return bool(value)


def get_simpler_default_config() -> Dict[str, Any]:
    """
    获取默认Simpler配置（与ManiAgent一致）
    """
    return {
        "policy_model": "vla",
        "policy_setup": "google_robot",
        "ckpt_path": None,
        "env_name": "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
        "scene_name": "google_pick_coke_can_1_v4",
        "robot": "google_robot_static",
        "enable_raytracing": False,
        "obs_camera_name": None,
        "action_scale": 1.0,
        "control_freq": 3,
        "sim_freq": 513,
        "max_episode_steps": 80,
        "rgb_overlay_path": None,
        "robot_init_x_range": [0.35, 0.35, 1],
        "robot_init_y_range": [0.20, 0.20, 1],
        "robot_init_rot_quat_center": [1, 0, 0, 0],
        "robot_init_rot_rpy_range": [0, 0, 1, 0, 0, 1, 0, 0, 1],
        "obj_variation_mode": "xy",
        "obj_episode_range": [0, 60],
        "obj_init_x_range": [-0.35, -0.12, 5],
        "obj_init_y_range": [-0.02, 0.42, 5],
        "additional_env_save_tags": None,
        "additional_env_build_kwargs": {},
        "output_dir": "results/simpler_evaluation",
        "results_file": "results.json",
        "video_dir": "videos",
        "log_dir": "logs",
        "log_level": "INFO",
        "tf_memory_limit": 3072,
        "octo_init_rng": 0,
        # Task Evolution配置
        "task_evolution_config_path": None,  # 如果为None，使用默认配置
        "base_url": "http://localhost:9500",  # Controller地址
    }


def parse_args():
    """
    解析命令行参数（与ManiAgent兼容）
    """
    parser = argparse.ArgumentParser(
        description="Run Task Evolution Simpler Evaluation (兼容ManiAgent启动方式)"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="配置文件路径（YAML）"
    )
    
    parser.add_argument(
        "--set",
        nargs=2,
        action="append",
        metavar=("KEY", "VALUE"),
        help="设置配置项，例如: --set env-name GraspSingleOpenedCokeCanInScene-v0"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="启用详细日志"
    )
    
    return parser.parse_args()


def validate_required_config(config: OmegaConf):
    """验证必需配置"""
    required_keys = ["policy_model", "env_name", "robot"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"缺少必需配置项: {key}")


def main():
    """
    主函数（与ManiAgent的run_simpler_evaluation.py兼容）
    """
    args = parse_args()
    
    # 设置日志
    setup_logging(verbose=args.verbose)
    
    try:
        # 加载配置
        if args.config:
            logger.info(f"加载配置文件: {args.config}")
            config = load_config(args.config)
        else:
            logger.info("使用默认配置")
            default_values = get_simpler_default_config()
            config = create_default_config(default_values)
        
        # 合并命令行参数
        if args.set:
            config = merge_config_with_args(config, args)
        
        validate_required_config(config)
        
        output_dir = config.get("output_dir", "results/simpler_evaluation")
        output_structure = create_evaluation_output_structure(
            output_dir,
            task_name="task_evolution_evaluation"
        )
        
        setup_evaluation_logging(output_structure, verbose=args.verbose)
        
        logger.info("=" * 60)
        logger.info("开始Task Evolution评估")
        logger.info("=" * 60)
        logger.info(f"配置: {OmegaConf.to_yaml(config)}")
        
        logger.info("创建Task Evolution Evaluator...")
        evaluator = TaskEvolutionSimplerEvaluator(config, output_structure)
        
        if args.set:
            ablation_keys = [
                'ablation_study.enable_task_evolution_loop',
                'ablation_study.enable_skill_graph_save',
                'ablation_study.enable_skill_graph_load'
            ]
            for key, value in args.set:
                if key in ablation_keys:
                    bool_value = _parse_bool_value(value)
                    if key == 'ablation_study.enable_task_evolution_loop':
                        evaluator.task_evolution_config.enable_task_evolution_loop = bool_value
                        logger.info(f"消融实验参数覆盖: enable_task_evolution_loop = {bool_value}")
                    elif key == 'ablation_study.enable_skill_graph_save':
                        evaluator.task_evolution_config.enable_skill_graph_save = bool_value
                        logger.info(f"消融实验参数覆盖: enable_skill_graph_save = {bool_value}")
                    elif key == 'ablation_study.enable_skill_graph_load':
                        evaluator.task_evolution_config.enable_skill_graph_load = bool_value
                        logger.info(f"消融实验参数覆盖: enable_skill_graph_load = {bool_value}")
                    
                    evaluator.evolution_loop.enable_task_evolution_loop = evaluator.task_evolution_config.enable_task_evolution_loop
                    evaluator.evolution_loop.enable_skill_graph_save = evaluator.task_evolution_config.enable_skill_graph_save
                    evaluator.evolution_loop.enable_skill_graph_load = evaluator.task_evolution_config.enable_skill_graph_load
        
        logger.info("开始评估...")
        results = evaluator.run_evaluation()
        
        # 保存结果和配置
        save_evaluation_results(results, output_structure)
        save_evaluation_config(config, output_structure)
        
        logger.info("=" * 60)
        logger.info("评估完成")
        logger.info("=" * 60)
        logger.info(f"结果已保存到: {output_structure['results_file']}")
        
        # 输出Task Evolution统计信息
        if "task_evolution" in results:
            te_stats = results["task_evolution"]
            logger.info("Task Evolution统计信息:")
            logger.info(f"  使用Meta-Instruction的次数: {te_stats.get('meta_instruction_used_count', 0)}")
            logger.info(f"  创建的技能数: {te_stats.get('skills_created', 0)}")
            logger.info(f"  平均递归深度: {te_stats.get('average_recursion_depth', 0):.2f}")
            if "skill_graph" in te_stats:
                sg_stats = te_stats["skill_graph"]
                logger.info(f"  Skill Graph节点数: {sg_stats.get('node_count', 0)}")
                logger.info(f"  Skill Graph边数: {sg_stats.get('edge_count', 0)}")
        
        return results
        
    except Exception as e:
        logger.exception(f"评估过程中出错: {e}")
        raise


if __name__ == "__main__":
    import numpy as np
    main()

