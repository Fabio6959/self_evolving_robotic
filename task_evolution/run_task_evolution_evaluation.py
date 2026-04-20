#!/usr/bin/env python3
"""
Task Evolution Evaluation Runner

运行Task Evolution评估，集成任务演化流程。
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
from typing import Dict, Any
from omegaconf import OmegaConf

from src.evaluation.task_evolution_evaluator import TaskEvolutionEvaluator
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger()


def get_default_simpler_config() -> Dict[str, Any]:
    """获取默认Simpler配置"""
    return {
        "policy_model": "vla",
        "policy_setup": "google_robot",
        "ckpt_path": None,
        "env_name": "GraspSingleOpenedCokeCanInScene-v0",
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
        "obj_episode_range": [0, 5],  # 减少episode数量用于测试
        "obj_init_x_range": [-0.35, -0.12, 3],
        "obj_init_y_range": [-0.02, 0.42, 3],
        "additional_env_save_tags": None,
        "additional_env_build_kwargs": {},
        "octo_init_rng": 0,
    }


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Run Task Evolution Evaluation")
    
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Task Evolution配置文件路径"
    )
    
    parser.add_argument(
        "--simpler-config",
        type=str,
        default=None,
        help="SimplerEnv配置文件路径（YAML）"
    )
    
    parser.add_argument(
        "--env-name",
        type=str,
        default=None,
        help="环境名称"
    )
    
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=5,
        help="评估episode数量"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/task_evolution_evaluation",
        help="输出目录"
    )
    
    return parser.parse_args()


def setup_model(simpler_config: OmegaConf):
    """设置模型"""
    policy_model = simpler_config.policy_model
    logger.info(f"创建策略模型: {policy_model}")
    
    if policy_model == "rt1":
        if not simpler_config.get("ckpt_path"):
            raise ValueError("RT1模型需要指定checkpoint路径")
        
        from simpler.simpler_env.policies.rt1.rt1_model import RT1Inference
        model = RT1Inference(
            saved_model_path=simpler_config.ckpt_path,
            policy_setup=simpler_config.get("policy_setup", "google_robot"),
            action_scale=simpler_config.get("action_scale", 1.0),
        )
    
    elif "octo" in policy_model:
        ckpt_path = simpler_config.get("ckpt_path")
        if not ckpt_path or ckpt_path == "None":
            ckpt_path = policy_model
        
        if "server" in policy_model:
            from simpler.simpler_env.policies.octo.octo_server_model import OctoServerInference
            model = OctoServerInference(
                model_type=ckpt_path,
                policy_setup=simpler_config.get("policy_setup", "google_robot"),
                action_scale=simpler_config.get("action_scale", 1.0),
            )
        else:
            from simpler.simpler_env.policies.octo.octo_model import OctoInference
            model = OctoInference(
                model_type=ckpt_path,
                policy_setup=simpler_config.get("policy_setup", "google_robot"),
                init_rng=simpler_config.get("octo_init_rng", 0),
                action_scale=simpler_config.get("action_scale", 1.0),
            )
    
    elif policy_model == "vla":
        # 使用ManiAgent的SimplerVLAAgent（调用Controller）
        from evaluation.policies.simpler_Mani_agent import SimplerVLAAgent
        model = SimplerVLAAgent(simpler_config)
        logger.info(f"使用SimplerVLAAgent，将调用Controller: {simpler_config.get('base_url', 'http://localhost:9500')}")
    
    else:
        raise NotImplementedError(f"不支持的策略模型类型: {policy_model}")
    
    logger.info(f"策略模型创建成功: {policy_model}")
    return model


def generate_episode_configs(simpler_config: OmegaConf, num_episodes: int):
    """生成episode配置"""
    from transforms3d.euler import euler2quat
    from sapien.core import Pose
    
    configs = []
    
    # 处理机器人位置参数
    robot_init_xs = np.linspace(
        simpler_config.robot_init_x_range[0],
        simpler_config.robot_init_x_range[1],
        int(simpler_config.robot_init_x_range[2])
    )
    robot_init_ys = np.linspace(
        simpler_config.robot_init_y_range[0],
        simpler_config.robot_init_y_range[1],
        int(simpler_config.robot_init_y_range[2])
    )
    
    # 生成机器人初始旋转四元数
    robot_init_quats = []
    r_range = np.linspace(
        simpler_config.robot_init_rot_rpy_range[0],
        simpler_config.robot_init_rot_rpy_range[1],
        int(simpler_config.robot_init_rot_rpy_range[2])
    )
    p_range = np.linspace(
        simpler_config.robot_init_rot_rpy_range[3],
        simpler_config.robot_init_rot_rpy_range[4],
        int(simpler_config.robot_init_rot_rpy_range[5])
    )
    y_range = np.linspace(
        simpler_config.robot_init_rot_rpy_range[6],
        simpler_config.robot_init_rot_rpy_range[7],
        int(simpler_config.robot_init_rot_rpy_range[8])
    )
    
    for r in r_range:
        for p in p_range:
            for y in y_range:
                robot_init_quats.append(
                    (Pose(q=euler2quat(r, p, y)) * Pose(q=simpler_config.robot_init_rot_quat_center)).q
                )
    
    # 处理物体位置参数
    if simpler_config.obj_variation_mode == "xy":
        obj_init_xs = np.linspace(
            simpler_config.obj_init_x_range[0],
            simpler_config.obj_init_x_range[1],
            int(simpler_config.obj_init_x_range[2])
        )
        obj_init_ys = np.linspace(
            simpler_config.obj_init_y_range[0],
            simpler_config.obj_init_y_range[1],
            int(simpler_config.obj_init_y_range[2])
        )
        
        episode_count = 0
        for robot_init_x in robot_init_xs:
            for robot_init_y in robot_init_ys:
                for robot_init_quat in robot_init_quats:
                    for obj_init_x in obj_init_xs:
                        for obj_init_y in obj_init_ys:
                            if episode_count >= num_episodes:
                                return configs
                            
                            configs.append({
                                'robot_init_options': {
                                    'init_xy': np.array([robot_init_x, robot_init_y]),
                                    'init_rot_quat': robot_init_quat,
                                },
                                'obj_init_options': {
                                    'init_xy': np.array([obj_init_x, obj_init_y]),
                                }
                            })
                            episode_count += 1
    
    elif simpler_config.obj_variation_mode == "episode":
        episode_count = 0
        for robot_init_x in robot_init_xs:
            for robot_init_y in robot_init_ys:
                for robot_init_quat in robot_init_quats:
                    for obj_episode_id in range(
                        simpler_config.obj_episode_range[0],
                        simpler_config.obj_episode_range[1]
                    ):
                        if episode_count >= num_episodes:
                            return configs
                        
                        configs.append({
                            'robot_init_options': {
                                'init_xy': np.array([robot_init_x, robot_init_y]),
                                'init_rot_quat': robot_init_quat,
                            },
                            'obj_init_options': {
                                'episode_id': obj_episode_id,
                            }
                        })
                        episode_count += 1
    
    return configs


def main():
    """主函数"""
    args = parse_args()
    
    # 加载配置
    task_evolution_config = load_config(args.config) if args.config else load_config()
    
    # 加载Simpler配置
    if args.simpler_config:
        simpler_config = OmegaConf.load(args.simpler_config)
    else:
        simpler_config = OmegaConf.create(get_default_simpler_config())
    
    if args.env_name:
        simpler_config.env_name = args.env_name
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建评估器
    evaluator = TaskEvolutionEvaluator(task_evolution_config, simpler_config)
    
    # 设置模型
    logger.info("设置策略模型...")
    model = setup_model(simpler_config)
    evaluator.setup_model(model)
    
    # 生成episode配置
    episode_configs = generate_episode_configs(simpler_config, args.num_episodes)
    logger.info(f"将评估 {len(episode_configs)} 个episodes")
    
    # 运行评估
    results = []
    for i, episode_config in enumerate(episode_configs):
        logger.info(f"=" * 60)
        logger.info(f"Episode {i+1}/{len(episode_configs)}")
        logger.info(f"=" * 60)
        
        # 获取任务描述（从环境获取，这里简化处理）
        task_description = simpler_config.get('task_description', 'pick up the object')
        
        # 评估episode
        result = evaluator.evaluate_episode(
            task_description=task_description,
            env_reset_options=episode_config
        )
        
        results.append(result)
        
        logger.info(f"Episode {i+1} 结果: {'成功' if result.get('success') else '失败'}")
        if result.get('meta_instruction_used'):
            logger.info(f"  使用的Meta-Instruction: {result.get('meta_instruction_used')}")
        if result.get('skill_id'):
            logger.info(f"  创建的技能ID: {result.get('skill_id')}")
    
    # 获取统计信息
    stats = evaluator.get_statistics()
    
    # 保存结果
    results_file = output_dir / "results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'results': results,
            'statistics': stats,
            'config': OmegaConf.to_container(simpler_config, resolve=True)
        }, f, indent=2, ensure_ascii=False, default=str)
    
    logger.info("=" * 60)
    logger.info("评估完成")
    logger.info("=" * 60)
    logger.info(f"总episodes: {stats['total_episodes']}")
    logger.info(f"成功episodes: {stats['successful_episodes']}")
    logger.info(f"失败episodes: {stats['failed_episodes']}")
    logger.info(f"成功率: {stats['success_rate']:.2%}")
    logger.info(f"使用Meta-Instruction的次数: {stats['meta_instruction_used_count']}")
    logger.info(f"创建的技能数: {stats['skills_created']}")
    logger.info(f"平均递归深度: {stats['average_recursion_depth']:.2f}")
    logger.info(f"Skill Graph节点数: {stats['skill_graph']['node_count']}")
    logger.info(f"结果已保存到: {results_file}")
    
    # 关闭资源
    evaluator.close()
    
    return stats


if __name__ == "__main__":
    import numpy as np
    main()

