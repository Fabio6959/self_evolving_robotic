"""
Task Evolution Simpler Evaluator

继承SimplerEvaluator，集成Task Evolution流程，兼容ManiAgent的启动方式。
可以使用run_simpler_evaluation.py启动，但会使用Task Evolution流程。
"""

import sys
import os
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from typing import Dict, Any, Optional
from omegaconf import OmegaConf
from omegaconf.listconfig import ListConfig
import logging
import numpy as np

# 导入ManiAgent的SimplerEvaluator
# 注意：需要确保项目路径已添加到sys.path
try:
    from evaluation.evaluator.simpler_evaluator import SimplerEvaluator
except ImportError:
    # 如果导入失败，尝试添加路径
    import sys
    project_root = Path(__file__).parent.parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from evaluation.evaluator.simpler_evaluator import SimplerEvaluator

# 导入Task Evolution组件
from src.task_evolution_loop import TaskEvolutionLoop
from src.utils.config import Config as TaskEvolutionConfig
from src.evaluation.task_evolution_evaluator import SimplerEnvExecutor

logger = logging.getLogger(__name__)


class TaskEvolutionSimplerEvaluator(SimplerEvaluator):
    """
    Task Evolution Simpler Evaluator
    
    继承SimplerEvaluator，集成Task Evolution流程。
    兼容ManiAgent的启动方式，可以使用run_simpler_evaluation.py启动。
    """
    
    def __init__(self, config: OmegaConf, output_structure: Dict[str, Path]):
        """
        初始化Task Evolution Simpler Evaluator
        
        Args:
            config: OmegaConf配置对象（ManiAgent格式）
            output_structure: 输出结构字典
        """
        # 修复列表参数解析问题（如果参数被错误解析为字符串列表）
        self._fix_list_params(config)
        
        # 调用父类初始化
        super().__init__(config, output_structure)
        
        # 加载Task Evolution配置
        task_evolution_config_path = config.get("task_evolution_config_path")
        if task_evolution_config_path:
            self.task_evolution_config = TaskEvolutionConfig(config_path=task_evolution_config_path)
        else:
            # 使用默认配置
            from src.utils.config import load_config
            self.task_evolution_config = load_config()
        
        # 创建Task Evolution Loop
        self.evolution_loop = TaskEvolutionLoop(self.task_evolution_config)
        
        # 创建SimplerEnv执行器
        self.executor = None
        
        # 统计信息
        self.task_evolution_stats = {
            'total_episodes': 0,
            'successful_episodes': 0,
            'failed_episodes': 0,
            'meta_instruction_used_count': 0,
            'skills_created': 0,
            'recursion_depths': []
        }
        
        logger.info("Task Evolution Simpler Evaluator初始化完成")
    
    def _fix_list_params(self, config: OmegaConf):
        """修复列表参数解析问题"""
        import ast
        
        def fix_list_param(param_name: str):
            if param_name not in config:
                return
            
            value = config[param_name]
            # 如果值是列表且第一个元素是字符串且包含'['
            if isinstance(value, list) and len(value) > 0:
                first_elem = str(value[0])
                if '[' in first_elem or ']' in str(value[-1]):
                    # 尝试解析为列表
                    try:
                        # 合并所有元素并解析
                        param_str = ''.join(str(v) for v in value)
                        # 清理字符串
                        param_str = param_str.replace("'", "").strip()
                        fixed_value = ast.literal_eval(param_str)
                        OmegaConf.update(config, param_name, fixed_value)
                        logger.info(f"修复参数 {param_name}: {value} -> {fixed_value}")
                    except Exception as e:
                        logger.debug(f"无法修复参数 {param_name}: {e}")
                        # 如果解析失败，尝试手动提取数字
                        try:
                            import re
                            nums = []
                            for v in value:
                                v_str = str(v)
                                # 使用正则表达式提取所有数字
                                numbers = re.findall(r'-?\d+\.?\d*', v_str)
                                for num_str in numbers:
                                    try:
                                        nums.append(float(num_str) if '.' in num_str else int(num_str))
                                    except:
                                        pass
                            if len(nums) >= 2:
                                OmegaConf.update(config, param_name, nums)
                                logger.info(f"手动修复参数 {param_name}: {value} -> {nums}")
                        except Exception as e2:
                            logger.warning(f"手动修复也失败 {param_name}: {e2}")
        
        # 修复常见的列表参数
        fix_list_param('robot_init_x_range')
        fix_list_param('robot_init_y_range')
        fix_list_param('obj_episode_range')
    
    def _run_evaluation_impl(self) -> Dict[str, Any]:
        """
        实现Task Evolution评估逻辑
        
        重写父类方法，使用Task Evolution流程而不是直接评估。
        
        Returns:
            Dict[str, Any]: 评估结果
        """
        logger.info("=" * 60)
        logger.info("开始Task Evolution评估")
        logger.info("=" * 60)
        
        # 修复列表参数解析问题（必须在调用_prepare_evaluation_args之前）
        self._fix_list_params(self.config)
        
        # 验证修复是否成功，如果失败则强制修复
        for param_name in ['robot_init_x_range', 'robot_init_y_range', 'obj_episode_range']:
            value = self.config.get(param_name)
            logger.debug(f"检查参数 {param_name}: {value}, type: {type(value)}")
            if isinstance(value, (list, ListConfig)) and len(value) > 0:
                # 检查是否需要修复：如果第一个或最后一个元素包含'['或']'
                first_str = str(value[0])
                last_str = str(value[-1]) if len(value) > 1 else ""
                needs_fix = '[' in first_str or ']' in last_str or ']' in first_str
                logger.debug(f"参数 {param_name} 需要修复: {needs_fix}, first_str: {first_str}, last_str: {last_str}")
                if needs_fix:
                    # 强制修复
                    import re
                    nums = []
                    for v in value:
                        numbers = re.findall(r'-?\d+\.?\d*', str(v))
                        for num_str in numbers:
                            try:
                                nums.append(float(num_str) if '.' in num_str else int(num_str))
                            except:
                                pass
                    logger.debug(f"提取的数字: {nums}")
                    if len(nums) >= 2:
                        OmegaConf.update(self.config, param_name, nums)
                        logger.info(f"强制修复参数 {param_name}: {value} -> {nums}")
                    else:
                        logger.warning(f"无法提取足够的数字来修复 {param_name}: {value}, nums: {nums}")
        
        logger.debug(f"修复后的robot_init_x_range: {self.config.get('robot_init_x_range')}")
        logger.debug(f"修复后的obj_episode_range: {self.config.get('obj_episode_range')}")
        
        # 准备评估参数（使用父类方法）
        eval_args = self._prepare_evaluation_args()
        
        # 创建SimplerEnv执行器
        env_config = self._convert_config_to_dict()
        self.executor = SimplerEnvExecutor(env_config)
        self.executor.setup_env_and_model(self.model)
        
        # 运行评估（使用Task Evolution流程）
        success_arr = []
        episode_results = []
        
        # 生成episode配置（使用父类的Args对象）
        episode_configs = self._generate_episode_configs_from_args(eval_args)
        
        logger.info(f"将评估 {len(episode_configs)} 个episodes（使用Task Evolution流程）")
        
        for i, episode_config in enumerate(episode_configs):
            logger.info(f"=" * 60)
            logger.info(f"Episode {i+1}/{len(episode_configs)}")
            logger.info(f"=" * 60)
            
            # 获取任务描述（从环境获取，如果环境支持）
            # 注意：这里简化处理，实际应该从环境获取
            # 可以根据env_name推断任务描述
            env_name_to_task = {
                "GraspSingleBridgeSpoonInScene-v0": "grasp the spoon",
                "PutSpoonOnTableClothInScene-v0": "put the spoon on the table cloth",
                "GraspSingleOpenedCokeCanInScene-v0": "pick up the red cup",
            }
            task_description = env_name_to_task.get(eval_args.env_name, f"complete the {eval_args.env_name} task")
            
            # 使用Task Evolution执行episode
            result = self.evolution_loop.execute_task(
                task_description=task_description,
                scene_info={
                    'env_config': env_config,
                    'reset_options': episode_config
                },
                execution_callback=self.executor.execute_task
            )
            
            # 记录结果
            success = result.get('success', False)
            success_arr.append(success)
            
            # 更新统计信息
            self.task_evolution_stats['total_episodes'] += 1
            if success:
                self.task_evolution_stats['successful_episodes'] += 1
            else:
                self.task_evolution_stats['failed_episodes'] += 1
            
            if result.get('meta_instruction_used'):
                self.task_evolution_stats['meta_instruction_used_count'] += 1
            
            if result.get('skill_id'):
                self.task_evolution_stats['skills_created'] += 1
            
            self.task_evolution_stats['recursion_depths'].append(result.get('recursion_depth', 0))
            
            episode_results.append(result)
            
            logger.info(f"Episode {i+1} 结果: {'成功' if success else '失败'}")
            if result.get('meta_instruction_used'):
                logger.info(f"  使用的Meta-Instruction: {result.get('meta_instruction_used')}")
        
        # 计算统计结果（兼容父类格式）
        total_episodes = len(success_arr)
        successful_episodes = sum(success_arr)
        success_rate = successful_episodes / total_episodes if total_episodes > 0 else 0.0
        
        # 获取Skill Graph统计信息
        skill_graph_stats = self.evolution_loop.get_skill_graph_statistics()
        
        # 构建结果字典（兼容父类格式）
        results = {
            "success_array": success_arr,
            "total_episodes": total_episodes,
            "successful_episodes": successful_episodes,
            "success_rate": success_rate,
            "model_type": self.config.policy_model,
            "env_name": self.config.env_name,
            "robot_type": self.config.robot,
            "scene_name": self.config.get("scene_name", "default"),
            "config": OmegaConf.to_container(self.config, resolve=True),
            # Task Evolution特有统计信息
            "task_evolution": {
                **self.task_evolution_stats,
                "average_recursion_depth": np.mean(self.task_evolution_stats['recursion_depths']) if self.task_evolution_stats['recursion_depths'] else 0.0,
                "skill_graph": skill_graph_stats
            },
            "episode_results": episode_results
        }
        
        logger.info("=" * 60)
        logger.info("Task Evolution评估完成")
        logger.info("=" * 60)
        logger.info(f"总episodes: {total_episodes}")
        logger.info(f"成功episodes: {successful_episodes}")
        logger.info(f"成功率: {success_rate:.2%}")
        logger.info(f"使用Meta-Instruction的次数: {self.task_evolution_stats['meta_instruction_used_count']}")
        logger.info(f"创建的技能数: {self.task_evolution_stats['skills_created']}")
        logger.info(f"Skill Graph节点数: {skill_graph_stats.get('node_count', 0)}")
        
        return results
    
    def _convert_config_to_dict(self) -> Dict[str, Any]:
        """将OmegaConf配置转换为字典"""
        return {
            'env_name': self.config.env_name,
            'scene_name': self.config.get('scene_name', 'google_pick_coke_can_1_v4'),
            'robot': self.config.robot,
            'policy_model': self.config.policy_model,
            'obs_camera_name': self.config.get('obs_camera_name'),
            'control_freq': self.config.get('control_freq', 3),
            'sim_freq': self.config.get('sim_freq', 513),
            'max_episode_steps': self.config.get('max_episode_steps', 80),
            'enable_raytracing': self.config.get('enable_raytracing', False),
            'rgb_overlay_path': self.config.get('rgb_overlay_path'),
            'additional_env_build_kwargs': self.config.get('additional_env_build_kwargs', {}),
        }
    
    def _generate_episode_configs_from_args(self, eval_args):
        """生成episode配置（使用父类Args对象中已处理好的参数）"""
        configs = []
        
        # 使用Args对象中已经处理好的参数
        robot_init_xs = eval_args.robot_init_xs
        robot_init_ys = eval_args.robot_init_ys
        robot_init_quats = eval_args.robot_init_quats
        
        # 处理物体位置参数
        if eval_args.obj_variation_mode == "xy":
            obj_init_xs = eval_args.obj_init_xs
            obj_init_ys = eval_args.obj_init_ys
            
            for robot_init_x in robot_init_xs:
                for robot_init_y in robot_init_ys:
                    for robot_init_quat in robot_init_quats:
                        for obj_init_x in obj_init_xs:
                            for obj_init_y in obj_init_ys:
                                configs.append({
                                    'robot_init_options': {
                                        'init_xy': np.array([robot_init_x, robot_init_y]),
                                        'init_rot_quat': robot_init_quat,
                                    },
                                    'obj_init_options': {
                                        'init_xy': np.array([obj_init_x, obj_init_y]),
                                    }
                                })
        
        elif eval_args.obj_variation_mode == "episode":
            for robot_init_x in robot_init_xs:
                for robot_init_y in robot_init_ys:
                    for robot_init_quat in robot_init_quats:
                        for obj_episode_id in range(
                            eval_args.obj_episode_range[0],
                            eval_args.obj_episode_range[1]
                        ):
                            configs.append({
                                'robot_init_options': {
                                    'init_xy': np.array([robot_init_x, robot_init_y]),
                                    'init_rot_quat': robot_init_quat,
                                },
                                'obj_init_options': {
                                    'episode_id': obj_episode_id,
                                }
                            })
        
        return configs
    
    def __del__(self):
        """清理资源"""
        if self.executor:
            self.executor.close()

