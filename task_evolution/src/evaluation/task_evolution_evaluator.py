"""
Task Evolution Evaluator

集成Task Evolution流程的评估器，用于在SimplerEnv上评估任务演化系统。
"""

import sys
import os
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

# 启用显示（用于可视化）
if "DISPLAY" not in os.environ or not os.environ.get("DISPLAY"):
    os.environ["DISPLAY"] = ":0.0"

import numpy as np
from typing import Dict, Any, List, Optional
from omegaconf import OmegaConf
import logging

from src.task_evolution_loop import TaskEvolutionLoop
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger()


class SimplerEnvExecutor:
    """SimplerEnv执行器，用于Task Evolution的执行回调"""
    
    def __init__(self, env_config: Dict[str, Any]):
        """
        初始化SimplerEnv执行器
        
        Args:
            env_config: 环境配置（env_name, scene_name, robot等）
        """
        self.env_config = env_config
        self.env = None
        self.model = None
    
    def setup_env_and_model(self, model):
        """设置环境和模型"""
        self.model = model
        
        # 导入必要的模块
        from simpler.simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode
        from simpler.simpler_env.utils.env.observation_utils import (
            get_image_from_maniskill2_obs_dict,
            get_depth_from_maniskill2_obs_dict,
            get_cam_params_from_maniskill2_obs_dict
        )
        
        self.build_env = build_maniskill2_env
        self.get_robot_control_mode = get_robot_control_mode
        self.get_image = get_image_from_maniskill2_obs_dict
        self.get_depth = get_depth_from_maniskill2_obs_dict
        self.get_cam_params = get_cam_params_from_maniskill2_obs_dict
    
    def execute_task(
        self,
        task_description: str,
        scene_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        执行任务（Task Evolution的执行回调）
        
        Args:
            task_description: 任务描述（可能是原始任务或Meta-Instruction）
            scene_info: 场景信息（包含环境配置等）
        
        Returns:
            执行结果字典，包含success标志
        """
        if self.model is None:
            raise ValueError("Model未设置，请先调用setup_env_and_model()")
        
        try:
            # 从scene_info获取环境配置，如果没有则使用默认配置
            env_config = scene_info.get('env_config', self.env_config) if scene_info else self.env_config
            
            # 创建环境（如果还没有创建或配置改变）
            if self.env is None:
                self._create_environment(env_config)
            
            # 重置环境
            obs, _ = self.env.reset(options=env_config.get('reset_options', {}))
            
            # 获取初始观察
            camera_name = env_config.get('obs_camera_name')
            image = self.get_image(self.env, obs, camera_name=camera_name)
            depth = self.get_depth(self.env, obs, camera_name=camera_name)
            camera_params = self.get_cam_params(self.env, obs, camera_name=camera_name)
            
            # 重置模型
            self.model.reset(task_description)
            
            # 启用实时可视化
            # 执行episode
            images = [image]  # 收集所有图像用于视频保存
            # 显示初始画面（使用unwrapped以访问底层环境）
            try:
                logger.info("🖼️  显示初始仿真画面...")
                if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'render_human'):
                    self.env.unwrapped.render_human()
                    logger.info("✅ 初始画面已显示（使用unwrapped.render_human）")
                elif hasattr(self.env, 'render_human'):
                    self.env.render_human()
                    logger.info("✅ 初始画面已显示（使用render_human）")
                else:
                    logger.warning("⚠️  环境不支持render_human方法")
            except Exception as e:
                logger.warning(f"⚠️  无法显示初始画面: {e}")
                import traceback
                logger.debug(traceback.format_exc())
            
            predicted_actions = []
            done = False
            truncated = False
            success = False
            timestep = 0
            max_steps = env_config.get('max_episode_steps', 80)
            
            # 数据验证：检查初始数据质量
            self._validate_data_quality(
                image=image,
                depth=depth,
                camera_params=camera_params,
                obs=obs,
                step="initial",
                timestep=0
            )
            
            logger.info(f"开始执行任务: {task_description} (最大步数: {max_steps})")
            
            while not (done or truncated) and timestep < max_steps:
                # 模型预测动作
                raw_action, action = self.model.step(
                    image, depth, camera_params, obs, task_description
                )
                
                # 数据验证：检查动作数据质量
                self._validate_action_quality(action, raw_action, timestep)
                
                predicted_actions.append(raw_action)
                
                # 检查是否终止
                predicted_terminated = bool(action.get("terminate_episode", [0])[0] > 0)
                if predicted_terminated:
                    logger.info(f"模型预测终止，步数: {timestep}")
                    break
                
                # 环境步进（转换为ManiSkill2格式）
                # ManiSkill2需要7维数组：[world_vector(3) + rot_axangle(3) + gripper(1)]
                action_array = np.concatenate([
                    action["world_vector"],
                    action["rot_axangle"],
                    action["gripper"]
                ])
                
                # 数据验证：检查动作数组
                self._validate_action_array(action_array, timestep)
                
                obs, reward, done, truncated, info = self.env.step(action_array)
                
                # 数据验证：检查环境返回数据
                self._validate_env_response(obs, reward, done, truncated, info, timestep)
                
                # 更新观察
                image = self.get_image(self.env, obs, camera_name=camera_name)
                depth = self.get_depth(self.env, obs, camera_name=camera_name)
                camera_params = self.get_cam_params(self.env, obs, camera_name=camera_name)
                
                # 数据验证：检查观察数据质量
                self._validate_data_quality(
                    image=image,
                    depth=depth,
                    camera_params=camera_params,
                    obs=obs,
                    step="after_step",
                    timestep=timestep + 1
                )
                
                images.append(image)
                
                # 实时显示仿真画面（使用unwrapped以访问底层环境）
                try:
                    if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'render_human'):
                        self.env.unwrapped.render_human()
                    elif hasattr(self.env, 'render_human'):
                        self.env.render_human()
                except Exception as e:
                    if timestep % 10 == 0:  # 每10步才输出一次警告，避免日志过多
                        logger.debug(f"无法显示仿真画面: {e}")
                
                timestep += 1
                
                # 每10步输出一次进度
                if timestep % 10 == 0:
                    logger.info(f"执行进度: {timestep}/{max_steps} 步")
            
            # 检查成功
            if done:
                success = True
            elif truncated:
                success = False
            else:
                # 检查任务是否完成（根据环境信息）
                success = info.get('success', False) if info else False
            
            # 数据验证：最终结果检查
            self._validate_final_result(success, info, timestep, len(images))
            
            # 保存视频
            video_path = self._save_video(images, task_description, success, env_config)
            
            # 构建执行结果
            execution_result = {
                'success': success,
                'task_description': task_description,
                'timestep': timestep,
                'done': done,
                'truncated': truncated,
                'info': info,
                'images': images,
                'actions': predicted_actions,
                'final_obs': obs,
                'video_path': video_path  # 添加视频路径
            }
            
            return {
                'success': success,
                'execution_result': execution_result
            }
        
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
    
    def _create_environment(self, env_config: Dict[str, Any]):
        """创建环境"""
        control_mode = self.get_robot_control_mode(
            env_config['robot'],
            env_config.get('policy_model', 'vla')
        )
        
        # 检查rgb_overlay_path是否存在，如果不存在则设置为None
        rgb_overlay_path = env_config.get('rgb_overlay_path')
        # 如果为空字符串或None，设置为None
        if not rgb_overlay_path or (isinstance(rgb_overlay_path, str) and rgb_overlay_path.strip() == ''):
            rgb_overlay_path = None
        elif rgb_overlay_path:
            from pathlib import Path
            overlay_path = Path(rgb_overlay_path)
            if not overlay_path.is_absolute():
                # 相对路径，尝试从项目根目录查找
                project_root = Path(__file__).parent.parent.parent.parent
                overlay_path = project_root / rgb_overlay_path
            if not overlay_path.exists():
                logger.warning(f"RGB overlay文件不存在: {rgb_overlay_path}，将不使用overlay")
                rgb_overlay_path = None
        
        kwargs = dict(
            obs_mode="rgbd",
            robot=env_config['robot'],
            sim_freq=env_config.get('sim_freq', 513),
            control_mode=control_mode,
            control_freq=env_config.get('control_freq', 3),
            max_episode_steps=env_config.get('max_episode_steps', 80),
            scene_name=env_config.get('scene_name', 'google_pick_coke_can_1_v4'),
            camera_cfgs={"add_segmentation": True},
            rgb_overlay_path=rgb_overlay_path,  # 可能为None
        )
        
        additional_kwargs = env_config.get('additional_env_build_kwargs', {})
        if env_config.get('enable_raytracing', False):
            ray_tracing_dict = {"shader_dir": "rt"}
            ray_tracing_dict.update(additional_kwargs)
            additional_kwargs = ray_tracing_dict
        
        self.env = self.build_env(env_config['env_name'], **additional_kwargs, **kwargs)
    
    def close(self):
        """关闭环境"""
        if self.env is not None:
            self.env.close()
            self.env = None
    
    def _validate_data_quality(self, image, depth, camera_params, obs, step, timestep):
        """验证数据质量"""
        errors = []
        
        # 检查图像
        if image is None:
            errors.append(f"[{step}] 图像为None")
        elif not isinstance(image, np.ndarray):
            errors.append(f"[{step}] 图像不是numpy数组: {type(image)}")
        elif image.size == 0:
            errors.append(f"[{step}] 图像为空")
        elif len(image.shape) != 3 or image.shape[2] != 3:
            errors.append(f"[{step}] 图像形状不正确: {image.shape}, 期望(H, W, 3)")
        elif image.dtype != np.uint8:
            errors.append(f"[{step}] 图像数据类型不正确: {image.dtype}, 期望uint8")
        
        # 检查深度图
        if depth is None:
            errors.append(f"[{step}] 深度图为None")
        elif not isinstance(depth, np.ndarray):
            errors.append(f"[{step}] 深度图不是numpy数组: {type(depth)}")
        elif depth.size == 0:
            errors.append(f"[{step}] 深度图为空")
        
        # 检查相机参数
        if camera_params is None:
            errors.append(f"[{step}] 相机参数为None")
        elif not isinstance(camera_params, dict):
            errors.append(f"[{step}] 相机参数不是字典: {type(camera_params)}")
        elif len(camera_params) == 0:
            errors.append(f"[{step}] 相机参数字典为空")
        else:
            # ManiSkill2的camera_param结构可能不同，检查是否有有效数据
            # 通常包含相机相关的参数，但不一定是intrinsic/extrinsic
            if len(camera_params) == 0:
                errors.append(f"[{step}] 相机参数字典为空")
            # 检查是否有numpy数组或有效数据
            has_valid_data = False
            for key, value in camera_params.items():
                if value is not None:
                    if isinstance(value, (np.ndarray, dict, list)):
                        has_valid_data = True
                        break
            if not has_valid_data:
                errors.append(f"[{step}] 相机参数中没有有效数据")
        
        # 检查观察
        if obs is None:
            errors.append(f"[{step}] 观察为None")
        elif not isinstance(obs, dict):
            errors.append(f"[{step}] 观察不是字典: {type(obs)}")
        
        if errors:
            logger.error(f"❌ 数据质量检查失败 (步数: {timestep}):")
            for error in errors:
                logger.error(f"  - {error}")
            return False
        else:
            logger.debug(f"✅ 数据质量检查通过 (步数: {timestep}, 阶段: {step})")
            return True
    
    def _validate_action_quality(self, action, raw_action, timestep):
        """验证动作数据质量"""
        errors = []
        
        if action is None:
            errors.append("动作字典为None")
        elif not isinstance(action, dict):
            errors.append(f"动作不是字典: {type(action)}")
        else:
            # 检查必需的动作键
            required_keys = ["world_vector", "rot_axangle", "gripper"]
            for key in required_keys:
                if key not in action:
                    errors.append(f"缺少动作键: {key}")
                elif action[key] is None:
                    errors.append(f"动作键 {key} 为None")
                elif not isinstance(action[key], np.ndarray):
                    errors.append(f"动作键 {key} 不是numpy数组: {type(action[key])}")
                elif action[key].size == 0:
                    errors.append(f"动作键 {key} 为空")
            
            # 检查维度
            if "world_vector" in action and action["world_vector"] is not None:
                if len(action["world_vector"].shape) != 1 or action["world_vector"].shape[0] != 3:
                    errors.append(f"world_vector维度错误: {action['world_vector'].shape}, 期望(3,)")
            
            if "rot_axangle" in action and action["rot_axangle"] is not None:
                if len(action["rot_axangle"].shape) != 1 or action["rot_axangle"].shape[0] != 3:
                    errors.append(f"rot_axangle维度错误: {action['rot_axangle'].shape}, 期望(3,)")
            
            if "gripper" in action and action["gripper"] is not None:
                if len(action["gripper"].shape) != 1 or action["gripper"].shape[0] != 1:
                    errors.append(f"gripper维度错误: {action['gripper'].shape}, 期望(1,)")
        
        if errors:
            logger.error(f"❌ 动作数据质量检查失败 (步数: {timestep}):")
            for error in errors:
                logger.error(f"  - {error}")
            return False
        else:
            logger.debug(f"✅ 动作数据质量检查通过 (步数: {timestep})")
            return True
    
    def _validate_action_array(self, action_array, timestep):
        """验证动作数组"""
        errors = []
        
        if action_array is None:
            errors.append("动作数组为None")
        elif not isinstance(action_array, np.ndarray):
            errors.append(f"动作数组不是numpy数组: {type(action_array)}")
        elif action_array.size == 0:
            errors.append("动作数组为空")
        elif len(action_array.shape) != 1:
            errors.append(f"动作数组维度错误: {action_array.shape}, 期望(7,)")
        elif action_array.shape[0] != 7:
            errors.append(f"动作数组长度错误: {action_array.shape[0]}, 期望7")
        
        # 检查数值范围
        if action_array is not None and isinstance(action_array, np.ndarray):
            if np.any(np.isnan(action_array)):
                errors.append("动作数组包含NaN")
            if np.any(np.isinf(action_array)):
                errors.append("动作数组包含Inf")
            # 检查数值范围是否合理
            if np.any(np.abs(action_array[:3]) > 1.0):  # world_vector应该在合理范围内
                logger.warning(f"动作数组world_vector值较大: {action_array[:3]}")
            if np.any(np.abs(action_array[3:6]) > 3.14):  # rot_axangle应该在合理范围内
                logger.warning(f"动作数组rot_axangle值较大: {action_array[3:6]}")
        
        if errors:
            logger.error(f"❌ 动作数组质量检查失败 (步数: {timestep}):")
            for error in errors:
                logger.error(f"  - {error}")
            return False
        else:
            logger.debug(f"✅ 动作数组质量检查通过 (步数: {timestep}), 动作: {action_array}")
            return True
    
    def _validate_env_response(self, obs, reward, done, truncated, info, timestep):
        """验证环境响应数据"""
        errors = []
        
        if obs is None:
            errors.append("观察为None")
        elif not isinstance(obs, dict):
            errors.append(f"观察不是字典: {type(obs)}")
        
        if reward is None:
            errors.append("奖励为None")
        elif not isinstance(reward, (int, float, np.number)):
            errors.append(f"奖励类型错误: {type(reward)}")
        
        if done is None:
            errors.append("done标志为None")
        elif not isinstance(done, bool):
            errors.append(f"done标志类型错误: {type(done)}")
        
        if truncated is None:
            errors.append("truncated标志为None")
        elif not isinstance(truncated, bool):
            errors.append(f"truncated标志类型错误: {type(truncated)}")
        
        if info is None:
            errors.append("info字典为None")
        elif not isinstance(info, dict):
            errors.append(f"info不是字典: {type(info)}")
        
        if errors:
            logger.error(f"❌ 环境响应数据质量检查失败 (步数: {timestep}):")
            for error in errors:
                logger.error(f"  - {error}")
            return False
        else:
            logger.debug(f"✅ 环境响应数据质量检查通过 (步数: {timestep}), reward: {reward}, done: {done}, truncated: {truncated}")
            return True
    
    def _validate_final_result(self, success, info, timestep, num_images):
        """验证最终结果"""
        errors = []
        
        if success is None:
            errors.append("成功标志为None")
        elif not isinstance(success, bool):
            errors.append(f"成功标志类型错误: {type(success)}")
        
        if info is None:
            errors.append("最终info为None")
        elif not isinstance(info, dict):
            errors.append(f"最终info不是字典: {type(info)}")
        
        if num_images == 0:
            errors.append("没有收集到任何图像")
        elif num_images < 5:
            errors.append(f"图像数量过少: {num_images}, 可能执行异常")
        
        if timestep == 0:
            errors.append("执行步数为0，可能没有执行任何动作")
        
        if errors:
            logger.error("❌ 最终结果质量检查失败:")
            for error in errors:
                logger.error(f"  - {error}")
            return False
        else:
            logger.info(f"✅ 最终结果质量检查通过: success={success}, timestep={timestep}, images={num_images}")
            return True
    
    def _save_video(self, images, task_description, success, env_config):
        """保存视频"""
        try:
            from simpler_env.utils.visualization import write_video
            from pathlib import Path
            import os
            from datetime import datetime
            
            # 创建视频保存目录
            video_dir = Path("result_simpler_gpt-5") / "task_evolution_videos"
            video_dir.mkdir(parents=True, exist_ok=True)
            
            # 生成视频文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            success_str = "success" if success else "failure"
            task_name = task_description.replace(" ", "_").replace("/", "_")[:30]
            video_filename = f"{success_str}_{task_name}_{timestamp}.mp4"
            video_path = video_dir / video_filename
            
            # 确保图像格式正确
            processed_images = []
            for idx, img in enumerate(images):
                if img is None:
                    logger.warning(f"跳过None图像 (索引: {idx})")
                    continue
                if not isinstance(img, np.ndarray):
                    logger.warning(f"跳过非numpy数组图像 (索引: {idx}, 类型: {type(img)})")
                    continue
                if len(img.shape) != 3 or img.shape[2] != 3:
                    logger.warning(f"跳过形状不正确的图像 (索引: {idx}, 形状: {img.shape})")
                    continue
                # 确保图像是uint8格式
                if img.dtype != np.uint8:
                    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                processed_images.append(img)
            
            if len(processed_images) == 0:
                logger.warning("❌ 没有有效的图像可以保存视频")
                return None
            
            if len(processed_images) < len(images):
                logger.warning(f"⚠️ 过滤了 {len(images) - len(processed_images)} 个无效图像")
            
            # 保存视频
            write_video(str(video_path), processed_images, fps=5)
            logger.info(f"✅ 视频已保存: {video_path} ({len(processed_images)}帧, {len(images)}原始帧)")
            
            return str(video_path)
            
        except Exception as e:
            logger.exception(f"❌ 保存视频失败: {e}")
            return None


class TaskEvolutionEvaluator:
    """Task Evolution评估器，集成任务演化流程"""
    
    def __init__(self, config: Config, simpler_config: OmegaConf):
        """
        初始化Task Evolution评估器
        
        Args:
            config: Task Evolution配置
            simpler_config: SimplerEnv配置（OmegaConf格式）
        """
        self.config = config
        self.simpler_config = simpler_config
        
        # 创建Task Evolution Loop
        self.evolution_loop = TaskEvolutionLoop(config)
        
        # 创建SimplerEnv执行器
        self.executor = SimplerEnvExecutor(self._convert_simpler_config_to_dict())
        
        # 统计信息
        self.stats = {
            'total_episodes': 0,
            'successful_episodes': 0,
            'failed_episodes': 0,
            'meta_instruction_used_count': 0,
            'skills_created': 0,
            'recursion_depths': []
        }
    
    def _convert_simpler_config_to_dict(self) -> Dict[str, Any]:
        """将Simpler配置转换为字典"""
        return {
            'env_name': self.simpler_config.env_name,
            'scene_name': self.simpler_config.get('scene_name', 'google_pick_coke_can_1_v4'),
            'robot': self.simpler_config.robot,
            'policy_model': self.simpler_config.policy_model,
            'obs_camera_name': self.simpler_config.get('obs_camera_name'),
            'control_freq': self.simpler_config.get('control_freq', 3),
            'sim_freq': self.simpler_config.get('sim_freq', 513),
            'max_episode_steps': self.simpler_config.get('max_episode_steps', 80),
            'enable_raytracing': self.simpler_config.get('enable_raytracing', False),
            'rgb_overlay_path': self.simpler_config.get('rgb_overlay_path'),
            'additional_env_build_kwargs': self.simpler_config.get('additional_env_build_kwargs', {}),
        }
    
    def setup_model(self, model):
        """设置模型"""
        self.executor.setup_env_and_model(model)
    
    def evaluate_episode(
        self,
        task_description: str,
        env_reset_options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        评估单个episode（使用Task Evolution流程）
        
        Args:
            task_description: 任务描述
            env_reset_options: 环境重置选项
        
        Returns:
            评估结果字典
        """
        # 准备场景信息
        scene_info = {
            'env_config': self._convert_simpler_config_to_dict(),
            'reset_options': env_reset_options or {}
        }
        
        # 使用Task Evolution执行任务
        result = self.evolution_loop.execute_task(
            task_description=task_description,
            scene_info=scene_info,
            execution_callback=self.executor.execute_task
        )
        
        # 更新统计信息
        self.stats['total_episodes'] += 1
        if result.get('success'):
            self.stats['successful_episodes'] += 1
        else:
            self.stats['failed_episodes'] += 1
        
        if result.get('meta_instruction_used'):
            self.stats['meta_instruction_used_count'] += 1
        
        if result.get('skill_id'):
            self.stats['skills_created'] += 1
        
        self.stats['recursion_depths'].append(result.get('recursion_depth', 0))
        
        return result
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        success_rate = (
            self.stats['successful_episodes'] / self.stats['total_episodes']
            if self.stats['total_episodes'] > 0 else 0.0
        )
        
        avg_recursion_depth = (
            np.mean(self.stats['recursion_depths'])
            if self.stats['recursion_depths'] else 0.0
        )
        
        skill_graph_stats = self.evolution_loop.get_skill_graph_statistics()
        
        return {
            **self.stats,
            'success_rate': success_rate,
            'average_recursion_depth': avg_recursion_depth,
            'skill_graph': skill_graph_stats
        }
    
    def close(self):
        """关闭资源"""
        self.executor.close()

