"""
任务演化主循环模块

实现完整的任务演化工作流程，整合所有模块：
1. 任务执行和失败检测
2. 失败诊断和Meta-Instruction生成
3. Meta-Instruction验证和执行
4. Learning Contract创建和Skill Graph更新
"""

from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from src.utils.config import Config
from src.utils.logger import get_logger
from src.failure_analyzer.failure_detector import FailureDetector
from src.failure_analyzer.failure_diagnoser import FailureDiagnoser
from src.meta_instruction.meta_instruction_generator import MetaInstructionGenerator
from src.success_handler.success_collector import SuccessCollector
from src.success_handler.learning_contract import LearningContract
from src.skill_graph.skill_graph import SkillGraph
from src.integration.controller_client import ControllerClient

logger = get_logger()


class TaskEvolutionLoop:
    """任务演化主循环，整合所有模块"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化任务演化循环
        
        Args:
            config: 配置对象
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        
        # 初始化各个模块
        self.failure_detector = FailureDetector(config)
        self.failure_diagnoser = FailureDiagnoser(config)
        self.meta_instruction_generator = MetaInstructionGenerator(config)
        self.success_collector = SuccessCollector(config)
        self.skill_graph = SkillGraph(config)
        
        # 初始化Controller客户端（用于实际执行任务）
        self.controller_client = ControllerClient(config)
        
        # 配置参数
        self.max_recursion_depth = config.get("task_evolution.max_recursion_depth", 5)
        self.max_meta_instruction_attempts = config.get("task_evolution.max_meta_instruction_attempts", 3)
        self.enable_skill_graph = config.get("task_evolution.enable_skill_graph", True)
        self.use_controller = config.get("task_evolution.use_controller", True)
        
        self.enable_task_evolution_loop = getattr(config, 'enable_task_evolution_loop', True)
        self.enable_skill_graph_save = getattr(config, 'enable_skill_graph_save', True)
        self.enable_skill_graph_load = getattr(config, 'enable_skill_graph_load', True)
    
    def execute_task(
        self,
        task_description: str,
        scene_info: Optional[Dict[str, Any]] = None,
        execution_callback: Optional[callable] = None,
        recursion_depth: int = 0
    ) -> Dict[str, Any]:
        """
        执行任务（主入口）
        
        完整的工作流程：
        1. 初始尝试：执行用户命令
        2. 失败检测：如果验证失败，触发Failure Analyzer
        3. 逆向工程：生成k个候选Meta-Instructions
        4. 验证：执行Meta-Instruction
           - 如果成功：在Skill Graph中注册新节点
           - 如果失败：递归到步骤2
        5. 图更新：整合新技能并更新边
        
        Args:
            task_description: 任务描述
            scene_info: 场景信息（可选）
            execution_callback: 执行回调函数，用于实际执行任务
                                应该接受(task_description, scene_info)并返回执行结果
            recursion_depth: 当前递归深度
        
        Returns:
            执行结果字典，包含：
                - success: 是否成功
                - result: 执行结果
                - meta_instruction_used: 使用的Meta-Instruction（如果有）
                - skill_id: 创建的技能ID（如果成功）
                - recursion_depth: 递归深度
        """
        if recursion_depth >= self.max_recursion_depth:
            logger.warning(f"达到最大递归深度 {self.max_recursion_depth}，停止递归")
            return {
                'success': False,
                'error': 'max_recursion_depth_reached',
                'recursion_depth': recursion_depth
            }
        
        logger.info(f"[深度 {recursion_depth}] 开始执行任务: {task_description}")
        
        # 步骤1: 初始尝试 - 执行任务
        execution_result = self._execute_task_with_callback(
            task_description,
            scene_info,
            execution_callback
        )
        
        # 步骤2: 失败检测
        is_failure = self.failure_detector.detect_failure(execution_result)
        
        if not is_failure:
            return self._handle_success(
                task_description,
                execution_result,
                None,
                recursion_depth
            )
        
        if not self.enable_task_evolution_loop:
            logger.info(f"[深度 {recursion_depth}] 消融实验: enable_task_evolution_loop=False, 跳过失败诊断和Meta-Instruction生成")
            return {
                'success': False,
                'error': 'ablation_task_evolution_loop_disabled',
                'execution_result': execution_result,
                'recursion_depth': recursion_depth
            }
        
        logger.info(f"[深度 {recursion_depth}] 任务执行失败，开始诊断...")
        
        meta_instruction_from_graph = None
        if self.enable_skill_graph_load and self.enable_skill_graph:
            logger.info(f"[深度 {recursion_depth}] 尝试从Skill Graph查找相似失败案例...")
            similar_skills = self.find_relevant_skills(task_description, top_k=3)
            if similar_skills:
                for skill_node, similarity in similar_skills:
                    if similarity > 0.7:
                        logger.info(f"[深度 {recursion_depth}] 找到相似技能 (相似度: {similarity:.2f}): {skill_node.task_description}")
                        if hasattr(skill_node, 'meta_instruction') and skill_node.meta_instruction:
                            meta_instruction_from_graph = skill_node.meta_instruction
                            logger.info(f"[深度 {recursion_depth}] 复用Meta-Instruction: {meta_instruction_from_graph}")
                            break
        
        from src.failure_analyzer.failure_collector import FailureCollector
        failure_collector = FailureCollector(self.config)
        failure_data = failure_collector.collect_failure_data(
            task_description=task_description,
            execution_result=execution_result
        )
        
        if meta_instruction_from_graph:
            logger.info(f"[深度 {recursion_depth}] 使用从Skill Graph复用的Meta-Instruction，跳过LLM诊断和生成")
            meta_instruction_candidates = [{'meta_instruction': meta_instruction_from_graph, 'source': 'skill_graph'}]
        else:
            failure_diagnosis = self.failure_diagnoser.diagnose(
                failure_data=failure_data,
                task_description=task_description
            )
            
            if not failure_diagnosis:
                logger.warning("失败诊断返回空结果，使用默认诊断")
                failure_diagnosis = {
                    'root_cause': 'Unknown failure',
                    'symptoms': [],
                    'suggested_fix': '',
                    'confidence': 0.5
                }
            
            logger.info(f"[深度 {recursion_depth}] 生成Meta-Instructions...")
            meta_instruction_candidates = self.meta_instruction_generator.generate_meta_instructions(
                task_description=task_description,
                failure_diagnosis=failure_diagnosis,
                original_instruction=task_description
            )
        
        if not meta_instruction_candidates:
            logger.warning(f"[深度 {recursion_depth}] 未能生成Meta-Instructions")
            return {
                'success': False,
                'error': 'no_meta_instructions_generated',
                'failure_diagnosis': failure_diagnosis,
                'recursion_depth': recursion_depth
            }
        
        # 步骤5: 尝试执行Meta-Instructions
        logger.info(f"[深度 {recursion_depth}] 找到 {len(meta_instruction_candidates)} 个Meta-Instruction候选，开始验证...")
        
        for candidate_idx, candidate in enumerate(meta_instruction_candidates):
            meta_instruction = candidate.get('meta_instruction')
            logger.info(f"[深度 {recursion_depth}] 尝试候选 {candidate_idx + 1}/{len(meta_instruction_candidates)}: {meta_instruction}")
            
            # 执行Meta-Instruction
            meta_result = self._execute_task_with_callback(
                meta_instruction,
                scene_info,
                execution_callback
            )
            
            # 检查是否成功
            is_meta_success = not self.failure_detector.detect_failure(meta_result)
            
            if is_meta_success:
                # Meta-Instruction成功！
                logger.info(f"[深度 {recursion_depth}] Meta-Instruction执行成功: {meta_instruction}")
                return self._handle_success(
                    task_description,  # 原始任务
                    meta_result,  # Meta-Instruction的执行结果
                    meta_instruction,  # 使用的Meta-Instruction
                    recursion_depth,
                    candidate  # Meta-Instruction候选信息
                )
            else:
                # Meta-Instruction也失败了，递归处理
                logger.info(f"[深度 {recursion_depth}] Meta-Instruction执行失败，递归处理...")
                recursive_result = self.execute_task(
                    task_description=meta_instruction,  # 将Meta-Instruction作为新任务
                    scene_info=scene_info,
                    execution_callback=execution_callback,
                    recursion_depth=recursion_depth + 1
                )
                
                # 如果递归成功，返回成功结果
                if recursive_result.get('success'):
                    return recursive_result
        
        # 所有Meta-Instructions都失败了
        logger.warning(f"[深度 {recursion_depth}] 所有Meta-Instructions都失败了")
        return {
            'success': False,
            'error': 'all_meta_instructions_failed',
            'meta_instruction_candidates': meta_instruction_candidates,
            'recursion_depth': recursion_depth
        }
    
    def _execute_task_with_callback(
        self,
        task_description: str,
        scene_info: Optional[Dict[str, Any]],
        execution_callback: Optional[callable]
    ) -> Dict[str, Any]:
        """
        通过回调函数或Controller执行任务
        
        Args:
            task_description: 任务描述
            scene_info: 场景信息（可能包含images等）
            execution_callback: 执行回调函数（可选，如果提供则优先使用）
        
        Returns:
            执行结果字典
        """
        # 优先使用提供的回调函数
        if execution_callback is not None:
            try:
                result = execution_callback(task_description, scene_info)
                return result
            except Exception as e:
                logger.exception(f"执行回调函数时出错: {e}")
                return {
                    'success': False,
                    'error': str(e),
                    'task_description': task_description
                }
        
        # 如果没有提供回调，且启用了Controller，使用Controller客户端
        if self.use_controller:
            try:
                # 从scene_info中提取图像等信息
                images = scene_info.get('images', {}) if scene_info else {}
                depth_images = scene_info.get('depth_images', {}) if scene_info else {}
                camera_params = scene_info.get('camera_params') if scene_info else None
                
                # 准备场景信息（排除图像，因为会单独传递）
                clean_scene_info = {}
                if scene_info:
                    clean_scene_info = {
                        k: v for k, v in scene_info.items() 
                        if k not in ['images', 'depth_images', 'camera_params']
                    }
                
                # 调用Controller执行任务
                result = self.controller_client.execute_task(
                    task_description=task_description,
                    scene_info=clean_scene_info,
                    images=images if images else None,
                    depth_images=depth_images if depth_images else None,
                    camera_params=camera_params,
                    task_type=scene_info.get('task_type', 'default') if scene_info else 'default',
                    use_cache=scene_info.get('use_cache', False) if scene_info else False
                )
                
                return result
            
            except Exception as e:
                logger.exception(f"通过Controller执行任务时出错: {e}")
                return {
                    'success': False,
                    'error': str(e),
                    'task_description': task_description
                }
        
        # 如果都没有，返回模拟结果（用于测试）
        logger.warning("未提供execution_callback且未启用Controller，返回模拟结果")
        return {
            'success': False,
            'error': 'no_execution_method',
            'task_description': task_description,
            'message': '请提供execution_callback或启用Controller集成'
        }
    
    def _handle_success(
        self,
        original_task_description: str,
        execution_result: Dict[str, Any],
        meta_instruction: Optional[str],
        recursion_depth: int,
        meta_candidate: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        处理成功情况：创建Learning Contract并更新Skill Graph
        
        Args:
            original_task_description: 原始任务描述
            execution_result: 执行结果
            meta_instruction: 使用的Meta-Instruction（如果有）
            recursion_depth: 递归深度
            meta_candidate: Meta-Instruction候选信息（如果有）
        
        Returns:
            成功结果字典
        """
        logger.info(f"[深度 {recursion_depth}] 任务执行成功: {original_task_description}")
        
        skill_id = None
        learning_contract_dict = None
        success_path = None
        
        if self.enable_skill_graph_save:
            success_data = self.success_collector.collect_success_data(
                task_description=original_task_description,
                execution_result=execution_result,
                meta_instruction=meta_instruction
            )
            
            success_path = self.success_collector.save_success_data(success_data)
            
            learning_contract = LearningContract.from_success_data(
                success_data=success_data,
                skill_id=None
            )
            
            if meta_instruction:
                learning_contract.meta_instruction = meta_instruction
                if meta_candidate:
                    learning_contract.success_data = {
                        **learning_contract.success_data,
                        'meta_candidate': meta_candidate
                    }
            
            if not learning_contract.validate():
                logger.warning("Learning Contract验证失败，但仍记录成功")
            else:
                logger.info(f"Learning Contract创建成功: {learning_contract.skill_id}")
            
            if self.enable_skill_graph:
                if self.skill_graph.add_learning_contract(learning_contract):
                    skill_id = learning_contract.skill_id
                    
                    skill_node = self.skill_graph.nodes.get(skill_id)
                    if skill_node:
                        dependencies = self.skill_graph.infer_dependencies(skill_node)
                        for from_id, to_id in dependencies:
                            self.skill_graph.add_edge(from_id, to_id, edge_type="enables")
                        logger.info(f"技能节点已添加到Skill Graph: {skill_id}")
                    
                    self.skill_graph.save_graph()
                else:
                    logger.warning(f"无法将Learning Contract添加到Skill Graph: {learning_contract.skill_id}")
            
            learning_contract_dict = learning_contract.to_dict()
        else:
            logger.info(f"[深度 {recursion_depth}] 消融实验: enable_skill_graph_save=False, 跳过Learning Contract和Skill Graph更新")
        
        return {
            'success': True,
            'result': execution_result,
            'meta_instruction_used': meta_instruction,
            'skill_id': skill_id,
            'learning_contract': learning_contract_dict,
            'success_data_path': str(success_path) if success_path else None,
            'recursion_depth': recursion_depth
        }
    
    def get_skill_graph_statistics(self) -> Dict[str, Any]:
        """
        获取Skill Graph统计信息
        
        Returns:
            统计信息字典
        """
        return self.skill_graph.get_statistics()
    
    def find_relevant_skills(self, task_description: str, top_k: int = 5) -> List[Tuple[Any, float]]:
        """
        查找与任务描述相关的技能
        
        Args:
            task_description: 任务描述
            top_k: 返回前k个最相关的
        
        Returns:
            (SkillNode, 相似度) 元组列表
        """
        return self.skill_graph.find_similar_skills(task_description, top_k=top_k)

