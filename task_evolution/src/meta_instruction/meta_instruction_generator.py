"""
元指令生成器模块

基于失败诊断结果，通过"逆向工程"生成Meta-Instruction（元指令）。
这是核心创新模块。
"""

from typing import Dict, Any, Optional, List
import json
import requests
from src.utils.config import Config
from src.utils.logger import get_logger
from src.utils.validation import validate_meta_instruction

logger = get_logger()


class MetaInstructionGenerator:
    """元指令生成器，基于失败诊断生成Meta-Instruction"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化元指令生成器
        
        Args:
            config: 配置对象
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        self.prompt_manager_url = config.get_prompt_manager_url()
        self.controller_url = config.get_controller_url()
        self.openai_config = config.get_openai_config()
        self.max_candidates = config.get("meta_instruction.max_candidates", 5)
        self.temperature = config.get("meta_instruction.temperature", 0.7)
        self.enable_physics_check = config.get("meta_instruction.enable_physics_check", True)
        
        # 初始化OpenAI客户端（如果需要直接调用）
        self.openai_client = self._init_openai_client()
    
    def _init_openai_client(self):
        """初始化OpenAI客户端（可选，也可以通过Controller调用）"""
        try:
            # 可选依赖：openai库
            try:
                from openai import OpenAI
                OPENAI_AVAILABLE = True
            except ImportError:
                OPENAI_AVAILABLE = False
                return None
            
            if not OPENAI_AVAILABLE:
                return None
            
            api_key = self.openai_config.get("api_key")
            base_url = self.openai_config.get("base_url")
            
            if not api_key:
                return None
            
            import httpx
            import os
            # httpx.Client不支持proxies参数，需要通过环境变量控制
            # 如果环境变量中有socks代理，临时清除它
            old_proxy = os.environ.pop('ALL_PROXY', None)
            old_proxy_lower = os.environ.pop('all_proxy', None)
            try:
                http_client = httpx.Client(timeout=120.0)
            finally:
                # 恢复环境变量
                if old_proxy:
                    os.environ['ALL_PROXY'] = old_proxy
                if old_proxy_lower:
                    os.environ['all_proxy'] = old_proxy_lower
            
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                http_client=http_client
            )
            
            return client
        except Exception as e:
            logger.warning(f"初始化OpenAI客户端失败，将使用Controller API: {e}")
            return None
    
    def generate_meta_instructions(
        self,
        task_description: str,
        failure_diagnosis: Dict[str, Any],
        original_instruction: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        生成Meta-Instruction候选列表
        
        Args:
            task_description: 原始任务描述
            failure_diagnosis: 失败诊断结果（来自FailureDiagnoser）
            original_instruction: 原始指令（如果与task_description不同）
        
        Returns:
            Meta-Instruction候选列表，每个元素包含：
                - meta_instruction: 元指令文本
                - reasoning: 生成理由
                - expected_outcome: 预期结果
                - confidence: 置信度
        """
        try:
            # 构建生成提示词
            prompt = self._build_generation_prompt(
                task_description,
                failure_diagnosis,
                original_instruction
            )
            
            # 调用LLM生成Meta-Instructions
            candidates = self._call_llm_for_meta_instructions(prompt)
            
            # 验证和过滤候选
            validated_candidates = self._validate_candidates(candidates)
            
            # 排序候选（按置信度）
            sorted_candidates = sorted(
                validated_candidates,
                key=lambda x: x.get('confidence', 0.0),
                reverse=True
            )
            
            # 返回前k个候选
            result = sorted_candidates[:self.max_candidates]
            
            logger.info(f"生成了{len(result)}个Meta-Instruction候选")
            return result
        
        except Exception as e:
            logger.exception(f"生成Meta-Instruction时出错: {e}")
            return []
    
    def _build_generation_prompt(
        self,
        task_description: str,
        failure_diagnosis: Dict[str, Any],
        original_instruction: Optional[str] = None
    ) -> str:
        """
        构建Meta-Instruction生成提示词
        
        Args:
            task_description: 任务描述
            failure_diagnosis: 失败诊断
            original_instruction: 原始指令
        
        Returns:
            提示词字符串
        """
        root_cause = failure_diagnosis.get('root_cause', 'Unknown')
        symptoms = failure_diagnosis.get('symptoms', [])
        suggested_fix = failure_diagnosis.get('suggested_fix', '')
        confidence = failure_diagnosis.get('confidence', 0.5)
        num_candidates = self.max_candidates
        
        prompt = f"""你是一个机器人任务规划专家。你的任务是基于失败诊断，通过"逆向工程"生成新的Meta-Instruction（元指令）。

原始任务: {task_description}
{'' if not original_instruction else f'原始指令: {original_instruction}'}

失败诊断:
- 根本原因: {root_cause}
- 症状: {', '.join(symptoms) if symptoms else '无'}
- 建议修复: {suggested_fix}
- 诊断置信度: {confidence:.2f}

你的任务是生成{self.max_candidates}个Meta-Instruction候选。Meta-Instruction应该：
1. 是一个简化的或替代的子任务
2. 能够解决失败的根本原因
3. 是物理上可实现的（不要生成"关闭重力"这样的指令）
4. 可以作为原始任务的"垫脚石"或替代策略

每个Meta-Instruction应该包含：
- meta_instruction: 元指令文本（清晰、具体、可执行）
- reasoning: 为什么这个元指令能解决失败原因
- expected_outcome: 执行这个元指令后预期会发生什么
- confidence: 你对这个元指令的置信度（0-1）

请以JSON格式返回，格式如下：
{{
    "candidates": [
        {{
            "meta_instruction": "carefully slide the object to the edge of the table",
            "reasoning": "通过滑动而不是直接抓取，可以避免摩擦力不足的问题",
            "expected_outcome": "物体移动到桌子边缘，更容易抓取",
            "confidence": 0.85
        }},
        ...
    ]
}}

请生成{self.max_candidates}个不同的Meta-Instruction候选。
"""
        return prompt
    
    def _call_llm_for_meta_instructions(self, prompt: str) -> List[Dict[str, Any]]:
        """
        调用LLM生成Meta-Instructions
        
        Args:
            prompt: 提示词
        
        Returns:
            Meta-Instruction候选列表
        """
        # 方法1: 通过Prompt Manager和Controller调用（与ManiAgent集成）
        try:
            return self._call_via_controller(prompt)
        except Exception as e:
            logger.warning(f"通过Controller调用失败: {e}，尝试直接调用")
        
        # 方法2: 直接调用OpenAI API（如果可用）
        if self.openai_client is not None:
            try:
                return self._call_direct_openai(prompt)
            except Exception as e:
                logger.warning(f"直接调用OpenAI失败: {e}")
        
        logger.error("无法调用LLM生成Meta-Instructions")
        return []
    
    def _call_via_controller(self, prompt: str) -> List[Dict[str, Any]]:
        """
        通过ManiAgent Controller调用LLM（推荐方式）
        
        注意：不使用Prompt Manager，因为它的prompt包含大量示例，会导致token超限。
        直接使用我们自己的简化prompt。
        
        Args:
            prompt: 提示词
        
        Returns:
            Meta-Instruction候选列表
        """
        if self.openai_client is None:
            raise Exception("OpenAI客户端未初始化，无法通过Controller调用")
        
        # 直接使用我们自己的prompt，不使用Prompt Manager
        # 因为Prompt Manager返回的prompt包含大量示例（7940 tokens），会导致响应被截断
        messages = [
            {
                "role": "system",
                "content": "你是一个专业的机器人任务规划专家，擅长通过逆向工程生成Meta-Instructions。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        # 使用OpenAI客户端调用LLM（与Controller中的方式一致）
        # 增加max_tokens以避免响应被截断
        response = self.openai_client.chat.completions.create(
            model=self.openai_config.get("model", "gpt-4"),
            messages=messages,
            temperature=self.temperature,
            max_tokens=4000,  # 增加max_tokens，避免响应被截断
            response_format={"type": "json_object"}
        )
        
        # 调试：检查响应结构
        if not response or not hasattr(response, 'choices') or not response.choices:
            logger.error(f"LLM响应格式错误: response={response}")
            return []
        
        if not response.choices[0] or not hasattr(response.choices[0], 'message'):
            logger.error(f"LLM响应格式错误: choices[0]={response.choices[0]}")
            return []
        
        result_text = response.choices[0].message.content
        
        # 检查响应是否为空
        if not result_text or not result_text.strip():
            logger.error(f"LLM返回空响应。响应对象: {response}, choices数量: {len(response.choices) if response.choices else 0}")
            logger.debug(f"完整的响应对象: {response}")
            return []
        
        # 解析JSON响应
        try:
            result = json.loads(result_text)
            candidates = result.get("candidates", [])
            if not candidates:
                logger.warning("LLM响应中没有candidates字段或candidates为空")
                # 尝试其他可能的字段名
                if "meta_instructions" in result:
                    candidates = result["meta_instructions"]
                elif "instructions" in result:
                    candidates = result["instructions"]
            return candidates
        except json.JSONDecodeError as e:
            logger.error(f"解析LLM响应失败: {e}")
            logger.error(f"响应内容（前1000字符）: {result_text[:1000]}")
            # 尝试提取JSON部分（如果响应包含其他文本）
            import re
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if json_match:
                try:
                    result = json.loads(json_match.group())
                    candidates = result.get("candidates", [])
                    logger.info(f"从响应中提取JSON成功，找到{len(candidates)}个候选")
                    return candidates
                except:
                    pass
            return []
    
    def _call_direct_openai(self, prompt: str) -> List[Dict[str, Any]]:
        """
        直接调用OpenAI API
        
        Args:
            prompt: 提示词
        
        Returns:
            Meta-Instruction候选列表
        """
        if self.openai_client is None:
            raise Exception("OpenAI客户端未初始化")
        
        messages = [
            {
                "role": "system",
                "content": "你是一个专业的机器人任务规划专家，擅长通过逆向工程生成Meta-Instructions。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        response = self.openai_client.chat.completions.create(
            model=self.openai_config.get("model", "gpt-4"),
            messages=messages,
            temperature=self.temperature,
            max_tokens=4000,  # 增加max_tokens，避免响应被截断
            response_format={"type": "json_object"}
        )
        
        result_text = response.choices[0].message.content
        
        # 检查响应是否为空
        if not result_text or not result_text.strip():
            logger.error("LLM返回空响应")
            return []
        
        # 解析JSON响应
        try:
            result = json.loads(result_text)
            candidates = result.get("candidates", [])
            if not candidates:
                logger.warning("LLM响应中没有candidates字段或candidates为空")
                # 尝试其他可能的字段名
                if "meta_instructions" in result:
                    candidates = result["meta_instructions"]
                elif "instructions" in result:
                    candidates = result["instructions"]
            return candidates
        except json.JSONDecodeError as e:
            logger.error(f"解析LLM响应失败: {e}")
            logger.error(f"响应内容（前1000字符）: {result_text[:1000]}")
            # 尝试提取JSON部分（如果响应包含其他文本）
            import re
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if json_match:
                try:
                    result = json.loads(json_match.group())
                    candidates = result.get("candidates", [])
                    logger.info(f"从响应中提取JSON成功，找到{len(candidates)}个候选")
                    return candidates
                except:
                    pass
            return []
    
    def _validate_candidates(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        验证和过滤Meta-Instruction候选
        
        Args:
            candidates: 候选列表
        
        Returns:
            验证后的候选列表
        """
        validated = []
        
        for candidate in candidates:
            # 检查必需字段
            if 'meta_instruction' not in candidate:
                logger.warning("候选缺少meta_instruction字段，跳过")
                continue
            
            meta_instruction = candidate['meta_instruction']
            
            # 验证元指令格式
            if not validate_meta_instruction(meta_instruction):
                logger.warning(f"元指令格式无效，跳过: {meta_instruction[:50]}")
                continue
            
            # 物理可行性检查（如果启用）
            if self.enable_physics_check:
                if not self._check_physics_feasibility(meta_instruction):
                    logger.warning(f"元指令物理上不可行，跳过: {meta_instruction[:50]}")
                    continue
            
            # 添加默认值
            if 'reasoning' not in candidate:
                candidate['reasoning'] = "未提供理由"
            if 'expected_outcome' not in candidate:
                candidate['expected_outcome'] = "未指定预期结果"
            if 'confidence' not in candidate:
                candidate['confidence'] = 0.5
            
            validated.append(candidate)
        
        return validated
    
    def _check_physics_feasibility(self, meta_instruction: str) -> bool:
        """
        检查Meta-Instruction的物理可行性
        
        Args:
            meta_instruction: 元指令文本
        
        Returns:
            True如果物理上可行
        """
        # 禁止的物理上不可能的指令
        forbidden_phrases = [
            "turn off gravity",
            "disable physics",
            "make object weightless",
            "remove friction completely",
            "teleport",
            "instantaneous",
        ]
        
        meta_instruction_lower = meta_instruction.lower()
        for phrase in forbidden_phrases:
            if phrase in meta_instruction_lower:
                logger.warning(f"检测到物理上不可能的指令: {phrase}")
                return False
        
        return True
    
    def generate_single_meta_instruction(
        self,
        task_description: str,
        failure_diagnosis: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        生成单个最佳Meta-Instruction（便捷方法）
        
        Args:
            task_description: 任务描述
            failure_diagnosis: 失败诊断
        
        Returns:
            最佳Meta-Instruction，如果失败返回None
        """
        candidates = self.generate_meta_instructions(task_description, failure_diagnosis)
        
        if candidates:
            return candidates[0]  # 返回置信度最高的
        else:
            return None

