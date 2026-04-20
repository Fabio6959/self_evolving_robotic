"""
失败诊断模块

使用VLM（Vision-Language Model）分析失败的根本原因，与ManiAgent集成。
"""

from typing import Dict, Any, Optional, List
from pathlib import Path
import base64
import json

# 可选依赖：openai库
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

from src.utils.config import Config
from src.utils.logger import get_logger
from src.utils.file_io import image_to_base64, load_image

logger = get_logger()


class FailureDiagnoser:
    """失败诊断器，使用VLM分析失败的根本原因"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化失败诊断器
        
        Args:
            config: 配置对象
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        self.openai_client = self._init_openai_client()
        # 优先使用配置中的模型，如果没有则使用gpt-4o（更稳定，避免503错误）
        self.vlm_model = config.get("failure_analyzer.vlm_model", "gpt-4o")
        self.max_retries = config.get("failure_analyzer.max_retries", 3)
        self.timeout = config.get("failure_analyzer.timeout", 60.0)
    
    def _init_openai_client(self):
        """
        初始化OpenAI客户端（与ManiAgent Controller集成）
        
        Returns:
            OpenAI客户端实例，如果不可用则返回None
        """
        if not OPENAI_AVAILABLE:
            logger.warning("openai库未安装，失败诊断功能将不可用。请安装: pip install openai")
            return None
        
        try:
            openai_config = self.config.get_openai_config()
            api_key = openai_config.get("api_key")
            base_url = openai_config.get("base_url")
            
            if not api_key:
                logger.warning("OpenAI API key未设置，失败诊断功能将不可用")
                return None
            
            import httpx
            import os
            timeout_value = getattr(self, 'timeout', 120.0)  # 默认120秒
            # httpx.Client不支持proxies参数，需要通过环境变量控制
            # 如果环境变量中有socks代理，临时清除它
            old_proxy = os.environ.pop('ALL_PROXY', None)
            old_proxy_lower = os.environ.pop('all_proxy', None)
            try:
                http_client = httpx.Client(timeout=timeout_value)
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
            
            logger.info("OpenAI客户端初始化成功")
            return client
        
        except Exception as e:
            logger.exception(f"初始化OpenAI客户端失败: {e}")
            return None
    
    def diagnose(
        self,
        failure_data: Dict[str, Any],
        task_description: str
    ) -> Optional[Dict[str, Any]]:
        """
        诊断失败的根本原因
        
        Args:
            failure_data: 失败数据字典（由FailureCollector收集）
            task_description: 原始任务描述
        
        Returns:
            诊断结果字典，包含：
                - root_cause: 根本原因描述
                - symptoms: 症状列表
                - suggested_fix: 建议的修复方法
                - confidence: 置信度（0-1）
            如果诊断失败返回None
        """
        if self.openai_client is None:
            logger.error("OpenAI客户端未初始化，无法进行诊断")
            return None
        
        try:
            # 准备诊断提示词
            prompt = self._build_diagnosis_prompt(failure_data, task_description)
            
            # 准备图像数据
            images = self._prepare_images(failure_data)
            
            # 调用VLM进行诊断
            diagnosis_result = self._call_vlm(prompt, images, failure_data)
            
            # 解析诊断结果
            parsed_result = self._parse_diagnosis_result(diagnosis_result)
            
            logger.info(f"失败诊断完成: {parsed_result.get('root_cause', 'Unknown')[:50]}")
            return parsed_result
        
        except Exception as e:
            logger.exception(f"诊断失败时出错: {e}")
            return None
    
    def _build_diagnosis_prompt(
        self,
        failure_data: Dict[str, Any],
        task_description: str
    ) -> str:
        """
        构建诊断提示词
        
        Args:
            failure_data: 失败数据
            task_description: 任务描述
        
        Returns:
            提示词字符串
        """
        execution_result = failure_data.get('execution_result', {})
        proprioceptive_data = failure_data.get('proprioceptive_data', {})
        log_data = failure_data.get('log_data', {})
        
        prompt = f"""你是一个机器人任务失败分析专家。请分析以下任务失败的根本原因。

任务描述: {task_description}

执行结果:
- 成功标志: {execution_result.get('success', 'Unknown')}
- 执行步数: {execution_result.get('episode_steps', 'Unknown')}
- 失败原因: {execution_result.get('failure_reason', 'Unknown')}

本体感觉数据:
{json.dumps(proprioceptive_data, indent=2, ensure_ascii=False) if proprioceptive_data else '无'}

日志数据:
{json.dumps(log_data, indent=2, ensure_ascii=False) if log_data else '无'}

请分析失败的根本原因，并提供：
1. 根本原因（root_cause）: 详细描述失败的根本原因，例如"物体在抓取点因摩擦力不足而滑落"
2. 症状（symptoms）: 列出观察到的症状列表
3. 建议修复（suggested_fix）: 提供可能的修复方法
4. 置信度（confidence）: 0-1之间的数值

请以JSON格式返回结果，格式如下：
{{
    "root_cause": "详细描述根本原因",
    "symptoms": ["症状1", "症状2"],
    "suggested_fix": "建议的修复方法",
    "confidence": 0.85
}}
"""
        return prompt
    
    def _prepare_images(self, failure_data: Dict[str, Any]) -> List[str]:
        """
        准备图像数据（转换为base64）
        
        Args:
            failure_data: 失败数据
        
        Returns:
            base64编码的图像列表
        """
        images = []
        
        # 从images字段获取图像
        if 'images' in failure_data and failure_data['images']:
            for img in failure_data['images']:
                img_base64 = image_to_base64(img)
                if img_base64:
                    images.append(img_base64)
        
        # 从video_path加载关键帧（如果有）
        if 'video_path' in failure_data and failure_data['video_path']:
            # 这里可以添加从视频提取关键帧的逻辑
            # 暂时跳过，因为需要视频处理库
            pass
        
        return images
    
    def _call_vlm(
        self,
        prompt: str,
        images: List[str],
        failure_data: Dict[str, Any]
    ) -> Optional[str]:
        """
        调用VLM进行诊断
        
        Args:
            prompt: 文本提示词
            images: base64编码的图像列表
            failure_data: 失败数据（用于上下文）
        
        Returns:
            VLM返回的响应文本，如果失败返回None
        """
        if self.openai_client is None:
            return None
        
        try:
            # 构建消息
            messages = [
                {
                    "role": "system",
                    "content": "你是一个专业的机器人任务失败分析专家。请仔细分析失败的根本原因，而不是仅仅描述症状。"
                },
                {
                    "role": "user",
                    "content": []
                }
            ]
            
            # 添加文本提示
            messages[1]["content"].append({
                "type": "text",
                "text": prompt
            })
            
            # 添加图像（如果有）
            for img_base64 in images[:4]:  # 最多4张图像
                messages[1]["content"].append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_base64}"
                    }
                })
            
            # 调用API
            response = self.openai_client.chat.completions.create(
                model=self.vlm_model,
                messages=messages,
                max_tokens=1000,
                temperature=0.3  # 较低温度以获得更准确的诊断
            )
            
            result_text = response.choices[0].message.content
            logger.debug(f"VLM诊断响应: {result_text[:200]}...")
            return result_text
        
        except Exception as e:
            logger.exception(f"调用VLM失败: {e}")
            return None
    
    def _parse_diagnosis_result(self, vlm_response: Optional[str]) -> Dict[str, Any]:
        """
        解析VLM返回的诊断结果
        
        Args:
            vlm_response: VLM返回的响应文本
        
        Returns:
            解析后的诊断结果字典
        """
        if not vlm_response:
            return {
                "root_cause": "无法获取诊断结果",
                "symptoms": [],
                "suggested_fix": "请检查VLM服务是否正常",
                "confidence": 0.0
            }
        
        try:
            # 尝试从响应中提取JSON
            # 查找JSON代码块
            import re
            json_match = re.search(r'\{[^{}]*\}', vlm_response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                result = json.loads(json_str)
                
                # 验证必需字段
                required_fields = ['root_cause', 'symptoms', 'suggested_fix', 'confidence']
                for field in required_fields:
                    if field not in result:
                        logger.warning(f"诊断结果缺少字段: {field}")
                        if field == 'symptoms':
                            result[field] = []
                        elif field == 'confidence':
                            result[field] = 0.5
                        else:
                            result[field] = "未知"
                
                return result
            else:
                # 如果没有找到JSON，尝试直接解析整个响应
                logger.warning("未找到JSON格式的诊断结果，尝试直接解析")
                return {
                    "root_cause": vlm_response[:500],  # 截取前500字符
                    "symptoms": [],
                    "suggested_fix": "请查看根本原因",
                    "confidence": 0.5
                }
        
        except json.JSONDecodeError as e:
            logger.warning(f"解析诊断结果JSON失败: {e}")
            return {
                "root_cause": vlm_response[:500],
                "symptoms": [],
                "suggested_fix": "请查看根本原因",
                "confidence": 0.5
            }
        except Exception as e:
            logger.exception(f"解析诊断结果时出错: {e}")
            return {
                "root_cause": "解析诊断结果时出错",
                "symptoms": [],
                "suggested_fix": "请重试",
                "confidence": 0.0
            }
    
    def diagnose_simple(
        self,
        task_description: str,
        failure_reason: str,
        images: Optional[List] = None
    ) -> Optional[Dict[str, Any]]:
        """
        简化的诊断接口（不需要完整的failure_data）
        
        Args:
            task_description: 任务描述
            failure_reason: 失败原因
            images: 图像列表（可选）
        
        Returns:
            诊断结果字典
        """
        failure_data = {
            'task_description': task_description,
            'execution_result': {
                'success': False,
                'failure_reason': failure_reason
            },
            'images': images if images else [],
            'proprioceptive_data': {},
            'log_data': {}
        }
        
        return self.diagnose(failure_data, task_description)

