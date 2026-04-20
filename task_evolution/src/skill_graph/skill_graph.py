"""
技能图模块

实现Skill Graph数据结构，用于存储和管理技能及其依赖关系。
"""

from typing import Dict, Any, Optional, List, Set, Tuple
from pathlib import Path
import json
import networkx as nx
from src.utils.config import Config
from src.utils.logger import get_logger
from src.utils.file_io import save_dict_to_json, load_dict_from_json, ensure_dir
from src.skill_graph.skill_node import SkillNode
from src.success_handler.learning_contract import LearningContract

logger = get_logger()


class SkillGraph:
    """技能图，存储技能节点和依赖关系"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化技能图
        
        Args:
            config: 配置对象
        """
        if config is None:
            from src.utils.config import load_config
            config = load_config()
        
        self.config = config
        self.graph = nx.DiGraph()  # 有向图，表示依赖关系
        self.nodes: Dict[str, SkillNode] = {}  # skill_id -> SkillNode
        
        # 配置
        self.storage_type = config.get("skill_graph.storage_type", "networkx")
        self.auto_prune = config.get("skill_graph.auto_prune", True)
        self.max_nodes = config.get("skill_graph.max_nodes", 1000)
        
        # 存储路径
        self.graph_dir = Path(config.get("paths.skill_graph_dir", "data/skill_graph"))
        ensure_dir(self.graph_dir)
        
        # 加载已存在的图
        self._load_graph()
    
    def add_node(self, node: SkillNode) -> bool:
        """
        添加技能节点到图中
        
        Args:
            node: 技能节点
        
        Returns:
            True如果添加成功
        """
        try:
            if not node.validate():
                logger.warning(f"节点验证失败，无法添加: {node.skill_id}")
                return False
            
            # 添加到NetworkX图
            self.graph.add_node(
                node.skill_id,
                **node.to_dict()
            )
            
            # 保存到节点字典
            self.nodes[node.skill_id] = node
            
            logger.info(f"技能节点已添加: {node.skill_id}")
            
            # 自动修剪（如果启用）
            if self.auto_prune and len(self.nodes) > self.max_nodes:
                self._prune_graph()
            
            return True
        
        except Exception as e:
            logger.exception(f"添加节点时出错: {e}")
            return False
    
    def add_edge(self, from_skill_id: str, to_skill_id: str, 
                 edge_type: str = "enables") -> bool:
        """
        添加依赖边
        
        Args:
            from_skill_id: 源技能ID（前置技能）
            to_skill_id: 目标技能ID（依赖技能）
            edge_type: 边类型（"enables", "prerequisite", "similar"等）
        
        Returns:
            True如果添加成功
        """
        try:
            if from_skill_id not in self.nodes:
                logger.warning(f"源节点不存在: {from_skill_id}")
                return False
            
            if to_skill_id not in self.nodes:
                logger.warning(f"目标节点不存在: {to_skill_id}")
                return False
            
            # 检查是否会产生循环
            if self._would_create_cycle(from_skill_id, to_skill_id):
                logger.warning(f"添加边会产生循环，跳过: {from_skill_id} -> {to_skill_id}")
                return False
            
            # 添加到NetworkX图
            self.graph.add_edge(
                from_skill_id,
                to_skill_id,
                edge_type=edge_type
            )
            
            logger.debug(f"依赖边已添加: {from_skill_id} -> {to_skill_id} ({edge_type})")
            return True
        
        except Exception as e:
            logger.exception(f"添加边时出错: {e}")
            return False
    
    def _would_create_cycle(self, from_id: str, to_id: str) -> bool:
        """
        检查添加边是否会产生循环
        
        Args:
            from_id: 源节点ID
            to_id: 目标节点ID
        
        Returns:
            True如果会产生循环
        """
        # 临时添加边
        self.graph.add_edge(from_id, to_id)
        
        # 检查是否有循环
        try:
            has_cycle = not nx.is_directed_acyclic_graph(self.graph)
        except Exception:
            has_cycle = True
        
        # 移除临时边
        if self.graph.has_edge(from_id, to_id):
            self.graph.remove_edge(from_id, to_id)
        
        return has_cycle
    
    def add_learning_contract(self, contract: LearningContract) -> bool:
        """
        从Learning Contract添加节点
        
        Args:
            contract: Learning Contract
        
        Returns:
            True如果添加成功
        """
        try:
            if not contract.validate():
                logger.warning("Learning Contract验证失败，无法添加到图")
                return False
            
            # 转换为SkillNode
            node = SkillNode(
                skill_id=contract.skill_id,
                meta_instruction=contract.meta_instruction,
                preconditions=contract.preconditions,
                validation_logic=contract.validation_logic
            )
            
            return self.add_node(node)
        
        except Exception as e:
            logger.exception(f"从Learning Contract添加节点时出错: {e}")
            return False
    
    def find_similar_skills(self, meta_instruction: str, 
                           top_k: int = 5) -> List[Tuple[SkillNode, float]]:
        """
        查找相似的技能（基于元指令的语义相似度）
        
        Args:
            meta_instruction: 元指令
            top_k: 返回前k个最相似的
        
        Returns:
            (SkillNode, 相似度) 元组列表
        """
        # 简单的基于关键词的相似度（后续可以改进为使用embedding）
        meta_lower = meta_instruction.lower()
        meta_words = set(meta_lower.split())
        
        similarities = []
        
        for node in self.nodes.values():
            node_instruction_lower = node.meta_instruction.lower()
            node_words = set(node_instruction_lower.split())
            
            # 计算Jaccard相似度
            intersection = len(meta_words & node_words)
            union = len(meta_words | node_words)
            similarity = intersection / union if union > 0 else 0.0
            
            similarities.append((node, similarity))
        
        # 按相似度排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def get_prerequisites(self, skill_id: str) -> List[SkillNode]:
        """
        获取技能的前置条件（依赖的技能）
        
        Args:
            skill_id: 技能ID
        
        Returns:
            前置技能节点列表
        """
        if skill_id not in self.nodes:
            return []
        
        prerequisites = []
        for pred_id in self.graph.predecessors(skill_id):
            if pred_id in self.nodes:
                prerequisites.append(self.nodes[pred_id])
        
        return prerequisites
    
    def get_dependent_skills(self, skill_id: str) -> List[SkillNode]:
        """
        获取依赖此技能的技能列表
        
        Args:
            skill_id: 技能ID
        
        Returns:
            依赖此技能的节点列表
        """
        if skill_id not in self.nodes:
            return []
        
        dependents = []
        for succ_id in self.graph.successors(skill_id):
            if succ_id in self.nodes:
                dependents.append(self.nodes[succ_id])
        
        return dependents
    
    def infer_dependencies(self, new_node: SkillNode) -> List[Tuple[str, str]]:
        """
        自动推断新节点的依赖关系（基于语义和成功模式）
        
        Args:
            new_node: 新节点
        
        Returns:
            (from_skill_id, to_skill_id) 元组列表，表示应该添加的边
        """
        dependencies = []
        
        # 查找相似技能
        similar_skills = self.find_similar_skills(new_node.meta_instruction, top_k=3)
        
        for similar_node, similarity in similar_skills:
            if similarity > 0.3:  # 相似度阈值
                # 如果相似技能的成功率高，可能可以作为前置条件
                if similar_node.get_success_rate() > 0.7:
                    dependencies.append((similar_node.skill_id, new_node.skill_id))
        
        return dependencies
    
    def save_graph(self, file_path: Optional[Path] = None) -> bool:
        """
        保存技能图到文件
        
        Args:
            file_path: 保存路径，如果为None则使用默认路径
        
        Returns:
            True如果保存成功
        """
        try:
            if file_path is None:
                file_path = self.graph_dir / "skill_graph.json"
            
            # 准备保存数据
            graph_data = {
                'nodes': {node_id: node.to_dict() for node_id, node in self.nodes.items()},
                'edges': [
                    {
                        'from': from_id,
                        'to': to_id,
                        'edge_type': self.graph[from_id][to_id].get('edge_type', 'enables')
                    }
                    for from_id, to_id in self.graph.edges()
                ],
                'metadata': {
                    'node_count': len(self.nodes),
                    'edge_count': len(self.graph.edges()),
                    'storage_type': self.storage_type
                }
            }
            
            if save_dict_to_json(graph_data, file_path):
                logger.info(f"技能图已保存: {file_path}")
                return True
            else:
                logger.error(f"保存技能图失败: {file_path}")
                return False
        
        except Exception as e:
            logger.exception(f"保存技能图时出错: {e}")
            return False
    
    def _load_graph(self) -> bool:
        """
        从文件加载技能图
        
        Returns:
            True如果加载成功
        """
        try:
            graph_file = self.graph_dir / "skill_graph.json"
            
            if not graph_file.exists():
                logger.info("技能图文件不存在，创建新图")
                return True
            
            graph_data = load_dict_from_json(graph_file)
            
            if not graph_data:
                logger.warning("技能图文件为空")
                return False
            
            # 加载节点
            nodes_data = graph_data.get('nodes', {})
            for node_id, node_data in nodes_data.items():
                try:
                    node = SkillNode.from_dict(node_data)
                    self.nodes[node_id] = node
                    self.graph.add_node(node_id, **node.to_dict())
                except Exception as e:
                    logger.warning(f"加载节点失败 {node_id}: {e}")
            
            # 加载边
            edges_data = graph_data.get('edges', [])
            for edge_data in edges_data:
                try:
                    from_id = edge_data['from']
                    to_id = edge_data['to']
                    edge_type = edge_data.get('edge_type', 'enables')
                    
                    if from_id in self.nodes and to_id in self.nodes:
                        self.graph.add_edge(from_id, to_id, edge_type=edge_type)
                except Exception as e:
                    logger.warning(f"加载边失败: {e}")
            
            logger.info(f"技能图已加载: {len(self.nodes)}个节点, {len(self.graph.edges())}条边")
            return True
        
        except Exception as e:
            logger.exception(f"加载技能图时出错: {e}")
            return False
    
    def _prune_graph(self):
        """
        修剪技能图（移除很少使用的节点）
        """
        if len(self.nodes) <= self.max_nodes:
            return
        
        # 按使用频率排序
        node_usage = [
            (node_id, node.success_count + node.failure_count)
            for node_id, node in self.nodes.items()
        ]
        node_usage.sort(key=lambda x: x[1])
        
        # 移除使用最少的节点
        nodes_to_remove = node_usage[:len(self.nodes) - self.max_nodes]
        
        for node_id, _ in nodes_to_remove:
            self.remove_node(node_id)
        
        logger.info(f"技能图已修剪，移除了{len(nodes_to_remove)}个节点")
    
    def remove_node(self, skill_id: str) -> bool:
        """
        移除技能节点
        
        Args:
            skill_id: 技能ID
        
        Returns:
            True如果移除成功
        """
        try:
            if skill_id not in self.nodes:
                logger.warning(f"节点不存在: {skill_id}")
                return False
            
            # 从NetworkX图移除
            self.graph.remove_node(skill_id)
            
            # 从节点字典移除
            del self.nodes[skill_id]
            
            logger.info(f"技能节点已移除: {skill_id}")
            return True
        
        except Exception as e:
            logger.exception(f"移除节点时出错: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取技能图统计信息
        
        Returns:
            统计信息字典
        """
        total_uses = sum(node.success_count + node.failure_count for node in self.nodes.values())
        total_successes = sum(node.success_count for node in self.nodes.values())
        total_failures = sum(node.failure_count for node in self.nodes.values())
        
        return {
            'node_count': len(self.nodes),
            'edge_count': len(self.graph.edges()),
            'total_uses': total_uses,
            'total_successes': total_successes,
            'total_failures': total_failures,
            'overall_success_rate': total_successes / total_uses if total_uses > 0 else 0.0,
            'average_node_depth': self._calculate_average_depth(),
        }
    
    def _calculate_average_depth(self) -> float:
        """计算平均节点深度"""
        if len(self.nodes) == 0:
            return 0.0
        
        depths = []
        for node_id in self.nodes.keys():
            # 计算从根节点到该节点的最长路径长度
            try:
                # 找到所有根节点（没有前置条件的节点）
                roots = [n for n in self.nodes.keys() if len(list(self.graph.predecessors(n))) == 0]
                
                if roots:
                    max_depth = 0
                    for root in roots:
                        try:
                            if nx.has_path(self.graph, root, node_id):
                                path_length = nx.shortest_path_length(self.graph, root, node_id)
                                max_depth = max(max_depth, path_length)
                        except nx.NetworkXNoPath:
                            pass
                    depths.append(max_depth)
                else:
                    depths.append(0)
            except Exception:
                depths.append(0)
        
        return sum(depths) / len(depths) if depths else 0.0

