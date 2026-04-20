"""
技能图模块的测试
"""

import pytest
import tempfile
import yaml
from pathlib import Path
from src.skill_graph import SkillGraph, SkillNode
from src.success_handler import LearningContract
from src.utils.config import Config


def test_skill_node():
    """测试技能节点"""
    node = SkillNode(
        skill_id="skill_001",
        meta_instruction="carefully grasp the cup handle and lift",
        preconditions={'object_on_table': True}
    )
    
    assert node.skill_id == "skill_001"
    assert node.validate() == True
    
    # 测试记录成功/失败
    node.record_success()
    assert node.success_count == 1
    assert node.get_success_rate() == 1.0
    
    node.record_failure()
    assert node.failure_count == 1
    assert node.get_success_rate() == 0.5
    
    # 测试转换为字典
    node_dict = node.to_dict()
    assert 'skill_id' in node_dict
    assert 'meta_instruction' in node_dict
    
    # 测试从字典创建
    node2 = SkillNode.from_dict(node_dict)
    assert node2.skill_id == node.skill_id


def test_skill_graph_add_node():
    """测试添加节点到技能图"""
    graph = SkillGraph()
    
    node = SkillNode(
        skill_id="skill_001",
        meta_instruction="grasp the cup"
    )
    
    assert graph.add_node(node) == True
    assert "skill_001" in graph.nodes
    assert len(graph.nodes) == 1


def test_skill_graph_add_edge():
    """测试添加依赖边"""
    graph = SkillGraph()
    
    node1 = SkillNode("skill_001", "grasp the object")
    node2 = SkillNode("skill_002", "lift the object")
    
    graph.add_node(node1)
    graph.add_node(node2)
    
    # 添加依赖：skill_001 enables skill_002
    assert graph.add_edge("skill_001", "skill_002", "enables") == True
    
    # 检查边是否存在
    assert graph.graph.has_edge("skill_001", "skill_002")


def test_skill_graph_cycle_detection():
    """测试循环检测"""
    graph = SkillGraph()
    
    node1 = SkillNode("skill_001", "grasp")
    node2 = SkillNode("skill_002", "lift")
    
    graph.add_node(node1)
    graph.add_node(node2)
    
    # 添加边
    graph.add_edge("skill_001", "skill_002")
    
    # 尝试添加会产生循环的边（应该被拒绝）
    assert graph.add_edge("skill_002", "skill_001") == False


def test_skill_graph_find_similar():
    """测试查找相似技能"""
    graph = SkillGraph()
    
    node1 = SkillNode("skill_001", "grasp the cup carefully")
    node2 = SkillNode("skill_002", "lift the cup")
    node3 = SkillNode("skill_003", "place the cup")
    
    graph.add_node(node1)
    graph.add_node(node2)
    graph.add_node(node3)
    
    # 查找与"grasp the cup"相似的技能
    similar = graph.find_similar_skills("grasp the cup", top_k=2)
    
    assert len(similar) > 0
    assert similar[0][0].skill_id == "skill_001"  # 应该最相似


def test_skill_graph_add_learning_contract():
    """测试从Learning Contract添加节点"""
    graph = SkillGraph()
    
    contract = LearningContract(
        skill_id="skill_001",
        meta_instruction="grasp the cup handle",
        preconditions={'cup_on_table': True}
    )
    
    assert graph.add_learning_contract(contract) == True
    assert "skill_001" in graph.nodes


def test_skill_graph_save_and_load():
    """测试保存和加载技能图"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建临时配置
        config_dict = {
            'paths': {
                'skill_graph_dir': tmpdir + '/skill_graph'
            },
            'skill_graph': {
                'storage_type': 'networkx',
                'auto_prune': False,
                'max_nodes': 1000
            }
        }
        import yaml
        import tempfile as tf
        with tf.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_dict, f)
            config_path = f.name
        
        try:
            config = Config(config_path)
            graph = SkillGraph(config)
            
            # 添加节点
            node1 = SkillNode("skill_001", "grasp")
            node2 = SkillNode("skill_002", "lift")
            graph.add_node(node1)
            graph.add_node(node2)
            graph.add_edge("skill_001", "skill_002")
            
            # 保存
            assert graph.save_graph() == True
            
            # 创建新图并加载
            graph2 = SkillGraph(config)
            assert len(graph2.nodes) == 2
            assert graph2.graph.has_edge("skill_001", "skill_002")
        finally:
            Path(config_path).unlink(missing_ok=True)


def test_skill_graph_get_prerequisites():
    """测试获取前置条件"""
    graph = SkillGraph()
    
    node1 = SkillNode("skill_001", "grasp")
    node2 = SkillNode("skill_002", "lift")
    
    graph.add_node(node1)
    graph.add_node(node2)
    graph.add_edge("skill_001", "skill_002")
    
    # skill_002的前置条件是skill_001
    prerequisites = graph.get_prerequisites("skill_002")
    assert len(prerequisites) == 1
    assert prerequisites[0].skill_id == "skill_001"


def test_skill_graph_statistics():
    """测试获取统计信息"""
    graph = SkillGraph()
    
    node1 = SkillNode("skill_001", "grasp")
    node1.record_success()
    node1.record_success()
    
    node2 = SkillNode("skill_002", "lift")
    node2.record_success()
    node2.record_failure()
    
    graph.add_node(node1)
    graph.add_node(node2)
    
    stats = graph.get_statistics()
    assert stats['node_count'] == 2
    assert stats['total_uses'] == 4
    assert stats['total_successes'] == 3
    assert stats['total_failures'] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

