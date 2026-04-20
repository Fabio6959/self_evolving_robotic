"""
文件I/O工具模块的测试
"""

import pytest
import tempfile
import json
import numpy as np
from pathlib import Path
from PIL import Image
from src.utils.file_io import (
    save_dict_to_json,
    load_dict_from_json,
    save_pickle,
    load_pickle,
    save_image,
    load_image,
    image_to_base64,
    ensure_dir
)


def test_save_and_load_json():
    """测试JSON文件的保存和加载"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        test_file = f.name
    
    try:
        test_data = {
            'name': 'test',
            'value': 123,
            'nested': {'key': 'value'}
        }
        
        # 保存
        assert save_dict_to_json(test_data, test_file) == True
        
        # 加载
        loaded_data = load_dict_from_json(test_file)
        assert loaded_data == test_data
        
        # 测试默认值
        non_existent = load_dict_from_json('non_existent.json', default={'default': True})
        assert non_existent == {'default': True}
    finally:
        Path(test_file).unlink(missing_ok=True)


def test_save_and_load_pickle():
    """测试pickle文件的保存和加载"""
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        test_file = f.name
    
    try:
        test_data = {
            'array': np.array([1, 2, 3]),
            'list': [1, 2, 3],
            'nested': {'key': 'value'}
        }
        
        # 保存
        assert save_pickle(test_data, test_file) == True
        
        # 加载
        loaded_data = load_pickle(test_file)
        assert np.array_equal(loaded_data['array'], test_data['array'])
        assert loaded_data['list'] == test_data['list']
    finally:
        Path(test_file).unlink(missing_ok=True)


def test_save_and_load_image():
    """测试图像的保存和加载"""
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as test_file:
        test_path = test_file.name
    
    try:
        # 创建测试图像（numpy数组）
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # 保存
        assert save_image(test_image, test_path) == True
        
        # 加载
        loaded_image = load_image(test_path)
        assert loaded_image is not None
        assert isinstance(loaded_image, Image.Image)
        
        # 测试PIL Image
        pil_image = Image.new('RGB', (50, 50), color='red')
        assert save_image(pil_image, test_path) == True
    finally:
        Path(test_path).unlink(missing_ok=True)


def test_image_to_base64():
    """测试图像转base64"""
    # 创建测试图像
    test_image = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
    
    # 转换
    base64_str = image_to_base64(test_image)
    assert base64_str is not None
    assert isinstance(base64_str, str)
    assert len(base64_str) > 0


def test_ensure_dir():
    """测试目录创建"""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_dir = Path(tmpdir) / "test" / "nested" / "dir"
        
        # 创建目录
        result = ensure_dir(test_dir)
        assert result.exists()
        assert result.is_dir()
        
        # 再次调用不应该出错
        result2 = ensure_dir(test_dir)
        assert result2.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

