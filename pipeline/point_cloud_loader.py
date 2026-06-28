import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Dict, Any, Optional


class PointCloudLoader:
    """统一点云加载器 - 采用纯 NumPy 契约，预留硬件扩展流"""
    
    def __init__(self):
        self.points: Optional[np.ndarray] = None  # 统一存储最终的 (N, 3) 或 (N, 6) NumPy 数组
        self.source_info: Dict[str, Any] = {}     # 记录当前数据源的元数据
        
    def load_from_file(self, file_path: str, remove_nan: bool = True) -> np.ndarray:
        """
        核心通道 1: 从本地文件 (PLY/PCD/XYZ) 载入点云
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"❌ 找不到指定的点云文件: {file_path}")
            
        print(f"[Loader] 正在从本地文件读取点云: {path.name}")
        
        # 使用 Open3D 进行底层读盘，随后立即转换为 NumPy 矩阵
        pcd = o3d.io.read_point_cloud(str(path))
        xyz = np.asarray(pcd.points, dtype=np.float32)
        
        # 兼容 RGB 颜色通道 (N, 3) -> (N, 6)
        if pcd.has_colors():
            rgb = np.asarray(pcd.colors, dtype=np.float32)
            self.points = np.hstack([xyz, rgb])
        else:
            self.points = xyz
            
        # 脏数据过滤
        if remove_nan:
            nan_mask = np.isnan(self.points).any(axis=1) | np.isinf(self.points).any(axis=1)
            self.points = self.points[~nan_mask]
            
        self.source_info = {
            "type": "file",
            "name": path.name,
            "total_points": self.points.shape[0],
            "has_color": pcd.has_colors()
        }
        return self.points

    def load_from_realsense_d435(self, config_params: Optional[Dict] = None) -> np.ndarray:
        """
        核心通道 2 (占位接口): 未来在此扩展 Intel RealSense D435i 硬件流
        💡 契约守则：未来填补此函数时，只需确保最终返回的是形状为 (N, 3) 或 (N, 6) 的 np.ndarray 即可。
        """
        print("[Loader] 🔌 检测到 D435 硬件通道触发（目前为 Mock 占位模式）")
        
        # =================================================================
        # TODO: 当硬件到位时，在此处编写 pyrealsense2 的数据捕获逻辑
        # 最终只需要把捕获的深度图和颜色图转成 NumPy 矩阵即可
        # =================================================================
        
        # 当前暂无硬件，我们生成一个临时的 Mock 空间立方体点云作为测试占位
        num_mock_points = 5000
        mock_xyz = np.random.rand(num_mock_points, 3).astype(np.float32)  # 生成 0~1 之间的随机三维坐标
        mock_rgb = np.ones((num_mock_points, 3), dtype=np.float32) * [0.0, 0.6, 1.0] # 赋予一层天蓝色
        
        self.points = np.hstack([mock_xyz, mock_rgb])  # 拼合成符合契约的 (N, 6) 矩阵
        
        self.source_info = {
            "type": "hardware_d435_mock",
            "total_points": self.points.shape[0],
            "has_color": True
        }
        return self.points

    def get_info(self) -> Dict[str, Any]:
        """获取当前点云源的元数据"""
        return self.source_info