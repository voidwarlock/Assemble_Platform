"""
RANSAC 平面去除器
独立模块：检测并分离点云中的物体和平面（纯 NumPy 接口解包版）
"""

import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Dict, Any, Tuple, Optional


class RANSACPlaneRemover():
    """RANSAC 平面分割器 - 分离桌面与物体 (输入输出均采用 NumPy 格式)"""
    
    def __init__(self,
                 distance_threshold: float = 0.005,
                 max_iterations: int = 1000,
                 ransac_n: int = 3):
        """
        Args:
            distance_threshold: 点到平面的距离阈值
            max_iterations: 最大迭代次数
            ransac_n: 拟合平面的最小点数
        """
        self.distance_threshold = distance_threshold
        self.max_iterations = max_iterations
        self.ransac_n = ransac_n
        
        # 结果缓存
        self.plane_model: Optional[np.ndarray] = None
        self.plane_inliers: Optional[np.ndarray] = None
        self.plane_normal: Optional[np.ndarray] = None
        self.inlier_ratio: float = 0.0
        
        self.objects_points: Optional[np.ndarray] = None  # 过滤后的非平面物体点云 (M, K)
        self.plane_points: Optional[np.ndarray] = None    # 被剔除的平面点云 (P, K)
    
    def segment(self, pc_ndarray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        去除平面，将点云完全解离为“物体”与“平面”两部分
        
        Args:
            pc_ndarray: 输入点云，形状为 (N, 3)[仅坐标] 或 (N, 6)[坐标+颜色]
            
        Returns:
            (objects_points, plane_points) -> 包含两个 NumPy 数组的元组
        """
        n_points = pc_ndarray.shape[0]
        
        if n_points < self.ransac_n:
            print(f"[RANSAC] Too few points ({n_points})")
            self.objects_points = pc_ndarray
            self.plane_points = np.empty((0, pc_ndarray.shape[1]), dtype=np.float32)
            return self.objects_points, self.plane_points
        
        # 1. 隐式转换坐标供 Open3D 解算平面
        xyz_points = pc_ndarray[:, :3]
        temp_pcd = o3d.geometry.PointCloud()
        temp_pcd.points = o3d.utility.Vector3dVector(xyz_points)
        
        # 2. 拟合平面
        plane_model, plane_inliers_list = temp_pcd.segment_plane(
            distance_threshold=self.distance_threshold,
            ransac_n=self.ransac_n,
            num_iterations=self.max_iterations
        )
        
        self.plane_model = np.array(plane_model)
        self.plane_inliers = np.array(plane_inliers_list)
        
        # 3. 计算平面法向量
        a, b, c, d = self.plane_model
        self.plane_normal = np.array([a, b, c])
        self.plane_normal = self.plane_normal / np.linalg.norm(self.plane_normal)
        
        # 4. 统计
        n_inliers = len(self.plane_inliers)
        self.inlier_ratio = n_inliers / n_points
        
        print(f"[RANSAC] Plane found:")
        print(f"  Normal: ({self.plane_normal[0]:.3f}, {self.plane_normal[1]:.3f}, {self.plane_normal[2]:.3f})")
        print(f"  Inliers: {n_inliers}/{n_points} ({self.inlier_ratio*100:.1f}%)")
        
        # 5. 利用布尔掩码完美分离物体和平面（强力保留 RGB 颜色通道）
        inlier_mask = np.zeros(n_points, dtype=bool)
        inlier_mask[self.plane_inliers] = True
        
        self.objects_points = pc_ndarray[~inlier_mask]  # 非平面物体
        self.plane_points = pc_ndarray[inlier_mask]     # 地面/桌面平面
        
        print(f"  Objects: {self.objects_points.shape[0]} points | Plane: {self.plane_points.shape[0]} points")
        
        return self.objects_points, self.plane_points
    
    def get_info(self) -> Dict[str, Any]:
        return {
            "method": "RANSAC",
            "distance_threshold": self.distance_threshold,
            "max_iterations": self.max_iterations,
            "plane_normal": self.plane_normal.tolist() if self.plane_normal is not None else None,
            "plane_d": float(self.plane_model[3]) if self.plane_model is not None else None,
            "inlier_count": len(self.plane_inliers) if self.plane_inliers is not None else 0,
            "inlier_ratio": self.inlier_ratio,
        }
    