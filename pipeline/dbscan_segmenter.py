"""
DBSCAN 聚类分割器
独立模块：将去除平面后的点云聚类为独立零件（纯 NumPy 接口版）
"""

import numpy as np
import open3d as o3d
from pathlib import Path
from typing import List, Dict, Any, Optional


class DBSCANSegmenter():
    """DBSCAN 聚类分割器 - 将去除平面后的点云聚类为独立零件 (输入输出均采用 NumPy 格式)"""
    
    def __init__(self,
                 eps: float = 0.03,
                 min_points: int = 50,
                 min_cluster_size: int = 10,
                 n_jobs: int = -1):
        """
        Args:
            eps: 邻域半径
            min_points: 核心点的最小邻居数
            min_cluster_size: 最小聚类点数（过滤噪声）
            n_jobs: 并行线程数，-1 表示全部
        """
        self.eps = eps
        self.min_points = min_points
        self.min_cluster_size = min_cluster_size
        self.n_jobs = n_jobs
        
        # 结果缓存
        self.labels: Optional[np.ndarray] = None
        self.n_clusters: int = 0
        self.n_noise: int = 0
        self.cluster_sizes: List[int] = []
        self.cluster_bboxes: List[Dict] = []
    
    def segment(self, pc_ndarray: np.ndarray) -> List[np.ndarray]:
        """
        DBSCAN 聚类，返回独立零件的 NumPy 矩阵列表
        
        Args:
            pc_ndarray: 输入点云，形状为 (N, 3) 或 (N, 6)
            
        Returns:
            按点数降序排列的零件点云列表 [[M1, K], [M2, K], ...]
        """
        n_points = pc_ndarray.shape[0]
        
        if n_points < self.min_points:
            print(f"[DBSCAN] Too few points ({n_points})")
            return [pc_ndarray] if n_points > 0 else []
        
        # 1. 提取前 3 列坐标，隐式转换供 Open3D 底层解算
        xyz_points = pc_ndarray[:, :3]
        temp_pcd = o3d.geometry.PointCloud()
        temp_pcd.points = o3d.utility.Vector3dVector(xyz_points)
        
        # 调用 Open3D 的 C++ DBSCAN 核心算法（返回标准标签 List）
        self.labels = np.array(
            temp_pcd.cluster_dbscan(
                eps=self.eps,
                min_points=self.min_points,
                print_progress=False
            )
        )
        
        # 2. 统计
        unique_labels = np.unique(self.labels)
        self.n_noise = np.sum(self.labels == -1)
        valid_labels = unique_labels[unique_labels >= 0]
        
        print(f"[DBSCAN] eps={self.eps}, min_points={self.min_points}")
        print(f"  Total: {n_points} points")
        print(f"  Clusters: {len(valid_labels)}")
        print(f"  Noise: {self.n_noise} ({100*self.n_noise/n_points:.1f}%)")
        
        # 3. 提取聚类物
        clusters = []
        self.cluster_sizes = []
        self.cluster_bboxes = []
        
        for label in valid_labels:
            indices = np.where(self.labels == label)[0]
            
            if len(indices) < self.min_cluster_size:
                continue
            
            # 纯 NumPy 切片：提取单件零件大矩阵 (保持 N 维特征，如包含颜色也完好保留)
            cluster_arr = pc_ndarray[indices]
            clusters.append(cluster_arr)
            self.cluster_sizes.append(len(indices))
            
            # 纯 NumPy 矩阵运算：快速推导 Axis-Aligned 包围盒 (Min/Max/Extent)
            part_xyz = cluster_arr[:, :3]
            min_bound = np.min(part_xyz, axis=0)
            max_bound = np.max(part_xyz, axis=0)
            extent = max_bound - min_bound
            center = (min_bound + max_bound) / 2.0
            
            self.cluster_bboxes.append({
                "center": center.tolist(),
                "extent": extent.tolist(),
                "n_points": len(indices)
            })
            
            print(f"  Cluster {label}: {len(indices)} pts, "
                  f"size=({extent[0]:.3f}, {extent[1]:.3f}, {extent[2]:.3f})")
        
        # 4. 纯 NumPy 索引处理：按点数降序排列
        if len(clusters) > 0:
            sorted_indices = np.argsort(self.cluster_sizes)[::-1]
            clusters = [clusters[i] for i in sorted_indices]
            self.cluster_sizes = [self.cluster_sizes[i] for i in sorted_indices]
            self.cluster_bboxes = [self.cluster_bboxes[i] for i in sorted_indices]
        
        self.n_clusters = len(clusters)
        print(f"  Valid clusters: {self.n_clusters} (>= {self.min_cluster_size} pts)")
        
        return clusters
    
    def get_info(self) -> Dict[str, Any]:
        return {
            "method": "DBSCAN",
            "eps": self.eps,
            "min_points": self.min_points,
            "n_clusters": self.n_clusters,
            "n_noise": self.n_noise,
            "cluster_sizes": self.cluster_sizes,
            "cluster_bboxes": self.cluster_bboxes,
        }
    