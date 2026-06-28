import numpy as np
from scipy.spatial import KDTree
from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
so_dir = current_dir / ".." / "Agglomerative_Superpoint" / "build"
so_dir_str = str(so_dir.resolve())
if so_dir_str not in sys.path:
    sys.path.append(so_dir_str)

import agglom_cpp  # C++ 聚类引擎扩展

class PointDataInitializer:
    def __init__(self, config, super_config):
        """
        config: 包含全局聚类参数（cluster_weights, internal_knn）
        super_config: 包含高自由度拓扑网格流转轴
        """
        self.config = config
        self.super_config = super_config

    def encode(self, pc_ndarray: np.ndarray):
        assert pc_ndarray.ndim == 2, "输入点云数组必须是 2 维矩阵 形状为 (N, 3) 或 (N, 6)"
        n_samples = len(pc_ndarray)
        assert n_samples > 0, "输入点云内没有任何点"

        # 1. 颜色通道自适应切割
        if pc_ndarray.shape[1] == 6:
            original_points = pc_ndarray[:, :3].astype(np.float32, copy=True)
            color = pc_ndarray[:, 3:].astype(np.float32, copy=True)
        else:
            original_points = pc_ndarray[:, :3].astype(np.float32, copy=True)
            color = None

        # 2. 🎯 核心状态点云池：显式将初始状态 '0' 映射到最原始输入的几何坐标
        state_pool = {
            '0': np.copy(original_points)
        }

        # 初始化输出容器
        super_masks = []
        knn_ids = []
        num_levels = [n_samples]  # 原始状态 '0' 的点数在循环前先加进去
        extra_display = []

        # 提取全局共享参数
        params = self.config['cluster_weights']
        internal_knn = self.config['internal_knn']

        # 3. 提取所有需要计算的实际步骤（排除初始状态 '0'），并按数字顺序排序推进
        stage_keys = sorted([k for k in self.super_config.keys() if k.isdigit() and k != '0'], key=int)

        for key in stage_keys:
            stage_cfg = self.super_config[key]
            start_state = stage_cfg['start_state']
            target = stage_cfg['target']
            k_val = stage_cfg['k']

            # 提取当前阶段依赖的基准点云数据
            if start_state not in state_pool:
                raise ValueError(f"❌ 拓扑路由错误: 步骤 '{key}' 依赖的状态 '{start_state}' 尚未被计算。")
            
            current_points = state_pool[start_state]
            curr_n = len(current_points)

            # --- A. 先根据开始状态计算当前层级的图卷积 KNN 邻域索引 ---
            if k_val is not None:
                actual_k = min(curr_n - 1, k_val)
                current_tree = KDTree(current_points)
                _, level_knn = current_tree.query(current_points, k=actual_k)
                # 处理单点无法构成多邻域的边界极端情况
                if level_knn.ndim == 1:
                    level_knn = level_knn[:, np.newaxis]
                knn_ids.append(level_knn.astype(np.int32))
            else:
                # 如果 k 为 None（如步骤 '4'），不计算该层的近邻图，填充 None 占位
                knn_ids.append(None)

            # --- B. 动态解析目标下采样点数 target_k ---
            if isinstance(target, str) and target.startswith("//"):
                div = int(target.replace("//", ""))
                target_k = max(1, n_samples // div)  # 比例模式统一基于原始总点数 n_samples 计算
            elif isinstance(target, int):
                target_k = target                    # 绝对定长模式
            else:
                raise ValueError(f"❌ 无法解析的 target 格式: {target}")

            # --- C. 调用 C++ 引擎进行超点网格聚合 ---
            cluster_knn_k = min(curr_n - 1, internal_knn)
            # 如果前面没有建树（k_val is None），这里需要新建一个树用于 C++ 的内部近邻搜索
            if k_val is None:
                current_tree = KDTree(current_points)
                
            _, cluster_knn_idx = current_tree.query(current_points, k=cluster_knn_k)
            if cluster_knn_idx.ndim == 1:
                cluster_knn_idx = cluster_knn_idx[:, np.newaxis]

            clf = agglom_cpp.Agglomerative(
                current_points, 
                cluster_knn_idx.astype(np.int32), 
                target_k, 
                *params
            )
            clf.run()

            # --- D. 离散化标签映射（计算 super_mask） ---
            stage_labels = np.array(clf.get_labels(), dtype=np.int32)
            unique_labels, inverse_indices = np.unique(stage_labels, return_inverse=True)
            num_clusters = len(unique_labels)

            # 追加计算得到的 super_mask 以及当前层的点数
            super_masks.append(inverse_indices.astype(np.int32)) 
            num_levels.append(num_clusters)

            # --- E. 质心池化：聚合生成当前阶段的代表超点坐标，并存入状态池 ---
            new_centroids = np.zeros((num_clusters, 3), dtype=np.float32)
            for j in range(num_clusters):
                new_centroids[j] = np.mean(current_points[inverse_indices == j], axis=0)
            
            # 存入状态池，允许后续步骤（如步骤 '4' 溯源 '1'）直接提取
            state_pool[key] = new_centroids
            extra_display.append(new_centroids)

        # 4. 打包输出结构
        outputs = {
            "pointcloud": original_points,
            "color": color,
            "super_masks": super_masks,
            "knn_ids": knn_ids,
            "num_levels": np.array(num_levels, dtype=np.int32),
            "extra_display": extra_display
        }

        return outputs