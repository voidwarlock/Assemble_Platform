"""
数字化装配流水线中央调度器（NumPy 精准多子窗口路由 - 多零件层级自适应版）
"""

import numpy as np
import open3d as o3d
import torch
from PIL import Image
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

# 导入已经 NumPy 化的核心组件
from pipeline.point_cloud_loader import PointCloudLoader
from pipeline.ransac_plane_remover import RANSACPlaneRemover
from pipeline.dbscan_segmenter import DBSCANSegmenter
from pipeline.data_process import PointDataInitializer
from pipeline.matcher import Matcher


class PointCloudPipelineManager:
    def __init__(self):
        """
        🚀 数字化装配强状态流水线常驻内存中心 (NumPy 统一矩阵域)
        """
        # 开辟 5 个核心步骤的常驻内存缓存槽
        self.cache = {
            1: None,  # Step 1: 原始场景点云 (N, 3) 或 (N, 6) 的 np.ndarray
            2: None,  # Step 2: 复合字典 {"objects": (M, K) np.ndarray, "plane": (P, K) np.ndarray}
            3: None,  # Step 3: DBSCAN 分割出来的零件列表 [np.ndarray, np.ndarray, ...]
            4: {
                "prepared_data": None,   # 算法准入数据列表: [result_dict_part_0, result_dict_part_1, ...]
                "extra_display": None    # 🎯 存储每个零件对应的多层级质心点云: { pc_idx: [centroids_stage1, centroids_stage2, ...], ... }
            },
            5: None   # Step 5: 最终的多模态 ReID 匹配报告
        }
        
        # 常驻的重模型实例，避免反复初始化浪费显存
        self.matcher = None

    def _clear_subsequent_cache(self, current_step: int):
        """
        🧹 核心截断机制：当某一步被触发重新计算时，主动丢弃其后续步骤的所有失效缓存
        """
        for s in range(current_step + 1, 6):
            if s == 4:
                if self.cache[4]["prepared_data"] is not None:
                    print(f"🔥 [数据截断] 检测到 Step {current_step} 参数重算，已主动释放 Step 4 拓扑缓存")
                    self.cache[4] = {"prepared_data": None, "extra_display": None}
            else:
                if self.cache[s] is not None:
                    print(f"🔥 [数据截断] 检测到 Step {current_step} 参数重算，已主动释放 Step {s} 的过时内存缓存")
                    self.cache[s] = None

    # ==================================================================
    # ⚙️ 核心流转接口 (对应前端 5 步执行动作)
    # ==================================================================

    def execute_step_1(self, input_path: str, source_type: str = "file"):
        """Step 1: 统一步骤加载点云"""
        print(f"\n[Pipeline] 正在执行 Step 1, 数据源类型: {source_type}")
        loader = PointCloudLoader()
        
        if source_type == "file":
            pc_ndarray = loader.load_from_file(input_path)
        elif source_type == "d435":
            pc_ndarray = loader.load_from_realsense_d435()
        else:
            raise ValueError(f"❌ 不支持的数据源类型: {source_type}")
        
        self.cache[1] = pc_ndarray
        self._clear_subsequent_cache(current_step=1)
        return {"total_points": pc_ndarray.shape[0]}

    def execute_step_2(self, ransac_threshold: float):
        """Step 2: RANSAC 平面与物体双向分离"""
        raw_pc_ndarray = self.cache[1]
        if raw_pc_ndarray is None:
            raise ValueError("❌ 状态异常：无法获取第一步的原始数据，请先执行第一步")
            
        print(f"\n[Pipeline] 正在执行 Step 2, RANSAC 过滤 (Threshold={ransac_threshold})")
        plane_remover = RANSACPlaneRemover(distance_threshold=ransac_threshold, max_iterations=1000)
        
        objects_points, plane_points = plane_remover.segment(raw_pc_ndarray)
        self.cache[2] = {
            "objects": objects_points,
            "plane": plane_points
        }
        self._clear_subsequent_cache(current_step=2)
        
        return {
            "remaining_objects_points": objects_points.shape[0],
            "plane_points_count": plane_points.shape[0]
        }

    def execute_step_3(self, dbscan_eps: float, dbscan_min_points: int):
        """Step 3: DBSCAN 实例零件聚类分割"""
        step2_cache = self.cache[2]
        if step2_cache is None or "objects" not in step2_cache:
            raise ValueError("❌ 状态异常：无法获取第二步 RANSAC 的物体处理结果")
            
        objects_ndarray = step2_cache["objects"]
        print(f"\n[Pipeline] 正在执行 Step 3, DBSCAN 分割 (Eps={dbscan_eps}, MinPts={dbscan_min_points})")
        segmenter = DBSCANSegmenter(eps=dbscan_eps, min_points=dbscan_min_points, min_cluster_size=10)
        
        part_ndarray_list = segmenter.segment(objects_ndarray)
        self.cache[3] = part_ndarray_list
        self._clear_subsequent_cache(current_step=3)
        
        parts_summary = []
        for idx, part in enumerate(part_ndarray_list):
            parts_summary.append({
                "part_index": idx,
                "points_count": part.shape[0]
            })
        return {"clusters_found": len(part_ndarray_list), "parts": parts_summary}

    def execute_step_4(self, config: dict):
        """
        🎯 Step 4: 拓扑层级自适应编码
        这里完美适配全新数字 DAG 拓扑的 PointDataInitializer 接口
        """
        super_config = {
            '1' : {
                'start_state': '0',
                'target' : '//8',
                'k' : 20
            },
            '2' : {
                'start_state': '1',
                'target' : '//16',
                'k' : 20
            },
            '3' : {
                'start_state': '2',
                'target' : '//32',
                'k' : 20
            },
            '4' : {
                'start_state': '1',
                'target' : 512,
                'k' : None
            }
        }
        part_ndarray_list = self.cache[3]
        if part_ndarray_list is None:
            raise ValueError("❌ 状态异常：无法获取第三步的部件分割列表")
            
        print(f"\n[Pipeline] 正在执行 Step 4, 启动多零件自适应拓扑群组聚合...")
        
        # 同时传入基础配置与拓扑有向图配置进行实例化
        initializer = PointDataInitializer(config=config, super_config=super_config)
        
        prepared_data_list = []
        extra_display_dict = {}
        
        # 逐个零件做独立无损拓扑提取
        for idx, part_pc in enumerate(part_ndarray_list):
            print(f" ⚙️ 正在处理 Part {idx}, 原始特征点数: {part_pc.shape[0]}")
            
            # 直接提取新版 initializer 处理后的全量结果字典
            result_dict = initializer.encode(part_pc)
            part_extra = result_dict.pop("extra_display")

            for list_field in ["super_masks", "knn_ids"]:
                if list_field in result_dict and result_dict[list_field] is not None:
                    result_dict[list_field] = [x for x in result_dict[list_field] if x is not None]

            prepared_data_list.append(result_dict)
            extra_display_dict[idx] = part_extra
            
        # 稳妥写入单例的常驻强状态缓存槽
        self.cache[4]["prepared_data"] = prepared_data_list
        self.cache[4]["extra_display"] = extra_display_dict
        
        self._clear_subsequent_cache(current_step=4)
        return {"encoded_parts_count": len(prepared_data_list)}

    def execute_step_5(self, cfg_file: str, ckpt_path: str, images_database: dict, device: str = "cuda"):
        """Step 5: 多模态深度学习匹配推理"""
        prepared_pointcloud_data = self.cache[4]["prepared_data"]
        if prepared_pointcloud_data is None:
            raise ValueError("❌ 状态异常：无法获取第四步编码特征数据")
            
        print(f"\n[Pipeline] 正在执行 Step 5, 启动深度学习模型配对...")
        
        if self.matcher is None:
            self.matcher = Matcher(cfg_file=cfg_file, ckpt_path=ckpt_path, device=device)
            
        prepared_images_data = []
        for part_id, img_path in images_database.items():
            try:
                prepared_images_data.append((part_id, Image.open(img_path).convert("RGB")))
            except Exception as e:
                print(f" ⚠️ [Pipeline Error] 零件 {part_id} 对应的图片路径 {img_path} 解析失败: {e}")

        match_results = self.matcher.match(prepared_pointcloud_data, prepared_images_data)
        self.cache[5] = match_results
        return match_results

    # ==================================================================
    # 🎨 跨文件数据桥梁：满足前端多子窗口、子通道切换的数据拉取接口
    # ==================================================================
    
    def get_render_points(self, step_id: int, sub_channel: int = 0, pc_idx: int = 0) -> list:
        """
        根据前端传入的参数，高效切片并转换为 JS 接受的 list[[x,y,z], ...]
        完美承接 Step 4 新拓扑架构下的多子窗口动态路由渲染
        """
        if step_id == 1:
            target_data = self.cache[1]
            return target_data.tolist() if target_data is not None else []
            
        elif step_id == 2:
            target_data = self.cache[2]
            if target_data is None: return []
            if sub_channel == 1: # 桌面底座点云
                return target_data["plane"].tolist()
            return target_data["objects"].tolist() # 悬浮零件干净物体点云
            
        elif step_id == 3:
            target_data = self.cache[3]
            if target_data is None: return []
            
            if sub_channel == 0:
                all_points = []
                for part_arr in target_data:
                    all_points.extend(part_arr.tolist())
                return all_points
            else:
                p_idx = sub_channel - 1
                if 0 <= p_idx < len(target_data):
                    return target_data[p_idx].tolist()
                return []
            
        elif step_id == 4:
            step4_dict = self.cache[4]
            if step4_dict["extra_display"] is None or step4_dict["prepared_data"] is None: 
                return []
            
            # 获取指定零件的全部层级质心列表
            part_extra_list = step4_dict["extra_display"].get(pc_idx)
            if part_extra_list is None: 
                return []
            
            if sub_channel == 0:
                # 🎯 对应状态链中的状态 '0'：展示该零件未下采样前的算法输入状态（即最原始分割出的几何点云）
                return step4_dict["prepared_data"][pc_idx]["pointcloud"].tolist()
            else:
                # 🎯 路由规则：前端多窗口通过切换 sub_channel (1, 2, 3, 4) 分别对应 super_config 里的实际计算步骤 ('1', '2', '3', '4')
                view_idx = sub_channel - 1  # 1->步骤'1', 2->步骤'2', 3->步骤'3', 4->步骤'4'
                if 0 <= view_idx < len(part_extra_list):
                    pc_view = part_extra_list[view_idx]
                    if isinstance(pc_view, np.ndarray):
                        return pc_view.tolist()
                return []
            
        return []

    def get_cached_step_data(self, step_id: int) -> dict:
        """
        返回前端回看/preview 需要的轻量步骤摘要，不包含大体积点云矩阵。
        """
        if step_id == 1:
            target_data = self.cache[1]
            return {"total_points": int(target_data.shape[0])} if target_data is not None else {}

        if step_id == 2:
            target_data = self.cache[2]
            if target_data is None:
                return {}
            return {
                "remaining_objects_points": int(target_data["objects"].shape[0]),
                "plane_points_count": int(target_data["plane"].shape[0])
            }

        if step_id == 3:
            target_data = self.cache[3]
            if target_data is None:
                return {}
            return {
                "clusters_found": len(target_data),
                "parts": [
                    {"part_index": idx, "points_count": int(part.shape[0])}
                    for idx, part in enumerate(target_data)
                ]
            }

        if step_id == 4:
            prepared_data = self.cache[4]["prepared_data"]
            return {"encoded_parts_count": len(prepared_data)} if prepared_data is not None else {}

        if step_id == 5:
            return self.cache[5] or {}

        return {}



# 全局单例
pipeline_center = PointCloudPipelineManager()
