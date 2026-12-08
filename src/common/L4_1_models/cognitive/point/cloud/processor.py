#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
点云处理器 - 处理和优化点云数据
"""

import numpy as np


from common.L3_0_base import BaseModule
class PointCloudFilter(BaseModule):
    """点云过滤器"""

    def __init__(self):
        """初始化点云过滤器"""

    def statistical_outlier_removal(self, points, k=20, std_ratio=2.0):
        """
        统计离群点移除

        Args:
          points: 点云
          k: 近邻点数量
          std_ratio: 标准差阈值

        Returns:
          filtered_points: 过滤后的点云
        """
        if len(points) < k:
            return points

        filtered_points = []

        # 计算每个点到最近k个点的平均距离
        for i, point in enumerate(points):
            # 计算到其他点的距离
            distances = np.linalg.norm(points - point, axis=1)
            # 排序并取前k个
            sorted_distances = np.sort(distances)[1:k+1]  # 排除自身
            # 计算平均距离
            mean_distance = np.mean(sorted_distances)
            # 计算标准差
            std_distance = np.std(sorted_distances)
            # 判断是否为离群点
            if mean_distance < std_ratio * std_distance:
                filtered_points.append(point)

        return np.array(filtered_points)

    def radius_outlier_removal(self, points, radius=0.1, min_neighbors=10):
        """
        半径离群点移除

        Args:
          points: 点云
          radius: 搜索半径
          min_neighbors: 最小邻居数

        Returns:
          filtered_points: 过滤后的点云
        """
        filtered_points = []

        for point in points:
            # 计算到其他点的距离
            distances = np.linalg.norm(points - point, axis=1)
            # 统计在半径内的点
            neighbors = np.sum(distances < radius)
            # 判断是否保留
            if neighbors >= min_neighbors:
                filtered_points.append(point)

        return np.array(filtered_points)


class PointCloudDownsampler(BaseModule):
    """点云下采样器"""

    def __init__(self):
        """初始化点云下采样器"""

    def voxel_grid_downsample(self, points, voxel_size=0.05):
        """
        体素网格下采样

        Args:
          points: 点云
          voxel_size: 体素大小

        Returns:
          downsampled_points: 下采样后的点云
        """
        if len(points) == 0:
            return points

        # 计算体素索引
        voxel_indices = np.floor(points / voxel_size).astype(int)

        # 使用字典存储每个体素的点
        voxel_dict = {}
        for i, voxel in enumerate(voxel_indices):
            key = tuple(voxel)
            if key not in voxel_dict:
                voxel_dict[key] = []
            voxel_dict[key].append(points[i])

        # 对每个体素取平均
        downsampled_points = []
        for voxel_points in voxel_dict.values():
            downsampled_points.append(np.mean(voxel_points, axis=0))

        return np.array(downsampled_points)

    def random_downsample(self, points, sample_rate=0.5):
        """
        随机下采样

        Args:
          points: 点云
          sample_rate: 采样率

        Returns:
          downsampled_points: 下采样后的点云
        """
        if len(points) == 0:
            return points

        sample_size = int(len(points) * sample_rate)
        indices = np.random.choice(len(points), sample_size, replace=False)
        return points[indices]


class PointCloudRegistrar(BaseModule):
    """点云配准器"""

    def __init__(self):
        """初始化点云配准器"""

    def icp(self, source, target, max_iterations=50, tolerance=1e-5):
        """
        迭代最近点算法

        Args:
          source: 源点云
          target: 目标点云
          max_iterations: 最大迭代次数
          tolerance: 收敛阈值

        Returns:
          transformed_source: 变换后的源点云
          transform: 变换矩阵
        """
        if len(source) == 0 or len(target) == 0:
            return source, np.eye(4)

        # 初始化变换矩阵
        transform = np.eye(4)

        for i in range(max_iterations):
            # 寻找最近点
            correspondences = []
            for point in source:
                distances = np.linalg.norm(target - point, axis=1)
                nearest_idx = np.argmin(distances)
                correspondences.append((point, target[nearest_idx]))

            # 计算变换
            src_pts = np.array([p[0] for p in correspondences])
            tgt_pts = np.array([p[1] for p in correspondences])

            # 计算中心点
            src_mean = np.mean(src_pts, axis=0)
            tgt_mean = np.mean(tgt_pts, axis=0)

            # 去中心化
            src_centered = src_pts - src_mean
            tgt_centered = tgt_pts - tgt_mean

            # 计算协方差矩阵
            H = src_centered.T @ tgt_centered

            # SVD分解
            U, S, Vt = np.linalg.svd(H)

            # 计算旋转矩阵
            R = Vt.T @ U.T

            # 确保旋转矩阵是正交的
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T

            # 计算平移向量
            t = tgt_mean - R @ src_mean

            # 更新变换矩阵
            new_transform = np.eye(4)
            new_transform[:3, :3] = R
            new_transform[:3, 3] = t

            # 变换源点云
            source = (R @ source.T).T + t

            # 更新变换矩阵
            transform = new_transform @ transform

            # 检查收敛
            mean_error = np.mean(np.linalg.norm(tgt_pts - src_pts, axis=1))
            if mean_error < tolerance:
                break

        return source, transform


class PointCloudSegmenter(BaseModule):
    """点云分割器"""

    def __init__(self):
        """初始化点云分割器"""

    def euclidean_clustering(self, points, cluster_tolerance=0.05, min_cluster_size=10, max_cluster_size=10000):
        """
        欧几里得聚类

        Args:
          points: 点云
          cluster_tolerance: 聚类容差
          min_cluster_size: 最小聚类大小
          max_cluster_size: 最大聚类大小

        Returns:
          clusters: 聚类结果
        """
        if len(points) == 0:
            return []

        clusters = []
        visited = np.zeros(len(points), dtype=bool)

        for i in range(len(points)):
            if not visited[i]:
                # 广度优先搜索
                cluster = []
                queue = [i]
                visited[i] = True

                while queue:
                    current_idx = queue.pop(0)
                    cluster.append(current_idx)

                    # 查找邻居
                    distances = np.linalg.norm(
                        points - points[current_idx], axis=1)
                    neighbors = np.where(
                        (distances < cluster_tolerance) & (~visited))[0]

                    for neighbor in neighbors:
                        visited[neighbor] = True
                        queue.append(neighbor)

                # 检查聚类大小
                if min_cluster_size <= len(cluster) <= max_cluster_size:
                    clusters.append(points[cluster])

        return clusters


class PointCloudProcessor(BaseModule):
    """点云处理器"""

    def __init__(self):
        """初始化点云处理器"""
        self.filter = PointCloudFilter()
        self.downsampler = PointCloudDownsampler()
        self.registrar = PointCloudRegistrar()
        self.segmenter = PointCloudSegmenter()

    def process(self, point_cloud, config=None):
        """
        处理点云

        Args:
          point_cloud: 原始点云
          config: 处理配置

        Returns:
          processed_point_cloud: 处理后的点云
        """
        # 默认配置
        default_config = {
            'filter': {
                'enabled': True,
                'method': 'statistical',
                'k': 20,
                'std_ratio': 2.0
            },
            'downsample': {
                'enabled': True,
                'method': 'voxel',
                'voxel_size': 0.05
            },
            'segment': {
                'enabled': False
            }
        }

        config = config or default_config
        points = point_cloud.copy()

        # 过滤
        if config['filter']['enabled']:
            if config['filter']['method'] == 'statistical':
                points = self.filter.statistical_outlier_removal(
                    points,
                    k=config['filter']['k'],
                    std_ratio=config['filter']['std_ratio']
                )
            elif config['filter']['method'] == 'radius':
                points = self.filter.radius_outlier_removal(
                    points,
                    radius=config['filter'].get('radius', 0.1),
                    min_neighbors=config['filter'].get('min_neighbors', 10)
                )

        # 下采样
        if config['downsample']['enabled']:
            if config['downsample']['method'] == 'voxel':
                points = self.downsampler.voxel_grid_downsample(
                    points,
                    voxel_size=config['downsample']['voxel_size']
                )
            elif config['downsample']['method'] == 'random':
                points = self.downsampler.random_downsample(
                    points,
                    sample_rate=config['downsample'].get('sample_rate', 0.5)
                )

        # 分割
        clusters = []
        if config['segment']['enabled']:
            clusters = self.segmenter.euclidean_clustering(
                points,
                cluster_tolerance=config['segment'].get(
                    'cluster_tolerance', 0.05),
                min_cluster_size=config['segment'].get('min_cluster_size', 10),
                max_cluster_size=config['segment'].get(
                    'max_cluster_size', 10000)
            )

        return {
            'points': points,
            'clusters': clusters,
            'original_size': len(point_cloud),
            'processed_size': len(points),
            'cluster_count': len(clusters)
        }

    def register(self, source, target):
        """
        配准点云

        Args:
          source: 源点云
          target: 目标点云

        Returns:
          registered_point_cloud: 配准后的点云
          transform: 变换矩阵
        """
        return self.registrar.icp(source, target)

    def fuse(self, point_clouds):
        """
        融合多个点云

        Args:
          point_clouds: 点云列表

        Returns:
          fused_point_cloud: 融合后的点云
        """
        if len(point_clouds) == 0:
            return np.array([])
        elif len(point_clouds) == 1:
            return point_clouds[0]

        # 以第一个点云为基准
        fused = point_clouds[0]

        # 依次配准并融合
        for i in range(1, len(point_clouds)):
            transformed, _ = self.register(point_clouds[i], fused)
            fused = np.vstack((fused, transformed))

        # 去重
        fused = self._remove_duplicates(fused)

        return fused

    def _remove_duplicates(self, points, tolerance=1e-3):
        """
        去除重复点

        Args:
          points: 点云
          tolerance: 容差

        Returns:
          unique_points: 去重后的点云
        """
        if len(points) == 0:
            return points

        unique_points = []
        for point in points:
            # 检查是否与已有点重复
            duplicate = False
            for existing_point in unique_points:
                if np.linalg.norm(point - existing_point) < tolerance:
                    duplicate = True
                    break
            if not duplicate:
                unique_points.append(point)

        return np.array(unique_points)

# 创建工厂函数


def create_point_cloud_processor() -> PointCloudProcessor:
    """创建点云处理器实例"""
    return PointCloudProcessor()

# 测试功能


def test_point_cloud_processor():
    """测试点云处理器"""
    # 生成测试点云
    points = np.random.rand(1000, 3) * 10

    # 添加一些离群点
    outliers = np.random.rand(50, 3) * 100
    points = np.vstack((points, outliers))

    processor = create_point_cloud_processor()

    # 测试处理
    result = processor.process(points)
    print(f"原始点云大小: {result['original_size']}")
    print(f"处理后点云大小: {result['processed_size']}")
    print(f"聚类数量: {result['cluster_count']}")

    # 测试配准
    source = np.random.rand(500, 3)
    target = source + np.array([1, 1, 1])  # 平移

    transformed, transform = processor.register(source, target)
    print(f"配准误差: {np.mean(np.linalg.norm(transformed - target, axis=1)):.4f}")
    print(f"变换矩阵:\n{transform}")


if __name__ == "__main__":
    test_point_cloud_processor()
