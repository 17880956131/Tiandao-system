#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SLAM引擎 - 同时定位与地图构建
"""

import numpy as np
import cv2


from common.L3_0_base import BaseModule
class FeatureTracker(BaseModule):
    """特征跟踪器"""

    def __init__(self):
        """初始化特征跟踪器"""
        # 使用ORB特征检测器
        self.detector = cv2.ORB_create(nfeatures=1000)
        # 使用LK光流跟踪
        self.lk_params = dict(winSize=(21, 21),
                              maxLevel=3,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def detect(self, image):
        """
        检测特征点

        Args:
          image: 输入图像

        Returns:
          kp: 特征点
          des: 特征描述符
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kp, des = self.detector.detectAndCompute(gray, None)
        return kp, des

    def track(self, prev_image, curr_image, prev_kp):
        """
        跟踪特征点

        Args:
          prev_image: 前一帧图像
          curr_image: 当前帧图像
          prev_kp: 前一帧特征点

        Returns:
          curr_kp: 当前帧特征点
          status: 跟踪状态
          err: 跟踪误差
        """
        prev_gray = cv2.cvtColor(prev_image, cv2.COLOR_BGR2GRAY),
        curr_gray = cv2.cvtColor(curr_image, cv2.COLOR_BGR2GRAY)

        # 转换特征点格式
        prev_pts = np.array([kp.pt for kp in prev_kp],
                            dtype=np.float32).reshape(-1, 1, 2)

        # 使用光流跟踪
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, prev_pts, None, **self.lk_params)

        # 过滤跟踪成功的点
        good_prev_pts = prev_pts[status == 1],
        good_curr_pts = curr_pts[status == 1]

        # 转换回特征点格式
        curr_kp = [cv2.KeyPoint(x=p[0][0], y=p[0][1], _size=10)
                   for p in good_curr_pts.reshape(-1, 1, 2)]

        return curr_kp, good_prev_pts, good_curr_pts, status


class CameraPoseEstimator(BaseModule):
    """相机姿态估计器"""

    def __init__(self, camera_matrix):
        """
        初始化相机姿态估计器

        Args:
          camera_matrix: 相机内参矩阵
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = np.zeros((4, 1))  # 假设无畸变

    def estimate(self, prev_pts, curr_pts):
        """
        估计相机姿态

        Args:
          prev_pts: 前一帧特征点
          curr_pts: 当前帧特征点

        Returns:
          rvec: 旋转向量
          tvec: 平移向量
          inliers: 内点
        """
        if len(prev_pts) < 5:
            return None, None, None

        # 使用RANSAC估计本质矩阵
        E, mask = cv2.findEssentialMat(
            prev_pts, curr_pts, self.camera_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.0)

        if E is None:
            return None, None, None

        # 从本质矩阵恢复相机姿态
        retval, R, t, mask = cv2.recoverPose(
            E, prev_pts, curr_pts, self.camera_matrix)

        if not retval:
            return None, None, None

        return R, t, mask


class MapManager(BaseModule):
    """地图管理器"""

    def __init__(self):
        """初始化地图管理器"""
        self.map_points = []
        self.map_features = []

    def add_map_point(self, point, feature):
        """
        添加地图点

        Args:
          point: 3D点坐标
          feature: 特征描述符
        """
        self.map_points.append(point)
        self.map_features.append(feature)

    def get_map(self):
        """
        获取地图

        Returns:
          map_points: 地图点
          map_features: 地图特征
        """
        return np.array(self.map_points), np.array(self.map_features)

    def clear(self):
        """清空地图"""
        self.map_points = []
        self.map_features = []


class SLAMEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。SLAMEngine是SLAM引擎，视觉同时定位与建图，管理相机内参+地图构建+位姿估计。)
    SLAM引擎"""

    def __init__(self, camera_matrix=None):
        """
        初始化SLAM引擎

        Args:
          camera_matrix: 相机内参矩阵
        """
        # 默认相机内参
        self.camera_matrix = camera_matrix or np.array([
            [500, 0, 320],
            [0, 500, 240],
            [0, 0, 1]
        ])

        self.feature_tracker = FeatureTracker()
        self.pose_estimator = CameraPoseEstimator(self.camera_matrix)
        self.map_manager = MapManager()

        # 状态变量
        self.prev_image = None
        self.prev_kp = None
        self.prev_des = None
        self.current_pose = np.eye(4)  # 4x4位姿矩阵
        self.trajectory = []

    def process_frame(self, image):
        """
        处理一帧图像

        Args:
          image: 输入图像

        Returns:
          slam_result: SLAM结果
        """
        if self.prev_image is None:
            # 第一帧
            self.prev_image = image
            self.prev_kp, self.prev_des = self.feature_tracker.detect(image)
            self.trajectory.append(self.current_pose[:3, 3])

            return {
                'success': True,
                'pose': self.current_pose,
                'trajectory': self.trajectory,
                'map_size': 0,
                'keypoints': len(self.prev_kp)
            }

        # 跟踪特征点
        curr_kp, prev_pts, curr_pts, status = self.feature_tracker.track(
            self.prev_image, image, self.prev_kp)

        if len(prev_pts) < 5:
            # 特征点不足,重新检测
            self.prev_kp, self.prev_des = self.feature_tracker.detect(image)
            self.prev_image = image
            return {
                'success': False,
                'pose': self.current_pose,
                'trajectory': self.trajectory,
                'map_size': len(self.map_manager.map_points),
                'keypoints': len(self.prev_kp)
            }

        # 估计相机姿态
        R, t, inliers = self.pose_estimator.estimate(prev_pts, curr_pts)

        if R is None:
            # 姿态估计失败
            self.prev_kp, self.prev_des = self.feature_tracker.detect(image)
            self.prev_image = image
            return {
                'success': False,
                'pose': self.current_pose,
                'trajectory': self.trajectory,
                'map_size': len(self.map_manager.map_points),
                'keypoints': len(self.prev_kp)
            }

        # 更新位姿
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.flatten()
        self.current_pose = self.current_pose @ T
        self.trajectory.append(self.current_pose[:3, 3])

        # 三角化生成地图点
        self._triangulate_points(
            prev_pts[inliers.ravel() == 1], curr_pts[inliers.ravel() == 1])

        # 更新状态
        self.prev_image = image
        self.prev_kp = curr_kp

        return {
            'success': True,
            'pose': self.current_pose,
            'trajectory': self.trajectory,
            'map_size': len(self.map_manager.map_points),
            'keypoints': len(curr_kp)
        }

    def _triangulate_points(self, prev_pts, curr_pts):
        """
        三角化生成3D点

        Args:
          prev_pts: 前一帧特征点
          curr_pts: 当前帧特征点
        """
        # 计算相机投影矩阵
        P1 = self.camera_matrix @ np.hstack((np.eye(3), np.zeros((3, 1)))),
        P2 = self.camera_matrix @ self.current_pose[:3, :]

        # 三角化
        points_4D = cv2.triangulatePoints(P1, P2, prev_pts.T, curr_pts.T)

        # 转换为3D点
        points_3D = points_4D[:3, :] / points_4D[3, :]

        # 添加到地图
        for i in range(points_3D.shape[1]):
            point = points_3D[:, i]
            # 过滤太远或太近的点
            if np.linalg.norm(point) > 0.1 and np.linalg.norm(point) < 100:
                self.map_manager.add_map_point(point, None)

    def get_map(self):
        """
        获取地图

        Returns:
          map_points: 地图点
        """
        return self.map_manager.get_map()

    def get_trajectory(self):
        """
        获取轨迹

        Returns:
          trajectory: 相机轨迹
        """
        return self.trajectory

    def reset(self):
        """
        重置SLAM引擎
        """
        self.prev_image = None
        self.prev_kp = None
        self.prev_des = None
        self.current_pose = np.eye(4)
        self.trajectory = []
        self.map_manager.clear()

    def visualize(self, image, slam_result):
        """
        可视化SLAM结果

        Args:
          image: 输入图像
          slam_result: SLAM结果

        Returns:
          visualization: 可视化结果
        """
        visualization = image.copy()

        # 绘制轨迹
        if len(self.trajectory) > 1:
            for i in range(1, len(self.trajectory)):
                prev_point = (int(
                    self.trajectory[i-1][0] * 10 + 320), int(-self.trajectory[i-1][2] * 10 + 240)),
                curr_point = (
                    int(self.trajectory[i][0] * 10 + 320), int(-self.trajectory[i][2] * 10 + 240))
                cv2.line(visualization, prev_point, curr_point, (0, 255, 0), 2)

        # 绘制当前位置
        if self.trajectory:
            current_pos = (
                int(self.trajectory[-1][0] * 10 + 320), int(-self.trajectory[-1][2] * 10 + 240))
            cv2.circle(visualization, current_pos, 5, (0, 0, 255), -1)

        # 添加信息
        cv2.putText(visualization, f"Map size: {slam_result['map_size']}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(visualization, f"Keypoints: {slam_result['keypoints']}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(visualization, f"Success: {slam_result['success']}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return visualization

# 创建工厂函数


def create_slam_engine(camera_matrix=None) -> SLAMEngine:
    """创建SLAM引擎实例"""
    return SLAMEngine(camera_matrix)

# 测试功能


def test_slam_engine():
    """测试SLAM引擎"""
    import sys

    if len(sys.argv) != 2:
        print("Usage: python slam_engine.py <video_path>")
        return

    video_path = sys.argv[1],
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    slam = create_slam_engine()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 处理帧
        result = slam.process_frame(frame)

        # 可视化
        visualization = slam.visualize(frame, result)

        cv2.imshow('SLAM', visualization)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_slam_engine()
