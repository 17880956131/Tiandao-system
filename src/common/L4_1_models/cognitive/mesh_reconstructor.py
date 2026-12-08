#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""网格重建器 - 将点云转换为表面网格"""

import numpy as np


from common.L3_0_base import BaseModule
class PoissonReconstructor(BaseModule):
    """泊松重建算法"""
    def __init__(self): pass

    def reconstruct(self, points, normals=None, depth=8):
        vertices, faces = self._simple_reconstruction(points)
        return vertices, faces

    def _simple_reconstruction(self, points):
        if len(points) < 3:
            return np.array([]), np.array([])
        min_bound = np.min(points, axis=0)
        max_bound = np.max(points, axis=0)
        vertices = np.array([
            [min_bound[0], min_bound[1], min_bound[2]], [max_bound[0], min_bound[1], min_bound[2]],
            [max_bound[0], max_bound[1], min_bound[2]], [min_bound[0], max_bound[1], min_bound[2]],
            [min_bound[0], min_bound[1], max_bound[2]], [max_bound[0], min_bound[1], max_bound[2]],
            [max_bound[0], max_bound[1], max_bound[2]], [min_bound[0], max_bound[1], max_bound[2]]
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                        [2, 3, 7], [2, 7, 6], [0, 3, 7], [0, 7, 4], [1, 2, 6], [1, 6, 5]])
        return vertices, faces


class MarchingCubesReconstructor(BaseModule):
    """移动立方体算法"""
    def __init__(self): pass

    def reconstruct(self, points, voxel_size=0.1):
        grid, min_bound = self._create_voxel_grid(points, voxel_size)
        vertices, faces = self._marching_cubes(grid, voxel_size, min_bound)
        return vertices, faces

    def _create_voxel_grid(self, points, voxel_size):
        if len(points) == 0:
            return np.array([]), np.array([])
        min_bound = np.min(points, axis=0)
        max_bound = np.max(points, axis=0)
        grid_size = np.ceil((max_bound - min_bound) / voxel_size).astype(int) + 1
        grid = np.zeros(grid_size)
        for point in points:
            grid_coord = ((point - min_bound) / voxel_size).astype(int)
            if np.all(grid_coord >= 0) and np.all(grid_coord < grid_size):
                grid[tuple(grid_coord)] = 1
        return grid, min_bound

    def _marching_cubes(self, grid, voxel_size, min_bound):
        vertices, faces = [], []
        for i in range(grid.shape[0] - 1):
            for j in range(grid.shape[1] - 1):
                for k in range(grid.shape[2] - 1):
                    v = [grid[i, j, k], grid[i+1, j, k], grid[i+1, j+1, k], grid[i, j+1, k],
                         grid[i, j, k+1], grid[i+1, j, k+1], grid[i+1, j+1, k+1], grid[i, j+1, k+1]]
                    cube_index = sum((1 << idx) if vi else 0 for idx, vi in enumerate(v))
                    if 0 < cube_index < 255:
                        center = min_bound + np.array([i + 0.5, j + 0.5, k + 0.5]) * voxel_size
                        for dx in [-0.5, 0.5]:
                            for dy in [-0.5, 0.5]:
                                for dz in [-0.5, 0.5]:
                                    vertices.append(center + np.array([dx, dy, dz]) * voxel_size)
                        base_idx = len(vertices) - 8
                        faces.extend([[base_idx, base_idx+1, base_idx+2], [base_idx, base_idx+2, base_idx+3],
                                     [base_idx+4, base_idx+5, base_idx+6], [base_idx+4, base_idx+6, base_idx+7],
                                     [base_idx, base_idx+1, base_idx+5], [base_idx, base_idx+5, base_idx+4],
                                     [base_idx+2, base_idx+3, base_idx+7], [base_idx+2, base_idx+7, base_idx+6],
                                     [base_idx, base_idx+3, base_idx+7], [base_idx, base_idx+7, base_idx+4],
                                     [base_idx+1, base_idx+2, base_idx+6], [base_idx+1, base_idx+6, base_idx+5]])
        return np.array(vertices), np.array(faces)


class MeshOptimizer(BaseModule):
    """网格优化器"""
    def __init__(self): pass

    def simplify(self, vertices, faces, target_triangles):
        if len(faces) <= target_triangles:
            return vertices, faces
        indices = np.random.choice(len(faces), target_triangles, replace=False)
        simplified_faces = faces[indices]
        vertex_map, new_vertices, new_faces = {}, [], []
        for face in simplified_faces:
            new_face = []
            for vertex_idx in face:
                if vertex_idx not in vertex_map:
                    vertex_map[vertex_idx] = len(new_vertices)
                    new_vertices.append(vertices[vertex_idx])
                new_face.append(vertex_map[vertex_idx])
            new_faces.append(new_face)
        return np.array(new_vertices), np.array(new_faces)

    def smooth(self, vertices, faces, iterations=10, lambda_=0.5):
        smoothed = vertices.copy()
        adjacency = {i: set() for i in range(len(vertices))}
        for face in faces:
            for i in range(3):
                adjacency[face[i]].add(face[(i+1) % 3])
                adjacency[face[i]].add(face[(i+2) % 3])
        for _ in range(iterations):
            new_vertices = smoothed.copy()
            for i in range(len(vertices)):
                neighbors = list(adjacency[i])
                if neighbors:
                    neighbor_avg = np.mean(smoothed[neighbors], axis=0)
                    new_vertices[i] = (1 - lambda_) * smoothed[i] + lambda_ * neighbor_avg
            smoothed = new_vertices
        return smoothed


class TextureMapper(BaseModule):
    """纹理映射器"""
    def __init__(self): pass

    def map_texture(self, vertices, faces, image):
        min_bound = np.min(vertices, axis=0)
        max_bound = np.max(vertices, axis=0)
        uv_coords = []
        for vertex in vertices:
            u = (vertex[0] - min_bound[0]) / (max_bound[0] - min_bound[0] + 1e-6)
            v = (vertex[1] - min_bound[1]) / (max_bound[1] - min_bound[1] + 1e-6)
            uv_coords.append([u, v])
        return np.array(uv_coords)


class MeshReconstructor(BaseModule):
    """网格重建器"""
    def __init__(self):
        self.poisson_reconstructor = PoissonReconstructor()
        self.marching_cubes_reconstructor = MarchingCubesReconstructor()
        self.optimizer = MeshOptimizer()
        self.texture_mapper = TextureMapper()

    def reconstruct(self, point_cloud, method='poisson', config=None):
        default_config = {'poisson': {'depth': 8}, 'marching_cubes': {'voxel_size': 0.1},
                        'optimize': {'enabled': True, 'target_triangles': 1000, 'smooth_iterations': 5},
                        'texture': {'enabled': False}}
        config = config or default_config
        if method == 'poisson':
            vertices, faces = self.poisson_reconstructor.reconstruct(point_cloud, depth=config['poisson']['depth'])
        elif method == 'marching_cubes':
            vertices, faces = self.marching_cubes_reconstructor.reconstruct(point_cloud, voxel_size=config['marching_cubes']['voxel_size'])
        else:
            raise ValueError(f"不支持的重建方法: {method}")
        if config['optimize']['enabled']:
            vertices, faces = self.optimizer.simplify(vertices, faces, config['optimize']['target_triangles'])
            vertices = self.optimizer.smooth(vertices, faces, iterations=config['optimize']['smooth_iterations'])
        uv_coords = None
        if config['texture']['enabled']:
            uv_coords = self.texture_mapper.map_texture(vertices, faces, None)
        return {'vertices': vertices, 'faces': faces, 'uv_coords': uv_coords, 'vertex_count': len(vertices), 'face_count': len(faces)}

    def evaluate_mesh(self, mesh):
        vertices, faces = mesh['vertices'], mesh['faces']
        return {'vertex_count': len(vertices), 'face_count': len(faces),
                'bounding_box': {'min': np.min(vertices, axis=0).tolist(), 'max': np.max(vertices, axis=0).tolist()},
                'volume': self._calculate_volume(vertices, faces), 'surface_area': self._calculate_surface_area(vertices, faces)}

    def _calculate_volume(self, vertices, faces):
        volume = 0.0
        for face in faces:
            v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
            volume += np.dot(v0, np.cross(v1, v2)) / 6.0
        return abs(volume)

    def _calculate_surface_area(self, vertices, faces):
        surface_area = 0.0
        for face in faces:
            v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
            surface_area += np.linalg.norm(np.cross(v1 - v0, v2 - v0)) / 2.0
        return surface_area


def create_mesh_reconstructor() -> MeshReconstructor:
    return MeshReconstructor()


def test_mesh_reconstructor():
    points = np.random.rand(1000, 3)
    reconstructor = create_mesh_reconstructor()
    mesh = reconstructor.reconstruct(points, method='poisson')
    print(f"顶点数量: {mesh['vertex_count']}, 面数量: {mesh['face_count']}")
    mesh_mc = reconstructor.reconstruct(points, method='marching_cubes')
    print(f"MC顶点: {mesh_mc['vertex_count']}, 面: {mesh_mc['face_count']}")


if __name__ == "__main__":
    test_mesh_reconstructor()
