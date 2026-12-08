# -*- coding: utf-8 -*-
"""VRM/GLB 数据加载器 — 从 VRM 文件提取网格、UV、内嵌纹理、材质与 morph target。

不依赖 trimesh/pygltflib 额外几何栈；GLB 头/JSON/BIN 手工解析。
纹理全部为内嵌 PNG（bufferView 内字节），用 Pillow 解码，不引外部贴图文件。
"""
from __future__ import annotations

import io
import json
import struct
from typing import Any, Dict, List, Optional

import numpy as np

try:  # Pillow 仅用于解码内嵌 PNG；缺失时纹理路径软失败，不崩几何加载
    from PIL import Image
    _HAS_PIL = True
except Exception:  # noqa: BLE001 - L8
    Image = None
    _HAS_PIL = False


_ACCESSOR_TYPES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_COMPONENT_SIZES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_COMPONENT_DTYPES = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16,
    5123: np.uint16, 5125: np.uint32, 5126: np.float32,
}


class VRMDataLoader:
    """加载 VRM/GLB：几何 + UV + 内嵌纹理 + 材质 + morph target。"""

    def __init__(self, vrm_path: str):
        self.vrm_path = vrm_path
        self._gltf_json: Dict[str, Any] = {}
        self._bin_blob: bytes = b""

        # 兼容旧接口（Face mesh 基准几何，B4 起窗口仍可能读这些字段）
        self.face_pos: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self.face_nrm: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self.face_idx: np.ndarray = np.zeros(0, dtype=np.uint32)
        self.morph_deltas: Dict[str, np.ndarray] = {}
        self.morph_names: List[str] = []
        self.vertex_count: int = 0
        self.index_count: int = 0

        # 新外观链数据
        self.materials: List[Dict[str, Any]] = []
        # texture_index -> RGBA uint8 ndarray (H, W, 4)
        self.texture_images: Dict[int, np.ndarray] = {}
        # 渲染批次：每个 primitive 一条
        self.batches: List[Dict[str, Any]] = []

        # 归一化参数
        self._center = np.zeros(3, dtype=np.float32)
        self._scale = 1.0

        # 蒙皮数据（CPU 路线，与 get_morphed_positions 一致，不写 GLSL）
        self._node_global: List[np.ndarray] = []
        self._mesh_skin: Dict[int, int] = {}
        self._skin_joint_mats: Dict[int, Dict[int, np.ndarray]] = {}

    # ── 加载入口 ──────────────────────────────────────────────────────

    def load(self, face_mesh_index: int = 0, face_primitive_index: int = 0,
             include_body: bool = False, include_hair: bool = False) -> None:
        """读 GLB → 解析材质/纹理 → 构建几何批次 → 归一化。

        Body(mesh1) 与 Hair(mesh2) 为蒙皮网格，当前 loader 未应用骨骼绑定矩阵；
        直接纳入会在归一化坐标系中错位/遮挡头部，故默认不纳入渲染。
        Face(mesh0) 为默认纳入的验证通过批次。
        """
        self.include_body = include_body
        self.include_hair = include_hair
        self._read_glb()
        self._parse_materials()
        self._parse_texture_images()
        self._parse_skins()
        self._build_batches(face_mesh_index)
        self._normalize()

    def _read_glb(self) -> None:
        with open(self.vrm_path, "rb") as f:
            magic = f.read(4)
            if magic != b"glTF":
                raise ValueError(f"Not a GLB file: {self.vrm_path}")
            f.read(4)  # version
            f.read(4)  # total length
            c0_len = struct.unpack("<I", f.read(4))[0]
            f.read(4)  # chunk type
            self._gltf_json = json.loads(f.read(c0_len).decode("utf-8"))
            c1_len = struct.unpack("<I", f.read(4))[0]
            f.read(4)  # chunk type
            self._bin_blob = f.read(c1_len)

    # ── 底层 accessor 读取 ────────────────────────────────────────────

    def _read_accessor(self, accessor_idx: int) -> np.ndarray:
        acc = self._gltf_json["accessors"][accessor_idx]
        bv = self._gltf_json["bufferViews"][acc["bufferView"]]
        nc = _ACCESSOR_TYPES[acc["type"]]
        sz = _COMPONENT_SIZES[acc["componentType"]]
        dt = _COMPONENT_DTYPES[acc["componentType"]]
        count = acc["count"]
        stride = bv.get("byteStride", nc * sz)
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        out = np.empty((count, nc), dtype=dt)
        for i in range(count):
            pos = offset + i * stride
            out[i] = np.frombuffer(self._bin_blob[pos:pos + nc * sz], dtype=dt)
        return out

    # ── 材质 / 纹理 ──────────────────────────────────────────────────

    def _parse_materials(self) -> None:
        self.materials = []
        for m in self._gltf_json.get("materials", []):
            pbr = m.get("pbrMetallicRoughness", {}) or {}
            tex = pbr.get("baseColorTexture", {}) or {}
            self.materials.append({
                "name": m.get("name", ""),
                "alpha_mode": m.get("alphaMode", "OPAQUE"),
                "base_color_factor": pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]),
                "metallic": float(pbr.get("metallicFactor", 0.0)),
                "roughness": float(pbr.get("roughnessFactor", 0.9)),
                "texture_index": tex.get("index"),
                "unlit": "KHR_materials_unlit" in m,
            })

    def _parse_texture_images(self) -> None:
        """解码每张被材质引用的内嵌 PNG 为 RGBA ndarray。"""
        self.texture_images = {}
        if not _HAS_PIL:
            return
        for tex_index, tex in enumerate(self._gltf_json.get("textures", [])):
            src = tex.get("source")
            if src is None:
                continue
            img = self._gltf_json["images"][src]
            bv = img.get("bufferView")
            if bv is None:  # 外部 uri 贴图（本资产不存在），跳过并留空
                continue
            b = self._gltf_json["bufferViews"][bv]
            off = b.get("byteOffset", 0)
            ln = b["byteLength"]
            data = self._bin_blob[off:off + ln]
            try:
                im = Image.open(io.BytesIO(data)).convert("RGBA")
                self.texture_images[tex_index] = np.asarray(im, dtype=np.uint8)
            except Exception:  # noqa: BLE001 - L8 单张解码失败不拖垮其余
                continue

    # ── 蒙皮（CPU 路线）───────────────────────────────────────────────

    @staticmethod
    def _quat_mat4(q: List[float]) -> np.ndarray:
        x, y, z, w = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
            [0, 0, 0, 1.0],
        ], dtype=np.float64)

    @classmethod
    def _node_local_mat(cls, nd: Dict[str, Any]) -> np.ndarray:
        M = np.eye(4, dtype=np.float64)
        r = nd.get("rotation")
        s = nd.get("scale")
        t = nd.get("translation")
        if r:
            M = M @ cls._quat_mat4(r)
        if s:
            M = M @ np.diag([s[0], s[1], s[2], 1.0])
        if t:
            M[:3, 3] = t
        return M

    def _parse_skins(self) -> None:
        nodes = self._gltf_json.get("nodes", [])
        n = len(nodes)
        parent = [-1] * n
        for ni, nd in enumerate(nodes):
            for c in nd.get("children", []):
                parent[c] = ni
        self._node_global = [None] * n

        def walk(ni: int, gp: np.ndarray) -> None:
            self._node_global[ni] = gp @ self._node_local_mat(nodes[ni])
            for c in nodes[ni].get("children", []):
                walk(c, self._node_global[ni])

        for r in [i for i, p in enumerate(parent) if p < 0]:
            walk(r, np.eye(4))

        for ni, nd in enumerate(nodes):
            if "mesh" in nd and "skin" in nd:
                self._mesh_skin[nd["mesh"]] = nd["skin"]

        for si, sk in enumerate(self._gltf_json.get("skins", [])):
            joints = sk["joints"]
            ibm_acc = sk.get("inverseBindMatrices")
            ibm = np.zeros((len(joints), 4, 4), dtype=np.float64)
            if ibm_acc is not None:
                arr = self._read_accessor(ibm_acc).astype(np.float64)
                # glTF MAT4 列主序：reshape 后转置
                ibm = arr.reshape(-1, 4, 4).transpose(0, 2, 1)
            jm: Dict[int, np.ndarray] = {}
            for slot, jn in enumerate(joints):
                gm = self._node_global[jn] if self._node_global[jn] is not None else np.eye(4)
                jm[jn] = gm @ ibm[slot]
            self._skin_joint_mats[si] = jm

    def _apply_skin(self, prim: Dict[str, Any], skin_idx: int,
                    pos: np.ndarray, nrm: np.ndarray) -> tuple:
        attrs = prim["attributes"]
        jm = self._skin_joint_mats.get(skin_idx)
        if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs or not jm:
            return pos, nrm
        joints = self._read_accessor(attrs["JOINTS_0"]).astype(np.int64)
        weights = self._read_accessor(attrs["WEIGHTS_0"]).astype(np.float64)
        v = len(pos)
        pos4 = np.hstack([pos.astype(np.float64), np.ones((v, 1))])
        nn = nrm.astype(np.float64)
        skinned = np.zeros((v, 3))
        sk_nrm = np.zeros((v, 3))
        for k in range(4):
            jk = joints[:, k]
            wk = weights[:, k:k + 1]
            M = np.array([jm.get(int(n), np.eye(4)) for n in jk])
            vv = (M @ pos4[:, :, None])[:, :3, 0]
            skinned += wk * vv
            R = M[:, :3, :3]
            nv = (R @ nn[:, :, None])[:, :3, 0]
            sk_nrm += wk * nv
        ln = np.linalg.norm(sk_nrm, axis=1, keepdims=True)
        ln[ln == 0] = 1.0
        sk_nrm = sk_nrm / ln
        return skinned.astype(np.float32), sk_nrm.astype(np.float32)

    # ── 几何批次 ──────────────────────────────────────────────────────

    def _build_batches(self, face_mesh_index: int) -> None:
        self.batches = []
        include_body = getattr(self, "include_body", False)
        include_hair = getattr(self, "include_hair", False)
        for mesh_idx, mesh in enumerate(self._gltf_json.get("meshes", [])):
            if mesh_idx == 1 and not include_body:
                continue  # Body 网格默认排除（见 load 注释）
            if mesh_idx == 2 and not include_hair:
                continue  # Hair 蒙皮网格默认排除（见 load 注释）
            for prim_idx, prim in enumerate(mesh["primitives"]):
                attrs = prim["attributes"]
                pos = self._read_accessor(attrs["POSITION"]).astype(np.float32)
                nrm = self._read_accessor(attrs["NORMAL"]).astype(np.float32) if "NORMAL" in attrs else np.zeros_like(pos)
                uv = (self._read_accessor(attrs["TEXCOORD_0"]).astype(np.float32)
                      if "TEXCOORD_0" in attrs else np.zeros((len(pos), 2), dtype=np.float32))
                idx = (self._read_accessor(prim["indices"]).flatten().astype(np.uint32)
                       if "indices" in prim else np.zeros(0, dtype=np.uint32))
                skin_idx = self._mesh_skin.get(mesh_idx)
                if skin_idx is not None:
                    pos, nrm = self._apply_skin(prim, skin_idx, pos, nrm)
                self.batches.append({
                    "mesh": mesh_idx,
                    "prim": prim_idx,
                    "mat_index": prim.get("material", 0),
                    "pos": pos,
                    "nrm": nrm,
                    "uv": uv,
                    "idx": idx,
                    "is_face": mesh_idx == face_mesh_index,
                })

        # 兼容旧字段：取 Face 基准 primitive 几何与合并索引
        face_mesh = self._gltf_json["meshes"][face_mesh_index]
        base_prim = face_mesh["primitives"][0]
        self.face_pos = self._read_accessor(base_prim["attributes"]["POSITION"]).astype(np.float32)
        self.face_nrm = self._read_accessor(base_prim["attributes"]["NORMAL"]).astype(np.float32)
        idx_parts = []
        for prim in face_mesh["primitives"]:
            if "indices" in prim:
                idx_parts.append(self._read_accessor(prim["indices"]).flatten())
        self.face_idx = np.concatenate(idx_parts).astype(np.uint32) if idx_parts else np.zeros(0, dtype=np.uint32)
        self.vertex_count = len(self.face_pos)
        self.index_count = len(self.face_idx)

        # morph target（Face mesh）
        self.morph_names = face_mesh.get("extras", {}).get("targetNames", [])
        self.morph_deltas = {}
        if "targets" in base_prim:
            for i, target in enumerate(base_prim["targets"]):
                name = self.morph_names[i] if i < len(self.morph_names) else f"morph_{i}"
                if "POSITION" in target:
                    self.morph_deltas[name] = self._read_accessor(target["POSITION"]).astype(np.float32)

    # ── 归一化 ───────────────────────────────────────────────────────

    def _normalize(self) -> None:
        include_body = getattr(self, "include_body", False)
        include_hair = getattr(self, "include_hair", False)
        if (include_body or include_hair) and self.batches:
            allpos = np.vstack([b["pos"] for b in self.batches])
            self._center = allpos.mean(axis=0).astype(np.float32)
            bbox_size = float(np.ptp(allpos, axis=0).max())
        else:
            self._center = self.face_pos.mean(axis=0)
            bbox_size = float(np.ptp(self.face_pos, axis=0).max())
        self._scale = 2.0 / bbox_size if bbox_size > 0 else 1.0
        self.face_pos = (self.face_pos - self._center) * self._scale
        for b in self.batches:
            b["pos"] = (b["pos"] - self._center) * self._scale
        for k in self.morph_deltas:
            self.morph_deltas[k] = self.morph_deltas[k] * self._scale

    # ── morph 位置 ───────────────────────────────────────────────────

    def get_morphed_positions(self, morph_weights: Dict[str, float]) -> np.ndarray:
        """Face 基准顶点应用 morph 权重后的位置（兼容旧接口）。"""
        result = self.face_pos.copy()
        for name, weight in morph_weights.items():
            if weight != 0.0 and name in self.morph_deltas:
                result += self.morph_deltas[name] * weight
        return result
