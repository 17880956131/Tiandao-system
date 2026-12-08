# -*- coding: utf-8 -*-
import threading
from typing import Dict, Optional, Any, List, Tuple
import numpy as np
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.physics.engine_types import (
    BodyType, ShapeType, RigidBody, ContactPoint, PhysicsState,
)
_logger = logging.getLogger(__name__)


class PurePhysicsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。PurePhysicsEngine是纯NumPy物理引擎，刚体动力学+碰撞检测+预测，不依赖PyTorch。)

    纯 NumPy 物理引擎 — 刚体动力学 + 碰撞检测 + 预测

    不依赖任何外部物理库（PyBullet/MuJoCo），纯 NumPy 实现。
    如果 PyBullet 可用则自动升级到 PyBullet 后端。

    支持:
    - 重力 + 牛顿力学（F=ma）
    - 球-球碰撞检测 + 弹性碰撞响应
    - 球-平面碰撞（地面）
    - 半隐式欧拉积分
    - 预测: 给定初始状态，预测N步后的状态

    用法:
        engine = PurePhysicsEngine()
        ball = engine.add_sphere(pos=(0,3,0), radius=0.3, mass=1.0)
        engine.step(dt=1/60)
        predicted = engine.predict(ball.body_id, steps=10, dt=1/60)
    """

    def __init__(
        self,
        gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
        ground_y: float = -5.0,
        dt: float = 1.0 / 60.0,
        max_substeps: int = 4,
        use_pybullet_if_available: bool = True,
    ):
        super().__init__(name='PurePhysicsEngine')
        self.gravity = np.array(gravity, dtype=np.float32)
        self.ground_y = ground_y
        self.dt = dt
        self.max_substeps = max_substeps
        self.use_pybullet = False

        self._bodies: Dict[str, RigidBody] = {}
        self._contacts: List[ContactPoint] = []
        self._simulation_time: float = 0.0
        self._step_count: int = 0
        self._body_counter: int = 0
        self._lock = threading.Lock()

        if use_pybullet_if_available:
            self._try_pybullet()

    def _try_pybullet(self) -> bool:
        """尝试加载 PyBullet 后端"""
        try:
            import pybullet as p
            self._p = p
            self.use_pybullet = True
            self._pybullet_client = p.connect(p.DIRECT)
            p.setGravity(*self.gravity, physicsClientId=self._pybullet_client)
            p.setTimeStep(self.dt, physicsClientId=self._pybullet_client)
            self.logger.info("PyBullet 后端已启用")
            return True
        except ImportError as e:
            _logger.debug("_try_pybullet 执行失败: %s", e)
            self.logger.info("PyBullet 未安装，使用纯 NumPy 物理引擎")
            return False
        except Exception as e:
            self.logger.info("PyBullet 初始化失败: %s，使用纯 NumPy", e)
            return False

    def add_sphere(
        self,
        pos: Tuple[float, float, float] = (0, 0, 0),
        vel: Tuple[float, float, float] = (0, 0, 0),
        radius: float = 0.5,
        mass: float = 1.0,
        restitution: float = 0.5,
        color: Tuple[float, float, float] = (1, 0, 0),
        label: str = "",
    ) -> RigidBody:
        body_id = f"sphere_{self._body_counter}"
        self._body_counter += 1

        body = RigidBody(
            body_id=body_id,
            body_type=BodyType.DYNAMIC,
            shape=ShapeType.SPHERE,
            position=np.array(pos, dtype=np.float32),
            velocity=np.array(vel, dtype=np.float32),
            mass=mass,
            radius=radius,
            restitution=restitution,
            color=color,
            label=label or body_id,
        )
        self._bodies[body_id] = body

        if self.use_pybullet:
            from pybullet import createCollisionShape, createMultiBody
            shape = createCollisionShape(
                self._p.GEOM_SPHERE, radius=radius,
                physicsClientId=self._pybullet_client,
            )
            createMultiBody(
                mass, shape, -1, basePosition=pos,
                physicsClientId=self._pybullet_client,
            )

        return body

    def add_box(
        self,
        pos: Tuple[float, float, float] = (0, 0, 0),
        half_extents: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        mass: float = 1.0,
        label: str = "",
    ) -> RigidBody:
        body_id = f"box_{self._body_counter}"
        self._body_counter += 1

        body = RigidBody(
            body_id=body_id,
            body_type=BodyType.DYNAMIC,
            shape=ShapeType.BOX,
            position=np.array(pos, dtype=np.float32),
            mass=mass,
            half_extents=np.array(half_extents, dtype=np.float32),
            label=label or body_id,
        )
        self._bodies[body_id] = body

        if self.use_pybullet:
            from pybullet import createCollisionShape, createMultiBody
            shape = createCollisionShape(
                self._p.GEOM_BOX, halfExtents=half_extents,
                physicsClientId=self._pybullet_client,
            )
            createMultiBody(
                mass, shape, -1, basePosition=pos,
                physicsClientId=self._pybullet_client,
            )

        return body

    def add_ground(self, y: Optional[float] = None) -> RigidBody:
        if y is not None:
            self.ground_y = y

        body_id = "ground"
        body = RigidBody(
            body_id=body_id,
            body_type=BodyType.STATIC,
            shape=ShapeType.PLANE,
            position=np.array([0, self.ground_y, 0], dtype=np.float32),
            mass=0,
            is_ground=True,
            label="地面",
            color=(0.5, 0.5, 0.5),
        )
        self._bodies[body_id] = body
        return body

    def get_body(self, body_id: str) -> Optional[RigidBody]:
        return self._bodies.get(body_id)

    def list_bodies(self) -> List[RigidBody]:
        return [b for b in self._bodies.values() if not b.is_ground]

    def step(self, dt: Optional[float] = None) -> PhysicsState:
        if self.use_pybullet:
            return self._step_pybullet(dt)

        step_dt = dt or self.dt
        sub_dt = step_dt / self.max_substeps

        for _ in range(self.max_substeps):
            self._step_numpy(sub_dt)
            self._simulation_time += sub_dt
            self._step_count += 1

        return self._get_state()

    def _step_numpy(self, dt: float):
        dynamic_bodies = [
            b for b in self._bodies.values()
            if b.body_type == BodyType.DYNAMIC and b.is_active
        ]

        for body in dynamic_bodies:
            body.acceleration = self.gravity.copy()

        self._contacts = self._detect_collisions()

        for contact in self._contacts:
            body_a = self._bodies.get(contact.body_a)
            body_b = self._bodies.get(contact.body_b)
            if body_a is None or body_b is None:
                continue
            self._resolve_collision(body_a, body_b, contact)

        for body in dynamic_bodies:
            body.velocity += body.acceleration * dt
            body.position += body.velocity * dt

            if body.position[1] - body.radius < self.ground_y:
                body.position[1] = self.ground_y + body.radius
                if body.velocity[1] < 0:
                    body.velocity[1] *= -body.restitution
                    body.velocity[0] *= (1.0 - body.friction * 0.5)
                    body.velocity[2] *= (1.0 - body.friction * 0.5)

    def _detect_collisions(self) -> List[ContactPoint]:
        contacts = []
        bodies = [b for b in self._bodies.values() if b.is_active and not b.is_ground]
        n = len(bodies)

        for i in range(n):
            for j in range(i + 1, n):
                a, b = bodies[i], bodies[j]

                if a.shape == ShapeType.SPHERE and b.shape == ShapeType.SPHERE:
                    diff = a.position - b.position
                    dist = float(np.linalg.norm(diff))
                    min_dist = a.radius + b.radius
                    if dist < min_dist and dist > 1e-8:
                        normal = diff / dist
                        contacts.append(ContactPoint(
                            body_a=a.body_id, body_b=b.body_id,
                            position=(a.position + b.position) * 0.5,
                            normal=normal,
                            penetration=min_dist - dist,
                        ))

                elif a.shape == ShapeType.SPHERE and b.shape == ShapeType.BOX:
                    closest = np.clip(a.position, b.position - b.half_extents, b.position + b.half_extents)
                    diff = a.position - closest
                    dist = float(np.linalg.norm(diff))
                    if dist < a.radius and dist > 1e-8:
                        normal = diff / dist
                        contacts.append(ContactPoint(
                            body_a=a.body_id, body_b=b.body_id,
                            position=(a.position + closest) * 0.5,
                            normal=normal,
                            penetration=a.radius - dist,
                        ))

        return contacts

    def _resolve_collision(self, a: RigidBody, b: RigidBody, contact: ContactPoint):
        rel_vel = a.velocity - b.velocity
        vel_along_normal = float(np.dot(rel_vel, contact.normal))

        if vel_along_normal > 0:
            return

        if b.is_ground:
            a.position += contact.normal * contact.penetration
            a.velocity -= (1.0 + a.restitution) * vel_along_normal * contact.normal
            a.velocity *= (1.0 - a.friction * 0.3)
            return

        e = min(a.restitution, b.restitution)
        inv_mass_a = 1.0 / a.mass if a.mass > 0 else 0
        inv_mass_b = 1.0 / b.mass if b.mass > 0 else 0
        inv_mass_sum = inv_mass_a + inv_mass_b

        if inv_mass_sum < 1e-10:
            return

        j = -(1.0 + e) * vel_along_normal / inv_mass_sum

        separation = contact.penetration * 0.5
        a.position += contact.normal * separation * inv_mass_a / inv_mass_sum
        b.position -= contact.normal * separation * inv_mass_b / inv_mass_sum

        impulse = j * contact.normal
        a.velocity += impulse * inv_mass_a
        b.velocity -= impulse * inv_mass_b

        contact.impulse = float(np.linalg.norm(impulse))

    def _step_pybullet(self, dt: Optional[float] = None) -> PhysicsState:
        step_dt = dt or self.dt
        for _ in range(self.max_substeps):
            self._p.stepSimulation(physicsClientId=self._pybullet_client)
        self._step_count += self.max_substeps
        self._simulation_time += step_dt
        return self._get_state()

    def _get_state(self) -> PhysicsState:
        total_energy = 0.0
        for body in self._bodies.values():
            if body.body_type == BodyType.DYNAMIC and body.is_active:
                kinetic = 0.5 * body.mass * float(np.dot(body.velocity, body.velocity))
                potential = body.mass * abs(self.gravity[1]) * (body.position[1] - self.ground_y)
                total_energy += kinetic + potential

        return PhysicsState(
            bodies=list(self._bodies.values()),
            contacts=list(self._contacts),
            simulation_time=self._simulation_time,
            step_count=self._step_count,
            total_energy=total_energy,
            collision_count=len(self._contacts),
        )

    def predict(
        self,
        body_id: str,
        steps: int = 30,
        dt: Optional[float] = None,
    ) -> List[np.ndarray]:
        body = self._bodies.get(body_id)
        if body is None:
            return []

        step_dt = dt or self.dt
        pos = body.position.copy()
        vel = body.velocity.copy()
        predictions = [pos.copy()]

        for _ in range(steps):
            vel += self.gravity * step_dt
            pos += vel * step_dt

            if pos[1] - body.radius < self.ground_y:
                pos[1] = self.ground_y + body.radius
                if vel[1] < 0:
                    vel[1] *= -body.restitution

            predictions.append(pos.copy())

        return predictions

    def predict_trajectory(
        self,
        body_id: str,
        steps: int = 60,
        dt: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        positions = self.predict(body_id, steps, dt)
        if not positions:
            return []

        result = []
        for i, pos in enumerate(positions):
            t = i * (dt or self.dt)
            height = float(pos[1] - self.ground_y)
            result.append({
                "step": i, "time": round(t, 4),
                "x": round(float(pos[0]), 4),
                "y": round(float(pos[1]), 4),
                "z": round(float(pos[2]), 4),
                "height": round(height, 4),
                "on_ground": height < 0.01,
            })
        return result

    def apply_force(self, body_id: str, force: Tuple[float, float, float]):
        body = self._bodies.get(body_id)
        if body and body.body_type == BodyType.DYNAMIC:
            f = np.array(force, dtype=np.float32)
            body.acceleration += f / body.mass

    def apply_impulse(self, body_id: str, impulse: Tuple[float, float, float]):
        body = self._bodies.get(body_id)
        if body:
            imp = np.array(impulse, dtype=np.float32)
            body.velocity += imp / body.mass

    def set_velocity(self, body_id: str, vel: Tuple[float, float, float]):
        body = self._bodies.get(body_id)
        if body:
            body.velocity = np.array(vel, dtype=np.float32)

    def reset(self):
        self._bodies.clear()
        self._contacts.clear()
        self._simulation_time = 0.0
        self._step_count = 0

    def shutdown(self):
        if self.use_pybullet:
            try:
                self._p.disconnect(physicsClientId=self._pybullet_client)
            except Exception as e:
                _logger.debug("shutdown 执行失败: %s", e)
                import traceback; import logging
                get_logger("pure_physics_engine").debug('skip: %s', traceback.format_exc()[-120:])
        self.reset()

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "backend": "pybullet" if self.use_pybullet else "numpy",
            "body_count": len(self._bodies),
            "simulation_time": round(self._simulation_time, 3),
            "step_count": self._step_count,
            "gravity": tuple(self.gravity),
            "ground_y": self.ground_y,
            "dt": self.dt,
        }


__all__ = [
    "BodyType", "ShapeType", "RigidBody", "ContactPoint",
    "PhysicsState", "PurePhysicsEngine",
]
