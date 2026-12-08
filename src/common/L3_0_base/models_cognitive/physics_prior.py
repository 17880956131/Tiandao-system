#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
物理先验系统
为世界模型集成物理世界的基本定律约束
"""

import numpy as np
import logging
import time
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum

from common.L3_0_base import BaseModule


class PhysicsLaw(Enum):
    """物理定律类型"""
    CONSERVATION_ENERGY = "conservation_energy"
    CONSERVATION_MASS = "conservation_mass"
    CONSERVATION_MOMENTUM = "conservation_momentum"
    NEWTON_SECOND = "newton_second"
    ENTROPY_INCREASE = "entropy_increase"
    ACTION_REACTION = "action_reaction"
    CONTINUITY = "continuity"
    CAUSALITY = "causality"


@dataclass
class PhysicsConstraint:
    """物理约束"""

    law: PhysicsLaw
    applicability: Callable[[Dict], bool]
    constraint_func: Callable[[Dict], float]
    weight: float
    description: str


@dataclass
class PhysicalState:
    """物理状态"""

    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    mass: float
    energy: float
    momentum: np.ndarray
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class PhysicsPriorSystem(BaseModule):
    """物理先验系统 - 为世界模型提供物理约束"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name='PhysicsPriorSystem')
        self.config = config or {}

        self.enabled_laws = self.config.get('enabled_laws', [
            PhysicsLaw.CONSERVATION_ENERGY,
            PhysicsLaw.NEWTON_SECOND,
            PhysicsLaw.CONTINUITY,
            PhysicsLaw.CAUSALITY
        ])

        self.constraint_weight = self.config.get('constraint_weight', 0.3)
        self.tolerance = self.config.get('tolerance', 1e-6)

        self.constraints: List[PhysicsConstraint] = []
        self._register_constraints()

        self.state_history: List[PhysicalState] = []
        self.max_history = 1000

        self.physics_violations: List[Dict[str, Any]] = []

        self.logger.info("物理先验系统初始化完成,启用 %s 条物理定律", len(self.enabled_laws))

    def _register_constraints(self):
        """注册物理约束"""
        self.constraints = []

        if PhysicsLaw.CONSERVATION_ENERGY in self.enabled_laws:
            self.constraints.append(PhysicsConstraint(
                law=PhysicsLaw.CONSERVATION_ENERGY,
                applicability=lambda s: 'energy' in s and 'prev_energy' in s,
                constraint_func=self._energy_conservation_violation,
                weight=0.9,
                description="能量守恒:孤立系统总能量保持不变"
            ))

        if PhysicsLaw.NEWTON_SECOND in self.enabled_laws:
            self.constraints.append(PhysicsConstraint(
                law=PhysicsLaw.NEWTON_SECOND,
                applicability=lambda s: all(
                    k in s for k in ['force', 'mass', 'acceleration']),
                constraint_func=self._newton_second_violation,
                weight=0.95,
                description="牛顿第二定律:F=ma"
            ))

        if PhysicsLaw.CONSERVATION_MOMENTUM in self.enabled_laws:
            self.constraints.append(PhysicsConstraint(
                law=PhysicsLaw.CONSERVATION_MOMENTUM,
                applicability=lambda s: 'momentum' in s and 'prev_momentum' in s,
                constraint_func=self._momentum_conservation_violation,
                weight=0.85,
                description="动量守恒:孤立系统动量保持不变"
            ))

        if PhysicsLaw.CONTINUITY in self.enabled_laws:
            self.constraints.append(PhysicsConstraint(
                law=PhysicsLaw.CONTINUITY,
                applicability=lambda s: 'position' in s and 'prev_position' in s,
                constraint_func=self._continuity_violation,
                weight=0.7,
                description="连续性:物体不能瞬间移动"
            ))

        if PhysicsLaw.CAUSALITY in self.enabled_laws:
            self.constraints.append(PhysicsConstraint(
                law=PhysicsLaw.CAUSALITY,
                applicability=lambda s: 'timestamp' in s and 'prev_timestamp' in s,
                constraint_func=self._causality_violation,
                weight=0.9,
                description="因果性:结果不能先于原因"
            ))

        if PhysicsLaw.ENTROPY_INCREASE in self.enabled_laws:
            self.constraints.append(PhysicsConstraint(
                law=PhysicsLaw.ENTROPY_INCREASE,
                applicability=lambda s: 'entropy' in s and 'prev_entropy' in s,
                constraint_func=self._entropy_violation,
                weight=0.6,
                description="熵增原理:孤立系统熵不减"
            ))

        if PhysicsLaw.ACTION_REACTION in self.enabled_laws:
            self.constraints.append(PhysicsConstraint(
                law=PhysicsLaw.ACTION_REACTION,
                applicability=lambda s: 'action_force' in s and 'reaction_force' in s,
                constraint_func=self._action_reaction_violation,
                weight=0.8,
                description="作用反作用:相互作用的物体间作用力等大反向"
            ))

    def add_state(self, state: Dict[str, Any]):
        """添加物理状态"""

        if 'timestamp' not in state:
            state['timestamp'] = time.time()

        physical_state = PhysicalState(
            position=state.get('position', np.zeros(3)),
            velocity=state.get('velocity', np.zeros(3)),
            acceleration=state.get('acceleration', np.zeros(3)),
            mass=state.get('mass', 1.0),
            energy=state.get('energy', 0.0),
            momentum=state.get('momentum', np.zeros(3)),
            timestamp=state['timestamp'],
            metadata=state.get('metadata', {})
        )

        self.state_history.append(physical_state)
        if len(self.state_history) > self.max_history:
            self.state_history.pop(0)

    def evaluate_constraints(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """评估物理约束"""

        if prev_state is None and len(self.state_history) > 0:
            prev_state = {
                'position': self.state_history[-1].position,
                'velocity': self.state_history[-1].velocity,
                'energy': self.state_history[-1].energy,
                'momentum': self.state_history[-1].momentum,
                'timestamp': self.state_history[-1].timestamp
            }

        combined_state = {**state}
        if prev_state:
            for key, value in prev_state.items():
                combined_state[f'prev_{key}'] = value

        violations = []
        total_violation = 0.0

        for constraint in self.constraints:
            if not constraint.applicability(combined_state):
                continue

            violation = constraint.constraint_func(combined_state)
            weighted_violation = violation * constraint.weight

            if violation > self.tolerance:
                violations.append({
                    'law': constraint.law.value,
                    'violation_magnitude': violation,
                    'weighted_violation': weighted_violation,
                    'description': constraint.description
                })
                total_violation += weighted_violation

        return {
            'total_violation': total_violation,
            'violations': violations,
            'constraint_count': len(self.constraints),
            'violated_count': len(violations)
        }

    def _energy_conservation_violation(self, state: Dict) -> float:
        """能量守恒违规程度"""
        energy = state.get('energy', 0.0)
        prev_energy = state.get('prev_energy', energy)

        system_type = state.get('system_type', 'closed')
        if system_type == 'closed':
            return abs(energy - prev_energy) / (abs(prev_energy) + 1e-6)
        return 0.0

    def _newton_second_violation(self, state: Dict) -> float:
        """牛顿第二定律违规程度"""
        force = np.array(state.get('force', np.zeros(3)))
        mass = state.get('mass', 1.0)
        acceleration = np.array(state.get('acceleration', np.zeros(3)))

        predicted_force = mass * acceleration
        return np.linalg.norm(force - predicted_force) / (np.linalg.norm(predicted_force) + 1e-6)

    def _momentum_conservation_violation(self, state: Dict) -> float:
        """动量守恒违规程度"""
        momentum = np.array(state.get('momentum', np.zeros(3)))
        prev_momentum = np.array(state.get('prev_momentum', np.zeros(3)))

        system_type = state.get('system_type', 'closed')
        if system_type == 'closed':
            return np.linalg.norm(momentum - prev_momentum) / (np.linalg.norm(prev_momentum) + 1e-6)
        return 0.0

    def _continuity_violation(self, state: Dict) -> float:
        """连续性违规程度"""
        position = np.array(state.get('position', np.zeros(3)))
        prev_position = np.array(state.get('prev_position', np.zeros(3)))
        dt = state.get('timestamp', time.time()) - \
            state.get('prev_timestamp', time.time())

        if dt <= 0:
            return 1.0

        velocity_estimated = (position - prev_position) / dt
        max_velocity = 3e8

        if np.any(np.abs(velocity_estimated) > max_velocity):
            return 1.0

        return 0.0

    def _causality_violation(self, state: Dict) -> float:
        """因果性违规程度"""
        timestamp = state.get('timestamp', time.time())
        prev_timestamp = state.get('prev_timestamp', timestamp)

        if timestamp < prev_timestamp:
            return 1.0

        return 0.0

    def _entropy_violation(self, state: Dict) -> float:
        """熵增违规程度"""
        entropy = state.get('entropy', 0.0)
        prev_entropy = state.get('prev_entropy', entropy)

        system_type = state.get('system_type', 'isolated')
        if system_type == 'isolated':
            if entropy < prev_entropy:
                return (prev_entropy - entropy) / (abs(prev_entropy) + 1e-6)
        return 0.0

    def _action_reaction_violation(self, state: Dict) -> float:
        """作用反作用违规程度"""
        action_force = np.array(state.get('action_force', np.zeros(3)))
        reaction_force = np.array(state.get('reaction_force', np.zeros(3)))

        if np.linalg.norm(action_force + reaction_force) > self.tolerance:
            return np.linalg.norm(action_force + reaction_force) / (np.linalg.norm(action_force) + 1e-6)
        return 0.0

    def apply_physics_prior(
        self,
        predicted_state: Dict[str, Any],
        actual_state: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """应用物理先验修正预测"""
        prev_state = self.state_history[-1].__dict__ if self.state_history else None

        violations = self.evaluate_constraints(predicted_state, prev_state)

        corrected_state = predicted_state.copy()

        if violations['total_violation'] > self.tolerance:
            corrected_state = self._correct_state_violations(
                predicted_state,
                violations,
                prev_state
            )

            self.physics_violations.append({
                'timestamp': time.time(),
                'original_state': predicted_state,
                'corrected_state': corrected_state,
                'violations': violations
            })

        return {
            'corrected_state': corrected_state,
            'violations': violations,
            'was_corrected': violations['total_violation'] > self.tolerance
        }

    def _correct_state_violations(
        self,
        state: Dict[str, Any],
        violations: Dict[str, Any],
        prev_state: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """修正违反物理定律的状态"""
        corrected = state.copy()

        for violation in violations['violations']:
            law = violation['law']

            if law == PhysicsLaw.CONSERVATION_ENERGY.value and prev_state:
                corrected['energy'] = prev_state.get(
                    'energy', state.get('energy', 0.0))

            elif law == PhysicsLaw.CONTINUITY.value and prev_state:
                max_displacement = 3e8 * \
                    (state.get('timestamp', time.time()) -
                     prev_state.get('timestamp', 0))
                position = np.array(corrected.get('position', np.zeros(3)))
                prev_position = np.array(
                    prev_state.get('position', np.zeros(3)))
                displacement = position - prev_position

                if np.linalg.norm(displacement) > max_displacement:
                    direction = displacement / \
                        (np.linalg.norm(displacement) + 1e-6)
                    corrected['position'] = prev_position + \
                        direction * max_displacement

            elif law == PhysicsLaw.NEWTON_SECOND.value:
                mass = corrected.get('mass', 1.0)
                acceleration = corrected.get('acceleration', np.zeros(3))
                corrected['force'] = mass * acceleration

        return corrected

    def predict_with_physics(
        self,
        initial_state: Dict[str, Any],
        action: Dict[str, Any],
        steps: int = 1
    ) -> List[Dict[str, Any]]:
        """使用物理先验进行预测"""
        predictions = []
        current_state = initial_state.copy()

        for step in range(steps):
            predicted_next = self._physics_step(current_state, action)

            correction = self.apply_physics_prior(predicted_next)
            final_next = correction['corrected_state']

            predictions.append(final_next)
            current_state = final_next

        return predictions

    def _physics_step(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any]
    ) -> Dict[str, Any]:
        """单步物理模拟"""
        position = np.array(state.get('position', np.zeros(3)))
        velocity = np.array(state.get('velocity', np.zeros(3)))
        acceleration = np.array(state.get('acceleration', np.zeros(3)))
        mass = state.get('mass', 1.0)

        force = np.array(action.get('force', np.zeros(3)))

        acceleration = force / mass if mass > 0 else np.zeros(3)

        dt = action.get('dt', 0.1)
        new_velocity = velocity + acceleration * dt
        new_position = position + velocity * dt + 0.5 * acceleration * dt * dt

        kinetic_energy = 0.5 * mass * np.dot(new_velocity, new_velocity)
        potential_energy = state.get('potential_energy', 0.0)
        total_energy = kinetic_energy + potential_energy

        return {
            'position': new_position,
            'velocity': new_velocity,
            'acceleration': acceleration,
            'mass': mass,
            'energy': total_energy,
            'momentum': mass * new_velocity,
            'timestamp': state.get('timestamp', time.time()) + dt
        }

    def get_physics_metrics(self) -> Dict[str, Any]:
        """获取物理指标"""

        recent_violations = self.physics_violations[-100:]

        violation_by_law = {}
        for v in recent_violations:
            violations_list = v.get('violations', [])
            if isinstance(violations_list, list):
                for violation in violations_list:
                    if isinstance(violation, dict) and 'law' in violation:
                        law = violation['law']
                        if law not in violation_by_law:
                            violation_by_law[law] = 0
                        violation_by_law[law] += 1

        return {
            'total_violations': len(self.physics_violations),
            'recent_violations': len(recent_violations),
            'violations_by_law': violation_by_law,
            'active_constraints': len(self.constraints),
            'enabled_laws': [law.value for law in self.enabled_laws],
            'state_history_size': len(self.state_history)
        }

    def get_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return {
            'physics_metrics': self.get_physics_metrics(),
            'constraint_weight': self.constraint_weight,
            'tolerance': self.tolerance,
            'active_laws': [c.law.value for c in self.constraints]
        }
