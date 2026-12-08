"""
cost.py
成本估算器
基于实际运营数据
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

from typing import Dict


class CostEstimator(BaseModule):
    """
    成本估算器
    基于实际运营数据
    """

    def __init__(self):
        self.hardware = {
            'server': 50000,
            'storage': 20000,
            'network': 10000,
            'key_devices': 30000,
            'total_hardware': 110000
        }

        self.monthly = {
            'electricity': 5000,
            'bandwidth': 3000,
            'cloud_services': 2000,
            'maintenance': 10000,
            'total_monthly': 20000
        }

        self.labor = {
            'developers_3': 60000,
            'ops_2': 40000,
            'support_2': 30000,
            'manager_1': 30000,
            'total_labor': 160000
        }

    def estimate(self, users: int) -> Dict:
        storage_per_user_mb = 10
        total_storage_gb = users * storage_per_user_mb / 1024

        bandwidth_per_user_mb = 100
        total_bandwidth_gb = users * bandwidth_per_user_mb / 1024

        servers_needed = max(1, users // 10000)
        extended_hardware = self.hardware['total_hardware'] * servers_needed

        return {
            'one_time': {
                'hardware': extended_hardware,
                'setup': 50000,
                'total_one_time': extended_hardware + 50000
            },
            'monthly': {
                'operations': self.monthly['total_monthly'] * servers_needed,
                'labor': self.labor['total_labor'],
                'storage': total_storage_gb * 0.1,
                'bandwidth': total_bandwidth_gb * 0.5,
                'total_monthly': (self.monthly['total_monthly'] * servers_needed +
                                 self.labor['total_labor'] +
                                 total_storage_gb * 0.1 +
                                 total_bandwidth_gb * 0.5)
            },
            'per_user': {
                'one_time': (extended_hardware + 50000) / max(1, users),
                'monthly': ((self.monthly['total_monthly'] * servers_needed +
                            self.labor['total_labor']) / max(1, users)),
                'break_even_users': int(self.labor['total_labor'] / 50)
            }
        }


__all__ = ['CostEstimator']
