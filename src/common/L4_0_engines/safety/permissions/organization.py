
from __future__ import annotations

from typing import Dict, List, Optional

from common.L1_0_definitions.types.permissions.level_types import PermissionLevel, PermissionFlags
from common.L1_0_definitions.types.safety.organization_types import OrganizationPosition


class OrganizationStructure:
    def __init__(self):
        self.positions = {
            "intern": OrganizationPosition(
                position_id="intern",
                position_name="实习生",
                department="产品部",
                permission_level=PermissionLevel.USER,
                default_permissions=PermissionFlags.USER_BASIC | PermissionFlags.USER_QUERY,
                description="基础使用权限"
            ),
            "staff": OrganizationPosition(
                position_id="staff",
                position_name="普通员工",
                department="产品部",
                permission_level=PermissionLevel.USER,
                default_permissions=PermissionFlags.USER_BASIC | PermissionFlags.USER_QUERY | PermissionFlags.USER_DRAW,
                description="完整使用权限"
            ),
            "operator": OrganizationPosition(
                position_id="operator",
                position_name="运维工程师",
                department="运维部",
                permission_level=PermissionLevel.MAINTAINER,
                default_permissions=PermissionFlags.MAINTAIN_BACKUP | PermissionFlags.MAINTAIN_RESTORE | PermissionFlags.MAINTAIN_MONITOR | PermissionFlags.MAINTAIN_CLEANUP,
                description="系统维护权限"
            ),
            "developer": OrganizationPosition(
                position_id="developer",
                position_name="开发工程师",
                department="研发部",
                permission_level=PermissionLevel.DEVELOPER,
                default_permissions=PermissionFlags.DEVELOP_TRAIN | PermissionFlags.DEVELOP_DEPLOY | PermissionFlags.DEVELOP_DEBUG,
                description="开发调试权限"
            ),
            "senior_developer": OrganizationPosition(
                position_id="senior_developer",
                position_name="高级开发工程师",
                department="研发部",
                permission_level=PermissionLevel.DEVELOPER,
                default_permissions=PermissionFlags.DEVELOP_TRAIN | PermissionFlags.DEVELOP_DEPLOY | PermissionFlags.DEVELOP_DEBUG | PermissionFlags.DEVELOP_MODIFY,
                description="完整开发权限"
            ),
            "tech_lead": OrganizationPosition(
                position_id="tech_lead",
                position_name="技术负责人",
                department="研发部",
                permission_level=PermissionLevel.OWNER,
                default_permissions=PermissionFlags.OWNER_ALL,
                description="所有者权限"
            ),
            "cto": OrganizationPosition(
                position_id="cto",
                position_name="首席技术官",
                department="管理层",
                permission_level=PermissionLevel.OWNER,
                default_permissions=PermissionFlags.OWNER_ALL,
                description="所有者权限"
            )
        }

    def get_position(self, position_id: str) -> Optional[OrganizationPosition]:
        return self.positions.get(position_id)

    def list_positions(self) -> List[Dict]:
        return [
            {
                "position_id": p.position_id,
                "position_name": p.position_name,
                "department": p.department,
                "level": p.permission_level.value,
                "description": p.description
            }
            for p in self.positions.values()
        ]


__all__ = ["OrganizationPosition", "OrganizationStructure"]
