from common.L1_0_definitions.types.permissions.level_types import *  # noqa: F401, F403
from common.L4_0_engines.safety.permissions.organization import *  # noqa: F401, F403
from common.L4_0_engines.safety.permissions.user.identity import *  # noqa: F401, F403
from common.L4_0_engines.safety.permissions.physical_key import *  # noqa: F401, F403
from common.L4_0_engines.safety.permissions.user.manager import *  # noqa: F401, F403
from common.L4_0_engines.safety.permissions.validator import *  # noqa: F401, F403
from common.L4_0_engines.infra.permission_system import *  # noqa: F401, F403

if __name__ == "__main__":
    print("=" * 70)
    print("四级权限系统 - 物理密钥 + 组织职位")
    print("=" * 70)

    ps = PermissionSystem()

    print("\n📋 组织职位:")
    for pos in ps.list_positions():
        print(f"   {pos['position_id']}: {pos['position_name']} (等级{pos['level']}) - {pos['department']}")

    print("\n📝 用户注册:")

    user1 = ps.register_user(
        username="张三",
        id_card="110101199001011234",
        phone="13800000001",
        email="zhangsan@company.com",
        company_id="COMP_001",
        position_id="staff",
        employee_id="E001"
    )
    print(f"   普通员工: {user1}")

    user2 = ps.register_user(
        username="李四",
        id_card="110101199001015678",
        phone="13800000002",
        email="lisi@company.com",
        company_id="COMP_001",
        position_id="operator",
        employee_id="E002"
    )
    print(f"   运维工程师: {user2}")

    user3 = ps.register_user(
        username="王五",
        id_card="110101199001019012",
        phone="13800000003",
        email="wangwu@company.com",
        company_id="COMP_001",
        position_id="developer",
        employee_id="E003"
    )
    print(f"   开发工程师: {user3}")

    user4 = ps.register_user(
        username="赵六",
        id_card="110101199001013456",
        phone="13800000004",
        email="zhaoliu@company.com",
        company_id="COMP_001",
        position_id="tech_lead",
        employee_id="E004"
    )
    print(f"   技术负责人: {user4}")

    print("\n🔐 登录测试:")

    success, token1 = ps.login_with_password(user1, "password")
    print(f"   普通员工: {'✅' if success else '❌'} | Token: {token1[:16] if token1 else 'None'}...")

    success, token4 = ps.login_with_password(user4, "password")
    print(f"   技术负责人: {'✅' if success else '❌'} | Token: {token4[:16] if token4 else 'None'}...")

    print("\n🔒 权限验证:")

    if token1:
        info = ps.get_user_info(token1)
        if info:
            print("   普通员工权限:")
            print(f"      权限等级: {info['permission_level_name']}")
            print(f"      有效权限位: {bin(info['effective_permissions'])}")

    if token4:
        info = ps.get_user_info(token4)
        if info:
            print("   技术负责人权限:")
            print(f"      权限等级: {info['permission_level_name']}")
            print(f"      有效权限位: {bin(info['effective_permissions'])}")

    print("\n📝 权限变更:")
    if token4:
        result = ps.update_user_permission(token4, user1, new_level=2, reason="晋升为运维")
        print(f"   变更结果: {result}")

    print("\n📊 最终用户列表:")
    users = ps.user_manager.list_users_by_company("COMP_001")
    for u in users:
        print(f"   {u['username']} | {u['position_id']} | 等级{u['permission_level']} | {'活跃' if u['is_active'] else '禁用'}")
