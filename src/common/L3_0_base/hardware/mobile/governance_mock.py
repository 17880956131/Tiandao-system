# -*- coding: utf-8 -*-
"""P823 手机端系统治理接口层 — Mock 后端（离线验证 / PC 开发闭环）

本后端以**确定性 canned 数据**实现与 ADB 后端完全一致的原语接口，
供治理服务层离线验证、PC 端开发闭环与单元测试使用
（对齐 P196 模拟传感器先例：不触碰真机、不发起任何 adb 命令）。

接口契约（与 ADB 后端同形同名）：
  - 所有快照方法返回与真机 dumpsys 同形状的 dict/list；
  - 所有写方法（uninstall / clear / revoke / set_appops）模拟成功；
  - 数据为静态常量，多次调用返回同值，便于断言。

创建：2026-10-20
作者：徐源泽（17880） + AI 辅助
"""
from __future__ import annotations


class OfflineGovernanceBackend:
    """手机端系统治理离线兜底后端（规范名；旧名 MockGovernanceBackend 为兼容别名）。

    参数:
        device_id: 设备标识（mock 下仅作记录，不参与任何命令执行）。

    注意:
        本类无外部副作用——不执行 adb、不读写真机文件系统。
    """

    # ---- 确定性 canned 数据 ----------------------------------------------

    #: 第三方应用（3 个：1 个可疑样例 + 1 个正常 + 1 个本端客户端）
    _THIRD_PARTY_PACKAGES = [
        "com.tiandao.tiandao_mobile_client",
        "com.tencent.mm",
        # 可疑样例：installer 未知 + 短信/定位权限 + 包名含 "root" 特征词
        "com.fake.rootcleaner",
    ]
    _SYSTEM_PACKAGES = [
        "com.android.shell",
        "com.android.settings",
        "com.android.systemui",
        "com.android.phone",
    ]
    #: installerPackageName（None = 未知来源，对应 dumpsys installerPackageName=null）
    _INSTALLERS = {
        "com.tiandao.tiandao_mobile_client": "com.android.vending",
        "com.tencent.mm": "com.android.vending",
        "com.fake.rootcleaner": None,
    }
    #: pkg -> {app_size_b, data_size_b, cache_size_b}（形状同 dumpsys diskstats）
    _DISKSTATS = {
        "com.tiandao.tiandao_mobile_client": {
            "app_size_b": 47185920,    # 45 MB
            "data_size_b": 8388608,    # 8 MB
            "cache_size_b": 2097152,    # 2 MB
        },
        "com.tencent.mm": {
            "app_size_b": 188743680,   # 180 MB
            "data_size_b": 94371840,   # 90 MB
            "cache_size_b": 26214400,   # 25 MB
        },
        # 可疑样例：缓存异常臃肿（120 MB）
        "com.fake.rootcleaner": {
            "app_size_b": 6291456,      # 6 MB
            "data_size_b": 3145728,     # 3 MB
            "cache_size_b": 125829120,  # 120 MB
        },
    }
    #: pkg -> [{permission, granted, dangerous}]
    _PERMISSIONS = {
        "com.tiandao.tiandao_mobile_client": [
            {"permission": "android.permission.INTERNET",
             "granted": True, "dangerous": False},
            {"permission": "android.permission.ACCESS_FINE_LOCATION",
             "granted": False, "dangerous": True},
        ],
        "com.tencent.mm": [
            {"permission": "android.permission.INTERNET",
             "granted": True, "dangerous": False},
            {"permission": "android.permission.ACCESS_FINE_LOCATION",
             "granted": True, "dangerous": True},
            {"permission": "android.permission.CAMERA",
             "granted": False, "dangerous": True},
        ],
        # 可疑样例：未知来源 + 短信收发/定位权限组合
        "com.fake.rootcleaner": [
            {"permission": "android.permission.INTERNET",
             "granted": True, "dangerous": False},
            {"permission": "android.permission.SEND_SMS",
             "granted": True, "dangerous": True},
            {"permission": "android.permission.READ_SMS",
             "granted": True, "dangerous": True},
            {"permission": "android.permission.ACCESS_FINE_LOCATION",
             "granted": True, "dangerous": True},
            {"permission": "android.permission.RECORD_AUDIO",
             "granted": False, "dangerous": True},
        ],
    }
    #: (pkg, op) -> AppOps 模式（allow / ignore / ...）
    _APPOPS = {
        ("com.fake.rootcleaner", "RUN_IN_BACKGROUND"): "ignore",
    }

    def __init__(self, device_id: "str | None" = None, **kwargs: object) -> None:
        """记录 device_id（mock 下不发起任何连接）。"""
        self.device_id = device_id

    # ---- 快照类原语 -------------------------------------------------------

    def get_battery_snapshot(self) -> dict:
        """返回电池快照（level=82，USB 充电，健康，36.5°C）。"""
        return {
            "level": 82,
            "status": 2,          # 2 = USB 充电
            "health": 2,          # 2 = good
            "temperature_c": 36.5,
            "voltage_mv": 4320,
            "ac_powered": False,
            "present": True,
        }

    def get_memory_snapshot(self) -> dict:
        """返回内存快照（总 15GB，free/available 为静态值）。"""
        return {
            "total_kb": 15 * 1024 * 1024,    # 15728640 KB ≈ 15 GB
            "free_kb": 2 * 1024 * 1024,      # 2097152 KB ≈ 2 GB
            "available_kb": 3 * 1024 * 1024,  # 3145728 KB ≈ 3 GB
        }

    def get_storage_snapshot(self) -> dict:
        """返回 /data 分区存储快照（128GB，已用 40%）。"""
        total_kb = 128 * 1024 * 1024    # 134217728 KB ≈ 128 GB
        used_kb = int(total_kb * 0.4)   # 40% 已用
        return {
            "mount": "/data",
            "total_kb": total_kb,
            "used_kb": used_kb,
            "available_kb": total_kb - used_kb,
            "use_pct": 40.0,
        }

    def get_thermal_snapshot(self) -> dict:
        """返回热状态快照（thermal_status=0 无抑制，33.2°C）。"""
        return {"thermal_status": 0, "temperature_c": 33.2}

    def get_process_snapshot(self) -> dict:
        """返回进程快照（42 任务，CPU 12.5%，top3 进程静态列表）。"""
        return {
            "task_count": 42,
            "cpu_usage_pct": 12.5,
            "top_processes": [
                {"pid": 3124, "user": "u0_a123", "cpu_pct": 18.2,
                 "mem_pct": 6.4,
                 "args": "com.tiandao.tiandao_mobile_client"},
                {"pid": 1872, "user": "system", "cpu_pct": 9.1,
                 "mem_pct": 4.2, "args": "com.android.systemui"},
                {"pid": 941, "user": "root", "cpu_pct": 3.3,
                 "mem_pct": 1.8, "args": "/system/bin/surfaceflinger"},
            ],
        }

    def get_network_snapshot(self) -> dict:
        """返回网络快照（已连 Wi-Fi，无移动数据）。"""
        return {
            "active_network": "wifi",
            "has_wifi": True,
            "wifi_ssid": "Tiandao-Test",
            "has_mobile_data": False,
        }

    # ---- 应用清单 / 安装来源 ---------------------------------------------

    def get_package_list(self, include_system: bool = False) -> list:
        """返回已安装包列表（默认仅第三方；include_system=True 含系统包）。"""
        pkgs = list(self._THIRD_PARTY_PACKAGES)
        if include_system:
            pkgs = self._SYSTEM_PACKAGES + pkgs
        return pkgs

    def get_installer_source(self, pkg: str) -> "str | None":
        """返回安装来源包名；未知来源（可疑样例）返回 None。"""
        return self._INSTALLERS.get(pkg)

    def get_granted_permissions(self, pkg: str) -> list:
        """返回权限列表（含 granted/dangerous 字段）；未知包返回空表。"""
        return [dict(p) for p in self._PERMISSIONS.get(pkg, [])]

    # ---- 磁盘占用 ----------------------------------------------------------

    def get_diskstats_map(self) -> dict:
        """返回全部第三方包磁盘占用映射（形状同 dumpsys diskstats）。"""
        return {pkg: dict(v) for pkg, v in self._DISKSTATS.items()}

    def get_cache_size(self, pkg: str) -> "int | None":
        """返回指定包缓存大小（字节）；未知包返回 None。"""
        entry = self._DISKSTATS.get(pkg)
        return entry["cache_size_b"] if entry else None

    # ---- 写操作（全部模拟成功） -------------------------------------------

    def uninstall_package(self, pkg: str) -> dict:
        """模拟卸载第三方应用（始终返回 success=True）。"""
        return {"success": True, "message": "mock uninstall ok", "pkg": pkg}

    def cleanup_external_residue(self, pkg: str) -> dict:
        """模拟清理外部存储残留（返回固定残留路径清单）。"""
        removed = [f"/sdcard/Android/data/{pkg}_residue.tmp"]
        return {
            "success": True,
            "removed": removed,
            "message": f"mock removed {len(removed)} residue(s)",
        }

    def revoke_permission(self, pkg: str, permission: str) -> dict:
        """模拟撤销指定权限（始终返回 success=True）。"""
        return {"success": True,
                "message": f"mock revoked {permission} on {pkg}"}

    def get_appops(self, pkg: str, op: str) -> "str | None":
        """返回 AppOps 模式（allow/ignore/...）；未配置返回 None。"""
        return self._APPOPS.get((pkg, op))

    def set_appops(self, pkg: str, op: str, mode: str) -> dict:
        """模拟设置 AppOps 模式（始终返回 success=True）。"""
        return {"success": True,
                "message": f"mock set {op} on {pkg} -> {mode}"}

    def clear_external_cache(self, pkg: str) -> dict:
        """模拟清空外部缓存；释放字节数=该包 canned 缓存大小（未知包 None）。"""
        freed = self.get_cache_size(pkg)
        return {"success": True, "freed_b": freed,
                "message": f"mock cleared external cache of {pkg}"}

    def clear_app_data(self, pkg: str) -> dict:
        """模拟清空应用数据（始终返回 success=True）。"""
        return {"success": True,
                "message": f"mock cleared app data of {pkg}"}


# 兼容别名：旧 dotted class_path / 既有 import 继续指向本离线治理后端。
MockGovernanceBackend = OfflineGovernanceBackend
