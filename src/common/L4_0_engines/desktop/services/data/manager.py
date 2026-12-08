# -*- coding: utf-8 -*-
import os
import json
import hashlib
from datetime import datetime
from typing import Dict, List, Any, Optional


from common.L3_0_base import BaseModule
class DataManager(BaseModule):
    """数据管理类,实现双重存储和版本控制"""

    def __init__(self, service_name: str):
        self.service_name = service_name
        self.base_dir = os.path.join("services", "data", service_name)
        self.project_data_dir = os.path.join("data", "services", service_name)
        self.version_history_file = os.path.join(
            self.base_dir, "version_history.json")

        # 确保目录存在
        os.makedirs(self.base_dir, exist_ok=True)
        os.makedirs(self.project_data_dir, exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, "models"), exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, "outputs"), exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, "logs"), exist_ok=True)

    def _generate_timestamp(self) -> str:
        """生成时间戳"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def _generate_filename(self, data_type: str, version: str, extension: str = "json") -> str:
        """生成文件名"""
        timestamp = self._generate_timestamp()
        return f"{self.service_name}_{data_type}_{timestamp}_{version}.{extension}"

    def _calculate_hash(self, data: str) -> str:
        """计算数据哈希值"""
        return hashlib.md5(data.encode('utf-8')).hexdigest()

    def _update_version_history(self, version: str, files: List[str], changes: List[str] = None):
        """更新版本历史记录"""
        if changes is None:
            changes = []

        # 读取现有历史记录
        if os.path.exists(self.version_history_file):
            with open(self.version_history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)
        else:
            history = {
                "service": self.service_name,
                "versions": []
            }

        # 添加新版本记录
        new_version = {
            "version": version,
            "timestamp": datetime.now().isoformat(),
            "changes": changes,
            "files": files
        }

        history["versions"].append(new_version)

        # 保存更新后的历史记录
        with open(self.version_history_file, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    def save_data(self, data_type: str, data: Any, version: str = "v1.0.0", extension: str = "json", changes: List[str] = None) -> Dict[str, str]:
        """保存数据到双重存储位置"""
        # 生成文件名
        filename = self._generate_filename(data_type, version, extension)

        # 本地存储路径
        local_subdir = os.path.join(self.base_dir, data_type)
        os.makedirs(local_subdir, exist_ok=True)
        local_file = os.path.join(local_subdir, filename)

        # 项目存储路径
        project_subdir = os.path.join(self.project_data_dir, data_type)
        os.makedirs(project_subdir, exist_ok=True)
        project_file = os.path.join(project_subdir, filename)

        # 序列化数据
        if extension == "json":
            data_str = json.dumps(data, ensure_ascii=False, indent=2)
        else:
            data_str = str(data)

        # 计算哈希值
        hash_value = self._calculate_hash(data_str)

        # 保存到本地存储
        with open(local_file, 'w', encoding='utf-8') as f:
            f.write(data_str)

        # 保存到项目存储
        with open(project_file, 'w', encoding='utf-8') as f:
            f.write(data_str)

        # 保存哈希值文件
        hash_file = f"{local_file}.hash"
        with open(hash_file, 'w', encoding='utf-8') as f:
            f.write(hash_value)

        # 更新版本记录
        self._update_version_history(version, [filename], changes)

        return {
            "local_path": local_file,
            "project_path": project_file,
            "filename": filename,
            "version": version,
            "hash": hash_value
        }

    def read_data(self, filename: str, data_type: str) -> Optional[Any]:
        """读取数据"""
        # 首先尝试从本地存储读取
        local_file = os.path.join(self.base_dir, data_type, filename)

        if os.path.exists(local_file):
            # 验证文件完整性
            hash_file = f"{local_file}.hash"
            if os.path.exists(hash_file):
                with open(hash_file, 'r', encoding='utf-8') as f:
                    expected_hash = f.read().strip()

                with open(local_file, 'r', encoding='utf-8') as f:
                    data_str = f.read()

                actual_hash = self._calculate_hash(data_str)

                if actual_hash != expected_hash:
                    raise ValueError(f"文件完整性验证失败: {filename}")

            # 读取数据
            if filename.endswith(".json"):
                with open(local_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                with open(local_file, 'r', encoding='utf-8') as f:
                    return f.read()

        # 如果本地存储不存在,尝试从项目存储读取
        project_file = os.path.join(self.project_data_dir, data_type, filename)

        if os.path.exists(project_file):
            if project_file.endswith(".json"):
                with open(project_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                with open(project_file, 'r', encoding='utf-8') as f:
                    return f.read()

        return None

    def get_version_history(self) -> Dict[str, Any]:
        """获取版本历史记录"""
        if os.path.exists(self.version_history_file):
            with open(self.version_history_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {
            "service": self.service_name,
            "versions": []
        }

    def list_data_files(self, data_type: str) -> List[str]:
        """列出指定类型的数据文件"""
        local_dir = os.path.join(self.base_dir, data_type)
        files = []

        if os.path.exists(local_dir):
            for file in os.listdir(local_dir):
                if not file.endswith(".hash"):
                    files.append(file)

        return sorted(files)

    def delete_data(self, filename: str, data_type: str) -> bool:
        """删除数据文件"""
        # 删除本地存储文件
        local_file = os.path.join(self.base_dir, data_type, filename)
        local_hash_file = f"{local_file}.hash"

        # 删除项目存储文件
        project_file = os.path.join(self.project_data_dir, data_type, filename)

        deleted = False

        if os.path.exists(local_file):
            os.remove(local_file)
            deleted = True

        if os.path.exists(local_hash_file):
            os.remove(local_hash_file)

        if os.path.exists(project_file):
            os.remove(project_file)
            deleted = True

        return deleted

    def clean_old_data(self, days: int = 30) -> Dict[str, Any]:
        """清理过期数据"""
        import glob
        from datetime import timedelta

        # 计算过期时间
        cutoff_time = datetime.now() - timedelta(days=days)

        deleted_files = []

        # 清理本地存储
        for data_type in ["models", "outputs", "logs"]:
            data_dir = os.path.join(self.base_dir, data_type)
            if os.path.exists(data_dir):
                for file in glob.glob(os.path.join(data_dir, f"{self.service_name}_{data_type}_*.json")):
                    file_mtime = datetime.fromtimestamp(os.path.getmtime(file))
                    if file_mtime < cutoff_time:
                        self.delete_data(os.path.basename(file), data_type)
                        deleted_files.append(os.path.basename(file))

        # 清理项目存储
        for data_type in ["models", "outputs", "logs"]:
            data_dir = os.path.join(self.project_data_dir, data_type)
            if os.path.exists(data_dir):
                for file in glob.glob(os.path.join(data_dir, f"{self.service_name}_{data_type}_*.json")):
                    file_mtime = datetime.fromtimestamp(os.path.getmtime(file))
                    if file_mtime < cutoff_time:
                        if os.path.exists(file):
                            os.remove(file)
                        deleted_files.append(os.path.basename(file))

        return {
            "service": self.service_name,
            "deleted_files": deleted_files,
            "cleanup_time": datetime.now().isoformat()
        }

    def validate_data_integrity(self) -> Dict[str, Any]:
        """验证数据完整性"""
        import glob

        results = {
            "service": self.service_name,
            "valid": 0,
            "invalid": 0,
            "missing_hash": 0,
            "errors": []
        }

        # 检查本地存储
        for data_type in ["models", "outputs", "logs"]:
            data_dir = os.path.join(self.base_dir, data_type)
            if os.path.exists(data_dir):
                for file in glob.glob(os.path.join(data_dir, f"{self.service_name}_{data_type}_*.json")):
                    hash_file = f"{file}.hash"

                    if not os.path.exists(hash_file):
                        results["missing_hash"] += 1
                        results["errors"].append(
                            f"缺失哈希文件: {os.path.basename(file)}")
                        continue

                    with open(file, 'r', encoding='utf-8') as f:
                        data_str = f.read()

                    with open(hash_file, 'r', encoding='utf-8') as f:
                        expected_hash = f.read().strip()

                    actual_hash = self._calculate_hash(data_str)

                    if actual_hash == expected_hash:
                        results["valid"] += 1
                    else:
                        results["invalid"] += 1
                        results["errors"].append(
                            f"哈希不匹配: {os.path.basename(file)}")

        return results


class DataManagerFactory(BaseModule):
    """数据管理工厂类"""

    _instances = {}

    @classmethod
    def get_instance(cls, service_name: str) -> DataManager:
        """获取数据管理器实例"""
        if service_name not in cls._instances:
            cls._instances[service_name] = DataManager(service_name)
        return cls._instances[service_name]

    @classmethod
    def get_all_instances(cls) -> List[DataManager]:
        """获取所有数据管理器实例"""
        return list(cls._instances.values())


# 示例使用
if __name__ == "__main__":
    # 创建数据管理器
    dm = DataManager("minimind")

    # 保存数据
    test_data = {"message": "Hello, World!",
                 "timestamp": datetime.now().isoformat()}
    result = dm.save_data("outputs", test_data, version="v1.0.0")
    print(f"保存结果: {result}")

    # 读取数据
    loaded_data = dm.read_data(result["filename"], "outputs")
    print(f"读取数据: {loaded_data}")

    # 获取版本历史
    history = dm.get_version_history()
    print(f"版本历史: {json.dumps(history, ensure_ascii=False, indent=2)}")

    # 列出数据文件
    files = dm.list_data_files("outputs")
    print(f"数据文件列表: {files}")

    # 验证数据完整性
    integrity = dm.validate_data_integrity()
    print(f"数据完整性: {json.dumps(integrity, ensure_ascii=False, indent=2)}")
