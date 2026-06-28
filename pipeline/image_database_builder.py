"""从 manual.json 构建零件图片数据库。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict


def build_images_database_from_manual(data_folder: str | Path) -> Dict[str, str]:
    """
    读取数据目录中的 manual.json，返回 ``{part_id: image_path}``。

    Args:
        data_folder: 包含 manual.json 和图片文件夹的数据目录。

    Returns:
        零件 ID 到图片路径的映射。
    """
    data_path = Path(data_folder)
    manual_path = data_path / "manual.json"

    if not manual_path.is_file():
        raise FileNotFoundError(f"未找到 manual.json: {manual_path}")

    with manual_path.open("r", encoding="utf-8") as file:
        manual_data = json.load(file)

    parts = manual_data.get("parts", {})
    if not isinstance(parts, dict):
        raise ValueError("manual.json 中的 parts 必须是对象")

    images_database: Dict[str, str] = {}
    for part_id, part_info in parts.items():
        if not isinstance(part_info, dict):
            continue

        image_path = part_info.get("image_path")
        if image_path:
            images_database[str(part_id)] = str(data_path / image_path)

    return images_database

