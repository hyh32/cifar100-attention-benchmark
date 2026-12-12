from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List
import yaml


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并字典，override 覆盖 base 中的同名字段。"""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_update(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_config(config_path: str | Path, base_path: str | Path | None = None) -> Dict[str, Any]:
    """加载 YAML 配置文件，并自动合并 base.yaml（若存在或指定）。"""
    cfg_path = Path(config_path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    if base_path is None:
        candidate = cfg_path.parent / "base.yaml"
        if candidate.exists() and candidate.resolve() != cfg_path.resolve():
            base_path = candidate

    if base_path is not None:
        with Path(base_path).open("r", encoding="utf-8") as f:
            base_cfg: Dict[str, Any] = yaml.safe_load(f) or {}
        cfg = _deep_update(base_cfg, cfg)
    return cfg


def _parse_value(raw: str) -> Any:
    """将命令行覆盖值解析为合适的 Python 类型。"""
    return yaml.safe_load(raw)


def merge_cli_overrides(cfg: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    """支持通过 key=value（如 train.epochs=30）覆盖配置项。"""
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"无效的覆盖参数格式（应为 key=value）: {item}")
        key_path, raw_val = item.split("=", 1)
        keys = key_path.strip().split(".")
        cur = out
        for k in keys[:-1]:
            if k not in cur or not isinstance(cur[k], dict):
                cur[k] = {}
            cur = cur[k]
        cur[keys[-1]] = _parse_value(raw_val)
    return out
