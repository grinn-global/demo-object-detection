"""
Load configuration from a YAML file.
Resolve specified path fields relative to the configuration file location.
"""

from pathlib import Path

import yaml


def _resolve_path(base_dir, value):
    path = Path(value).expanduser()

    if not path.is_absolute():
        path = base_dir / path

    return str(path.resolve())


def _resolve_config_field(config, field, base_dir):
    keys = field.split(".")
    node = config

    for key in keys[:-1]:
        node = node[key]

    final_key = keys[-1]
    node[final_key] = _resolve_path(base_dir, node[final_key])


def load_config(config_path):
    path_fields = [
        "media.video.source",
        "detector.models.tflite",
        "detector.models.deepx",
        "detector.labels",
    ]

    config_path = Path(config_path).expanduser().resolve()

    with config_path.open("r") as f:
        config = yaml.safe_load(f)

    for field in path_fields:
        _resolve_config_field(config, field, config_path.parent)

    return config
