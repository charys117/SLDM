import ast
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - for Python < 3.11
    import tomli as tomllib
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    PydanticBaseSettingsSource,
)
from pydantic import BaseModel
from typing import TYPE_CHECKING, Any


def load_toml(path: str) -> dict:
    toml_path = Path(path)
    if not toml_path.is_file():
        raise FileNotFoundError(f"Config file not found: {toml_path}")

    with toml_path.open("rb") as f:
        return tomllib.load(f)


def deep_update(base: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def parse_override(override: str) -> tuple[list[str], object]:
    if "=" not in override:
        raise ValueError(f"Invalid override: {override}")

    key_text, value_text = override.split("=", 1)
    key_text = key_text.strip()
    if not key_text:
        raise ValueError(f"Invalid override: {override}")

    path = key_text.split(".")
    if any(part == "" for part in path):
        raise ValueError(f"Invalid override: {override}")

    value_text = value_text.strip()
    lowered = value_text.lower()
    if lowered == "true":
        value: object = True
    elif lowered == "false":
        value = False
    else:
        try:
            value = ast.literal_eval(value_text)
        except (ValueError, SyntaxError):
            value = value_text
    return path, value


def set_by_path(cfg: dict, path: list[str], value: object) -> None:
    current = cfg
    for key in path[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[path[-1]] = value


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    if not overrides:
        return cfg
    for override in overrides:
        path, value = parse_override(override)
        set_by_path(cfg, path, value)
    return cfg


class Train(BaseModel):
    epochs: int


class Config(BaseSettings):
    name: str
    debug: bool = False
    device: str
    train: Train

    model_config = SettingsConfigDict(env_prefix="SLDM_", env_nested_delimiter="_")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            env_settings,
            init_settings,
            dotenv_settings,
            file_secret_settings,
        )


def _select_config_fields(data: dict) -> dict:
    selected: dict = {}
    for key in Config.model_fields:
        if key not in data:
            continue
        if key == "train" and isinstance(data[key], dict):
            train_fields = Train.model_fields
            selected[key] = {
                train_key: train_value
                for train_key, train_value in data[key].items()
                if train_key in train_fields
            }
        else:
            selected[key] = data[key]
    return selected


def _has_required_fields(data: dict) -> bool:
    for key, field in Config.model_fields.items():
        if not field.is_required():
            continue
        if key not in data:
            return False
        if key == "train":
            train_data = data.get(key)
            if not isinstance(train_data, dict):
                return False
            for train_key, train_field in Train.model_fields.items():
                if train_field.is_required() and train_key not in train_data:
                    return False
    return True


class _ConfigProxy:
    def __init__(self) -> None:
        self._config = None

    def _load_config(self, path: str | Path, overrides: list[str] | None = None) -> dict:
        data = load_toml(str(path))
        apply_overrides(data, overrides)
        data.setdefault("_meta", {})
        if not isinstance(data["_meta"], dict):
            data["_meta"] = {}
        data["_meta"]["config_path"] = str(path)
        data["_meta"]["overrides"] = list(overrides) if overrides else []
        config_data = _select_config_fields(data)
        if _has_required_fields(config_data):
            self._config = Config(**config_data)
        else:
            self._config = None
        return data

    def __getattr__(self, item: str) -> Any:
        if self.__dict__.get("_config") is None:
            raise RuntimeError(
                "Config has not been loaded yet. "
                "Call core.config.load_config(path) in run.py before using it."
            )
        return getattr(self._config, item)


_config_proxy = _ConfigProxy()


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    return _config_proxy._load_config(path, overrides)


if TYPE_CHECKING:
    config: Config
else:
    config = _config_proxy
