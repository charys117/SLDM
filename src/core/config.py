from pathlib import Path
import tomllib
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    PydanticBaseSettingsSource,
)
from pydantic import BaseModel
from typing import TYPE_CHECKING, Any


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


class _ConfigProxy:
    def __init__(self) -> None:
        self._config = None

    def _load_config(self, path: str | Path) -> None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")

        with path.open("rb") as f:
            data = tomllib.load(f)

        self._config = Config(**data)

    def __getattr__(self, item: str) -> Any:
        if self.__dict__.get("_config") is None:
            raise RuntimeError(
                "Config has not been loaded yet. "
                "Call core.config.load_config(path) in run.py before using it."
            )
        return getattr(self._config, item)


_config_proxy = _ConfigProxy()


def load_config(path: str | Path) -> None:
    _config_proxy._load_config(path)


if TYPE_CHECKING:
    config: Config
else:
    config = _config_proxy
