import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def resolve_config_relative_path(path: str | Path, config_path: str | Path) -> Path:
    """Resolve a path written in the model config.

    Absolute paths are returned unchanged when they exist. A relative path is
    taken next to the model config file when that location exists, otherwise
    from the working directory. Raises FileNotFoundError if neither exists.
    """
    path = Path(path)
    if path.is_absolute():
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")
        return path
    beside_config = Path(config_path).parent / path
    if beside_config.exists():
        return beside_config
    from_cwd = Path.cwd() / path
    if from_cwd.exists():
        return from_cwd
    raise FileNotFoundError(
        f"Path not found: {path}. "
        f"Looked next to the model config ({beside_config}) "
        f"and in the working directory ({from_cwd})."
    )


def load_config(runtime_config_path: str | Path) -> DictConfig:
    """Merge model config, runtime config, then command-line overrides.

    ``model_root`` and ``model_config`` are read from the runtime config
    (CLI overrides apply) and point at the model config file.
    """
    cli_cfg = OmegaConf.from_cli(sys.argv[1:])
    runtime_cfg = OmegaConf.merge(OmegaConf.load(runtime_config_path), cli_cfg)
    model_config_path = Path(runtime_cfg.model_root) / runtime_cfg.model_config
    cfg = OmegaConf.merge(
        OmegaConf.load(model_config_path),
        OmegaConf.load(runtime_config_path),
        cli_cfg,
    )
    cfg.config_path = str(model_config_path.resolve())
    return cfg
