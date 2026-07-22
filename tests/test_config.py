from pathlib import Path

from core.config import HydraConfig


def test_config_uses_repository_relative_paths():
    cfg = HydraConfig.from_yaml("configs/default.yaml")
    root = Path.cwd().resolve()
    assert Path(cfg.paths["base_dir"]) == root
    assert Path(cfg.paths["raw_data"]) == root / "data" / "raw"
    assert Path(cfg.paths["artifacts"]) == root / "artifacts"
