"""Load config.yaml: the single place for dates, paths and settings."""
import yaml


def load_config(path: str = "config.yaml") -> dict:
    """Return config.yaml as a dict."""
    with open(path) as f:
        return yaml.safe_load(f)
