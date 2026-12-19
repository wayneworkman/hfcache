"""Resolve the HuggingFace hub cache location.

Mirrors huggingface_hub's own precedence exactly, so what hfcache reports
is always where the ecosystem (transformers, vllm, the hf CLI) will look:

    HF_HUB_CACHE > HUGGINGFACE_HUB_CACHE (deprecated) > $HF_HOME/hub
    > $XDG_CACHE_HOME/huggingface/hub > ~/.cache/huggingface/hub
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CACHE = Path.home() / ".cache" / "huggingface" / "hub"

DEPRECATED_SOURCES = {"HUGGINGFACE_HUB_CACHE": "HF_HUB_CACHE"}


def _expand(raw: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(raw)))


def resolve_cache() -> "tuple[Path, str | None]":
    """Return (cache_path, source), where source names the env var that won.

    source is None when nothing is configured and the built-in default applies.
    """
    if os.environ.get("HF_HUB_CACHE"):
        return _expand(os.environ["HF_HUB_CACHE"]), "HF_HUB_CACHE"
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return (
            _expand(os.environ["HUGGINGFACE_HUB_CACHE"]),
            "HUGGINGFACE_HUB_CACHE",
        )
    if os.environ.get("HF_HOME"):
        return _expand(os.environ["HF_HOME"]) / "hub", "HF_HOME"
    if os.environ.get("XDG_CACHE_HOME"):
        return (
            _expand(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "hub",
            "XDG_CACHE_HOME",
        )
    return DEFAULT_CACHE, None


def config_warnings(path: Path, source: "str | None") -> "list[str]":
    """Warnings about how the cache location was (or wasn't) configured."""
    warnings = []
    if source is None:
        warnings.append(
            "no HuggingFace cache location is configured; using the default "
            f"({DEFAULT_CACHE}). Set HF_HUB_CACHE (hub cache only) or HF_HOME "
            "(cache, token, and everything else) to control where downloads go."
        )
    elif source in DEPRECATED_SOURCES:
        warnings.append(
            f"{source} is deprecated; use {DEPRECATED_SOURCES[source]} instead."
        )
    if not path.is_absolute():
        warnings.append(
            f"the configured cache path ({path}) is relative; snapshot paths "
            "printed by hfcache will only be valid from this directory."
        )
    return warnings
