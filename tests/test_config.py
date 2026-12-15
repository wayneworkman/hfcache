from pathlib import Path

from hfcache.config import DEFAULT_CACHE, config_warnings, resolve_cache


def test_hf_hub_cache_wins_over_everything(monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", "/fast/model_cache")
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", "/old")
    monkeypatch.setenv("HF_HOME", "/hfhome")
    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    assert resolve_cache() == (Path("/fast/model_cache"), "HF_HUB_CACHE")


def test_deprecated_huggingface_hub_cache(monkeypatch):
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", "/old")
    monkeypatch.setenv("HF_HOME", "/hfhome")
    assert resolve_cache() == (Path("/old"), "HUGGINGFACE_HUB_CACHE")


def test_hf_home_appends_hub(monkeypatch):
    monkeypatch.setenv("HF_HOME", "/hfhome")
    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    assert resolve_cache() == (Path("/hfhome/hub"), "HF_HOME")


def test_xdg_cache_home(monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    assert resolve_cache() == (
        Path("/xdg/huggingface/hub"),
        "XDG_CACHE_HOME",
    )


def test_default_when_nothing_configured():
    assert resolve_cache() == (DEFAULT_CACHE, None)


def test_tilde_is_expanded(monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", "~/mycache")
    path, source = resolve_cache()
    assert path == Path.home() / "mycache"
    assert source == "HF_HUB_CACHE"


def test_env_vars_are_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", "$SCRATCH_ROOT/hf_cache")
    path, source = resolve_cache()
    assert path == tmp_path / "hf_cache"
    assert source == "HF_HUB_CACHE"


def test_empty_var_treated_as_unset(monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", "")
    assert resolve_cache() == (DEFAULT_CACHE, None)


def test_warning_when_unconfigured():
    warnings = config_warnings(DEFAULT_CACHE, None)
    assert len(warnings) == 1
    assert "default" in warnings[0]
    assert "HF_HUB_CACHE" in warnings[0]


def test_warning_for_deprecated_source(tmp_path):
    warnings = config_warnings(tmp_path / "old", "HUGGINGFACE_HUB_CACHE")
    assert len(warnings) == 1
    assert "deprecated" in warnings[0]
    assert "HF_HUB_CACHE" in warnings[0]


def test_no_warning_for_explicit_config(tmp_path):
    assert config_warnings(tmp_path / "fast", "HF_HUB_CACHE") == []
    assert config_warnings(tmp_path / "hfhome" / "hub", "HF_HOME") == []
    assert (
        config_warnings(
            tmp_path / "xdg" / "huggingface" / "hub", "XDG_CACHE_HOME"
        )
        == []
    )


def test_warning_for_relative_cache_path():
    warnings = config_warnings(Path("relative/cache"), "HF_HUB_CACHE")
    assert len(warnings) == 1
    assert "relative" in warnings[0]


def test_relative_warning_stacks_with_deprecated():
    warnings = config_warnings(Path("relative/cache"), "HUGGINGFACE_HUB_CACHE")
    assert len(warnings) == 2
    assert "deprecated" in warnings[0]
    assert "relative" in warnings[1]
