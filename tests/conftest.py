import os

import pytest


@pytest.fixture(autouse=True)
def wilds_root(tmp_path, monkeypatch):
    """Every test has its own WILDS_ROOT, and no test touches a real /opt/wilds or data mount."""
    root = tmp_path / "wilds-root"
    root.mkdir()  # the package or an administrator makes the root; the software makes the rest
    monkeypatch.setenv("WILDS_ROOT", str(root))
    monkeypatch.delenv("WILDS_LOIS_DATA_ROOT", raising=False)
    return root


@pytest.fixture(autouse=True)
def config_file(tmp_path, monkeypatch):
    """Every test gets its own (initially absent) config.toml; call the result with TOML text."""
    return _writer(tmp_path / "config.toml", monkeypatch, "WILDS_CONTROL_CONFIG")


@pytest.fixture(autouse=True)
def passphrases_file(tmp_path, monkeypatch):
    """Likewise for passphrases.toml, the file holding the [passphrases] section."""
    return _writer(tmp_path / "passphrases.toml", monkeypatch, "WILDS_CONTROL_PASSPHRASES")


@pytest.fixture(autouse=True)
def fresh_filing(tmp_path, monkeypatch):
    """Each test stages under its own folders and never touches a real share."""
    from wilds.control import config, filing

    filing.reset()
    config_filing = config.Filing(
        staging_root=tmp_path / "staging", share_root=tmp_path / "share", sweep_interval_s=0.05
    )
    monkeypatch.setattr(filing, "_default_config", lambda: config_filing)
    yield
    filing.reset()


@pytest.fixture(autouse=True)
def fresh_settings_store(tmp_path, monkeypatch):
    """Each test has its own settings database."""
    from wilds.control import config, settings_store
    from wilds.control.conf import confs

    settings_store.reset()
    confs.clear()
    cfg = config.Store(path=tmp_path / "state" / "settings.db")
    monkeypatch.setattr(settings_store, "_default_path", lambda: cfg.path)
    yield
    settings_store.reset()
    confs.clear()


@pytest.fixture(autouse=True)
def fresh_guide_camera():
    """Each test builds its own guide camera, from its own config."""
    from wilds.control import guide_camera

    guide_camera.reset()
    yield
    guide_camera.reset()


@pytest.fixture(autouse=True)
def fresh_shutter():
    """Each test builds its own shutter."""
    from wilds.control import shutter

    shutter.reset()
    yield
    shutter.reset()


@pytest.fixture(autouse=True)
def fresh_slit():
    """Each test builds its own slit stage."""
    from wilds.control import slit

    slit.reset()
    yield
    slit.reset()


@pytest.fixture(autouse=True)
def fresh_adc():
    """Each test builds its own ADC, with the site's weather."""
    from wilds.control import adc, weather

    adc.reset()
    weather.reset()
    yield
    adc.reset()
    weather.reset()


@pytest.fixture(autouse=True)
def fresh_focus():
    """Each test builds its own focus calibration handle."""
    from wilds.control import focus

    focus.reset()
    yield
    focus.reset()


@pytest.fixture(autouse=True)
def fresh_field_solver():
    """Each test builds its own plate solver."""
    from wilds.control import field_solver, optics_calibration

    field_solver.reset()
    optics_calibration.reset()
    yield
    field_solver.reset()
    optics_calibration.reset()


@pytest.fixture(autouse=True)
def fresh_telescope():
    """Each test builds its own telescope."""
    from wilds.control import telescope

    telescope.reset()
    yield
    telescope.reset()


@pytest.fixture(autouse=True)
def fresh_cover(monkeypatch):
    """Each test builds its own cover, which takes 0.1 s, not 15, to move."""
    import functools

    from wilds.control import cover

    monkeypatch.setattr(
        cover,
        "SimulatedCover",
        functools.partial(cover.SimulatedCover, travel_s=0.1, telemetry_period_s=0.02),
    )
    cover.reset()
    yield
    cover.reset()


@pytest.fixture(autouse=True)
def fresh_system():
    """Each test starts with no components registered for startup and no umbrella running."""
    from wilds.control.lifecycle import system

    system.reset()
    yield
    system.reset()


def _writer(path, monkeypatch, env):
    monkeypatch.setenv(env, str(path))
    version = [0]

    def write(text: str) -> None:
        path.write_text(text)
        version[0] += 1  # distinct mtime even when rewritten within the same clock tick
        os.utime(path, ns=(version[0] * 10**9, version[0] * 10**9))

    return write
