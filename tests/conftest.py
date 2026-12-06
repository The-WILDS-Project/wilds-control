import ipaddress
import os
import socket

import pytest

_LOOPBACK_NAMES = {"localhost", "localhost.localdomain", "testserver"}


_OWN_NAMES = {socket.gethostname().lower()}  # this machine, e.g. provenance asks for its own name


def _is_loopback(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode(errors="replace")
    if str(host).lower() in _LOOPBACK_NAMES | _OWN_NAMES:
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def no_outside_network(monkeypatch):
    """Tests must never reach LDT's broker, the instrument's hardware or the internet, on a
    developer's machine on the VPN or anywhere else. Connecting to, or resolving, anything but
    this machine is refused, and the test that tried fails at teardown even if the code under test
    swallowed the error. A test that needs a connection fakes it."""
    attempts: list[str] = []

    def refuse(what):
        attempts.append(what)
        raise OSError(f"tests may not reach outside this machine: {what}")

    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address[0]):
            refuse(f"connect {address[0]}:{address[1]}")
        return real_connect(self, address)

    def connect_ex(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address[0]):
            refuse(f"connect {address[0]}:{address[1]}")
        return real_connect_ex(self, address)

    real_getaddrinfo, real_gethostbyname = socket.getaddrinfo, socket.gethostbyname

    def getaddrinfo(host, *args, **kwargs):
        if host is not None and not _is_loopback(host):
            refuse(f"look up {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    def gethostbyname(host):
        if not _is_loopback(host):
            refuse(f"look up {host}")
        return real_gethostbyname(host)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
    yield attempts
    assert not attempts, f"the test tried to reach outside this machine: {sorted(set(attempts))}"


@pytest.fixture(autouse=True)
def astropy_offline():
    """astropy downloads Earth-orientation (IERS) and leap-second tables when it needs them, and
    refuses to guess when the bundled ones are old. Neither is wanted in a test: no download, no
    age check (the accuracy of the table is not what any test is about)."""
    from astropy.utils import iers

    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        yield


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


class FakeLdtBroker:
    """Stands in for ``wilds.bridge.broker.LDTBroker`` in every test: ``ldt-production`` builds the
    LDT cover, which connects to ``[broker] host`` (the real broker, ``joe``) when the system starts
    up, and a test run on the VPN must never get there. Nothing is connected or sent; ``sent``
    records what would have been."""

    instances: list[FakeLdtBroker] = []

    def __init__(self, config=None):
        self.config, self.sent, self.callbacks = config, [], {}
        FakeLdtBroker.instances.append(self)

    def add_callback(self, topic, callback):
        self.callbacks[topic] = callback

    async def start(self):
        pass

    async def stop(self):
        pass

    async def send_stage_command(self, xml):
        self.sent.append(xml)


@pytest.fixture(autouse=True)
def fake_ldt_broker(monkeypatch):
    """No test connects to LDT: see :class:`FakeLdtBroker`."""
    from wilds.bridge import broker

    FakeLdtBroker.instances.clear()
    monkeypatch.setattr(broker, "LDTBroker", FakeLdtBroker)
    yield FakeLdtBroker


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
