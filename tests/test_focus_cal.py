import pytest
from pydantic import ValidationError

from wilds.control.conf import ConfHandle, confs
from wilds.control.focus import COMPONENT, FocusCal, get_focus_cal, make_cal_handle
from wilds.control.jobs import StartedBy
from wilds.control.settings_store import SettingsStore

ARIE = StartedBy(name="Arie", code="K7-42")


@pytest.fixture
def cal(tmp_path):
    return ConfHandle(COMPONENT, "cal", FocusCal, SettingsStore(tmp_path / "focus.db"))


def test_nothing_is_measured_by_default():
    c = FocusCal()
    assert c.offset_adc_m is None and c.offset_no_adc_m is None


def test_the_offset_follows_the_adc_state():
    c = FocusCal(offset_adc_m=3.1e-3, offset_no_adc_m=2.8e-3)
    assert c.offset_for(True) == 3.1e-3
    assert c.offset_for(False) == 2.8e-3


def test_a_state_not_measured_is_none_not_the_other_states_value():
    only_adc = FocusCal(offset_adc_m=3.1e-3)
    assert only_adc.offset_for(False) is None
    only_bare = FocusCal(offset_no_adc_m=2.8e-3)
    assert only_bare.offset_for(True) is None


def test_zero_is_a_measured_value():
    assert FocusCal(offset_adc_m=0.0).offset_for(True) == 0.0


def test_an_offset_outside_the_bounds_is_rejected():
    for field in ("offset_adc_m", "offset_no_adc_m"):
        with pytest.raises(ValidationError):
            FocusCal(**{field: 0.06})
        with pytest.raises(ValidationError):
            FocusCal(**{field: -0.06})


def test_the_model_is_frozen_and_ignores_unknown_keys():
    with pytest.raises(ValidationError):
        FocusCal().offset_adc_m = 1e-3
    assert FocusCal.model_validate({"offset_adc_m": 1e-3, "retired": 1}).offset_adc_m == 1e-3


def test_fields_describe_themselves_for_the_gui_form():
    props = FocusCal.model_json_schema()["properties"]
    for name in ("offset_adc_m", "offset_no_adc_m"):
        assert props[name]["unit"] == "m" and props[name]["title"]


def test_require_refuses_an_unmeasured_state_with_not_calibrated(cal):
    from wilds.control.errors import ApiError

    with pytest.raises(ApiError) as e:
        cal.require("offset_adc_m")
    assert e.value.status == 409 and e.value.body.code == "not_calibrated"


def test_saving_one_state_leaves_the_other_and_records_who(cal):
    cal.patch({"offset_adc_m": 3.1e-3}, who=ARIE, reason="commissioning, ADC in")
    cal.patch({"offset_no_adc_m": 2.8e-3}, who=ARIE, reason="commissioning, ADC out")
    now = cal.current
    assert now.offset_for(True) == 3.1e-3 and now.offset_for(False) == 2.8e-3
    assert cal.version == 2
    first, second = reversed(cal.history())
    assert "offset_adc_m" in first.changed  # the first version is measured against nothing
    assert second.changed == ["offset_no_adc_m"]
    assert second.who == "Arie" and second.reason == "commissioning, ADC out"


def test_the_handle_is_registered_under_focus_cal():
    h = make_cal_handle()
    assert h.component == "focus" and h.slice == "cal" and h.section == "focus.cal"


def test_a_procedure_keeps_its_offset_when_the_adc_flag_changes_mid_scan(cal):
    cal.patch({"offset_adc_m": 3.1e-3, "offset_no_adc_m": 2.8e-3}, who=ARIE)
    snap = cal.snapshot()
    chosen = snap.offset_for(True)
    cal.patch({"offset_adc_m": 9e-3}, who=ARIE, reason="re-measured")
    assert snap.offset_for(True) == chosen == 3.1e-3
    assert cal.current.offset_for(True) == 9e-3


def test_get_focus_cal_is_one_handle_registered_for_the_config_endpoints():
    h = get_focus_cal()
    assert get_focus_cal() is h
    assert confs.get("focus", "cal") is h
