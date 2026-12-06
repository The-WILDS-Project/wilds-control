"""Focus: the calibration of the autofocus (plan §3.4). The focus component itself (the AOS
commands, the scan, the fit) is not built yet; this holds the calibration model it will use.

The offset between LDT's focus and WILDS's best focus is measured at commissioning, **once per
ADC state**: the ADC shifts the focal plane (optical PDR: about 310 µm of secondary piston
between the two states; the sign and the mapping to the AOS offset are to be confirmed).
Whether the ADC is in the instrument is the live ``adc.conf.installed``.
"""

from ..conf import ConfHandle, ConfModel, confs, setting

COMPONENT = "focus"

# Generous bounds on an offset in metres: the AOS example is 3.1 mm, the ADC shift 0.31 mm.
_LIMIT_M = 0.05


class FocusCal(ConfModel):
    """The calibration values (``focus.cal``): whoever holds control may change them. ``None``
    until measured; the one in force is chosen by :meth:`offset_for`."""

    offset_adc_m: float | None = setting(
        None,
        unit="m",
        label="Focus offset, ADC installed",
        help="WILDS's best focus relative to LDT's, as an AOS focus offset, measured with the "
        "ADC in the instrument",
        ge=-_LIMIT_M,
        le=_LIMIT_M,
    )
    offset_no_adc_m: float | None = setting(
        None,
        unit="m",
        label="Focus offset, ADC not installed",
        help="The same, measured with the ADC out of the instrument",
        ge=-_LIMIT_M,
        le=_LIMIT_M,
    )

    def offset_for(self, adc_installed: bool) -> float | None:
        """The offset for the ADC state, or ``None`` if it has not been measured: the caller
        scans wide and offers to save the result, it does not borrow the other state's value."""
        return self.offset_adc_m if adc_installed else self.offset_no_adc_m


def make_cal_handle() -> ConfHandle[FocusCal]:
    """A handle for ``focus.cal`` on the settings store."""
    return ConfHandle(COMPONENT, "cal", FocusCal)


_cal: ConfHandle[FocusCal] | None = None


def get_focus_cal() -> ConfHandle[FocusCal]:
    """The one ``focus.cal`` handle, made on first use (the app does so at startup) and
    registered for the ``/config/focus/cal`` endpoints. The focus component will own it."""
    global _cal
    if _cal is None:
        _cal = make_cal_handle()
        confs.add(_cal)
    return _cal


def reset() -> None:
    """Forget the handle (for tests)."""
    global _cal
    _cal = None


__all__ = ["COMPONENT", "FocusCal", "get_focus_cal", "make_cal_handle", "reset"]
