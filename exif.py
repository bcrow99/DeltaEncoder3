"""
exif.py version 1.0 -- Exif.java for Python.

What a raw file says about how the shot was taken (its EXIF tags): the ISO,
the exposure time, the f-number and the focal length. arw_reader.py reads
it; arw_demosaic.py writes it into the PNG's text entries (put_text), where
generic_writer.py finds the ISO for its smoothing levels
(smooth_mapper.levels_for) and the f-number and focal length tell a phone's
cameras apart. The entries are Exif.java's, character for character.
"""

from decimal import Decimal, ROUND_HALF_UP


class Exif:
    """
      iso              the ISO (EXIF PhotographicSensitivity), 0 if unknown
      exposure_time    (numerator, denominator) seconds, or None
      f_number         the f-number, 0 if unknown
      focal_length     the lens's focal length, mm, 0 if unknown
      focal_length_35  the focal length in 35 mm film terms, mm, 0 if unknown
    """

    def __init__(self, iso=0, exposure_time=None, f_number=0.0, focal_length=0.0, focal_length_35=0):
        self.iso = max(0, int(iso))
        ok = exposure_time is not None and len(exposure_time) == 2 and exposure_time[0] > 0 and exposure_time[1] > 0
        self.exposure_time = tuple(exposure_time) if ok else None
        self.f_number = f_number if 0 < f_number < 1000 else 0.0
        self.focal_length = focal_length if 0 < focal_length < 100000 else 0.0
        self.focal_length_35 = max(0, int(focal_length_35))

    def put_text(self, text):
        """Puts what's known into a PNG's text entries (a dict, in order):
        "ISO", "Exposure time", "F-number", "Focal length", "Focal length (35 mm film)"."""
        if self.iso > 0:
            text["ISO"] = str(self.iso)
        if self.exposure_time is not None:
            n, d = self.exposure_time
            text["Exposure time"] = ("1/%d s" % ((d + n // 2) // n)) if n < d else decimal(n / d) + " s"
        if self.f_number > 0:
            text["F-number"] = decimal(self.f_number)
        if self.focal_length > 0:
            text["Focal length"] = decimal(self.focal_length) + " mm"
        if self.focal_length_35 > 0:
            text["Focal length (35 mm film)"] = "%d mm" % self.focal_length_35


NONE = Exif()


def decimal(v):
    """A number to 6 decimals at most, without trailing zeros, as Java's
    String.format("%.6f") then trimmed (its shortest digits, rounded half up)."""
    s = str(Decimal(repr(float(v))).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))
    s = s.rstrip("0")
    return s[:-1] if s.endswith(".") else s


def iso_of(text):
    """The ISO a PNG's text entries give, 0 if none."""
    try:
        return int(text.get("ISO", "0").strip())
    except ValueError:
        return 0


def f_number_of(text):
    """The f-number a PNG's text entries give, 0 if none."""
    try:
        return float(text.get("F-number", "0").strip())
    except ValueError:
        return 0.0
