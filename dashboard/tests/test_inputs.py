"""Reader, anonymisation and layout tests. No weights or MIMIC data needed.
    cd dashboard && python -m unittest discover -s tests"""
import io
import os
import unittest
import zipfile
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from caired_dash import ecg_input as ei  # noqa: E402

FS = 500
T = np.arange(12 * FS) / FS
SIG = 0.8 * np.exp(-((T % 0.8) - 0.4) ** 2 / 0.0002)            # spiky 75 per minute signal, mV


def csv_bytes(cols, header=True, sep=",", decimal=".", scale=1.0):
    names = list(cols)
    rows = [sep.join(names)] if header else []
    for i in range(len(SIG)):
        rows.append(sep.join(f"{cols[n][i] * scale:.4f}".replace(".", decimal) for n in names))
    return ("\n".join(rows) + "\n").encode()


class Readers(unittest.TestCase):
    def test_lead_aliases(self):
        for raw, want in [("I", "I"), ("lead_I", "I"), ("Lead I", "I"), ("I (mV)", "I"), ("DII", "II"), ("MLI", "I"),
                          ("AVL", "aVL"), ("avf", "aVF"), ("v1", "V1"), ("V6 [uV]", "V6")]:
            self.assertEqual(ei._lead_name(raw), want, raw)

    def test_csv_semicolon_decimal_comma(self):
        e = ei.read_upload({"a.csv": csv_bytes({"I": SIG, "II": SIG}, sep=";", decimal=",")}, fs=FS)
        self.assertEqual(e.leads, ["I", "II"])
        self.assertAlmostEqual(float(e.signal[:, 0].max()), 0.8, places=3)

    def test_csv_time_column_ms(self):
        e = ei.read_upload({"a.csv": csv_bytes({"time_ms": T * 1000, "I": SIG})})
        self.assertAlmostEqual(e.fs, FS, places=3)

    def test_headerless_multicolumn_refused(self):
        with self.assertRaises(ei.InputError):
            ei.read_upload({"a.csv": csv_bytes({"a": SIG, "b": SIG}, header=False)}, fs=FS)

    def test_headerless_single_column_is_lead_i(self):
        e = ei.read_upload({"a.csv": csv_bytes({"x": SIG}, header=False)}, fs=FS)
        self.assertEqual(e.leads, ["I"])

    def test_free_text_columns_not_echoed(self):
        e = ei.read_upload({"a.csv": csv_bytes({"I": SIG, "Patient John Smith DOB 1960": SIG})}, fs=FS)
        self.assertNotIn("John", " ".join(e.removed))

    def test_bad_fs_and_units(self):
        for fs in (0.5, -500, float("nan"), 1e9):
            with self.assertRaises(ei.InputError):
                ei.read_upload({"a.csv": csv_bytes({"I": SIG})}, fs=fs)
        with self.assertRaises(ei.InputError):
            ei.read_upload({"a.csv": csv_bytes({"I": SIG})}, fs=FS, units="furlongs")

    def test_apple_export_anonymised(self):
        head = ["Name,Test Person", "Date of Birth,1961-03-14", "Recorded Date,2026-11-20 09:12:40 +0000",
                "Sample Rate,512 hertz", "", "Lead,Lead I", "Unit,μV", ""]   # Greek mu
        vals = [f"{v * 1000:.3f}" for v in np.resize(SIG, 512 * 12)]
        e = ei.read_upload({"x.csv": "\n".join(head + vals).encode()})
        self.assertEqual((e.fs, e.age), (512.0, 65))
        self.assertLess(float(np.abs(e.signal).max()), 2.0)               # read as microvolts
        text = repr(e.__dict__)
        self.assertNotIn("Test Person", text)
        self.assertNotIn("1961", text)

    def test_zip_member_limits(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for k in range(ei.MAX_FILES + 1):
                z.writestr(f"f{k}.txt", "1")
        with self.assertRaises(ei.InputError):
            ei.read_upload({"a.zip": buf.getvalue()})

    def test_short_recording(self):
        with self.assertRaises(ei.InputError):
            e = ei.read_upload({"a.csv": csv_bytes({"I": SIG})[:20000]}, fs=FS)
            ei.windows(e)

    def test_age_validation(self):
        with self.assertRaises(ei.InputError):
            ei.read_upload({"a.csv": csv_bytes({"I": SIG})}, fs=FS, age="150")


PARAMS = Path(__file__).resolve().parents[1] / "params/caired_params.json"


@unittest.skipUnless(PARAMS.exists(), "needs params/caired_params.json, which comes with the model weights")
class Layout(unittest.TestCase):
    def test_long_flag_list_paginates(self):
        from caired_dash import report
        x = np.tile(SIG[:2500, None], (1, 12)).astype(np.float32)
        r = {"probability": 0.3, "threshold": 0.228, "positive": True, "fold_positive": 3,
             "rec_per_fold": [0.2, 0.25, 0.3, 0.35, 0.4], "gradcam": np.linspace(0, 1, 2500), "regions": None}
        res = {"id": "TEST", "created": "today", "source": "CSV", "leads": ei.LEADS, "fs": 500.0, "duration": 12.0,
               "window_start": 2.0, "age": 60, "sex": "F", "removed": ["file name"] * 3, "notes": ["note " * 40] * 6,
               "quality": {"beats": 12, "heart_rate": 75, "qrs_pp_mv": 0.8, "negative_qrs": False, "snr_db": 5.0},
               "device_like": False, "lead1": x[:, 0], "x12": x, "primary": "12lead", "other_windows": [0.3] * 5,
               "results": {"12lead": dict(r), "lead1": dict(r)},
               "flags": [("caution", f"Flag {k}", "Long explanation. " * 30) for k in range(10)]}
        pdf = report.build_pdf(res)
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertNotIn(b"TEST person", pdf)


if __name__ == "__main__":
    unittest.main()
