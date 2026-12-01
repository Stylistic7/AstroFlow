"""`read_stacking_report` reads a master's header into the report the stack
page shows, the dust record's cards included."""
import numpy as np
from astropy.io import fits

from stacks.stacking_report import read_stacking_report


def test_the_report_carries_the_dust_record(tmp_path):
    p = tmp_path / "master.fits"
    fits.writeto(p, np.zeros((2, 3), np.float32),
                 fits.Header({"NCOMBINE": 4, "EXPTIME": 300.0, "DUSTMDLS": 1, "DUSTRUNS": "3/4"}))
    report = read_stacking_report(p)
    assert report.dust_models == 1 and report.dust_runs == "3/4"
    assert report.to_json()["dust_runs"] == "3/4" and report.total_integration_seconds == 1200.0


def test_a_master_from_before_the_record_reports_none(tmp_path):
    p = tmp_path / "master.fits"
    fits.writeto(p, np.zeros((2, 3), np.float32), fits.Header({"NCOMBINE": 4}))
    report = read_stacking_report(p)
    assert report.dust_models is None and report.dust_runs is None
