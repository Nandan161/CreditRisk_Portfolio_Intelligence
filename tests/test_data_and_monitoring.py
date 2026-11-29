import pandas as pd
import pytest

from src.data_generator import generate_mortgages, generate_drifted_snapshot, validate_mortgages
from src.monitoring_drift import psi_status, roc_auc_gini, brier_score, grade_calibration


def test_synthetic_reproducible_and_drifted():
    a=generate_mortgages(1000,42)
    b=generate_mortgages(1000,42)
    pd.testing.assert_frame_equal(a,b)
    drift=generate_drifted_snapshot(a,43)
    assert drift["ltv"].mean() > a["ltv"].mean()
    assert drift["ead"].mean() > a["ead"].mean()
    assert drift["pit_pd"].mean() > a["pit_pd"].mean()


def test_drift_has_monitoring_signal():
    a=generate_mortgages(10000,42)
    d=generate_drifted_snapshot(a,43)
    # Feature shifts are demonstrably outside baseline means; no result hard-coding.
    assert abs(d["ltv"].mean()-a["ltv"].mean()) > 2


def test_psi_threshold_boundaries():
    assert psi_status(0.09)=="Green"
    assert psi_status(0.10)=="Amber"
    assert psi_status(0.25)=="Amber"
    assert psi_status(0.251)=="Red"


def test_auc_gini_and_brier():
    auc,gini=roc_auc_gini([0,0,1,1],[0.1,0.2,0.8,0.9])
    assert auc==1.0 and gini==1.0
    assert brier_score([0,1],[0.1,0.8])==pytest.approx(((0.1-0)**2+(0.8-1)**2)/2)


def test_calibration_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        brier_score([0,1],[0.1,1.2])
