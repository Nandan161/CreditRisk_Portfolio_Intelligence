from pathlib import Path

import pandas as pd
import pytest

from src.ifrs9_ecl import load_config
from src.basel_irb import calculate_basel_capital, validate_basel_monotonicity
from src.pipeline import run_pipeline


def test_basel_formula_fields_and_monotonic():
    config=load_config()
    df=pd.DataFrame({"ttc_pd":[0.001,0.01,0.05,0.10],"ead":[100000.0]*4,"credit_grade":["A","B","C","D"]})
    out=calculate_basel_capital(df,config)
    assert list(out[["ttc_pd_after_floor","downturn_lgd_after_floor","expected_loss","capital_requirement","rwa"]])
    assert validate_basel_monotonicity(config)
    assert (out[["expected_loss","capital_requirement","rwa"]]>=0).all().all()


def test_basel_rejects_bad_r():
    config=load_config()
    config["basel"]["r"]=1.2
    with pytest.raises(ValueError, match="R"):
        calculate_basel_capital(pd.DataFrame({"ttc_pd":[0.01],"ead":[100]}),config)


def test_end_to_end_pipeline(tmp_path):
    # Copy config to temp workspace and run against repository-relative data outputs.
    import shutil
    shutil.copy(Path("config.yaml"), tmp_path/"config.yaml")
    (tmp_path/"outputs").mkdir()
    metadata=run_pipeline(tmp_path)
    assert metadata["n_loans"]==10000
    required=["loan_ecl.csv","ecl_summary.csv","basel_capital.csv","monitoring.csv","calibration.csv","monitoring_report.html","pipeline_metadata.json"]
    for name in required:
        p=tmp_path/"outputs"/name
        assert p.exists() and p.stat().st_size>0
