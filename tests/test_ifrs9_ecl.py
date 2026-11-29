import pandas as pd
import pytest

from src.ifrs9_ecl import load_config, assign_stage, calculate_loan_ecl


def sample_loans():
    return pd.DataFrame([
        {"loan_id":1,"origination_pd":0.01,"pit_pd":0.01,"ltv":70,"ead":100000,"property_value":140000,"dpd":0,"remaining_term":5,"eir":0.04,"credit_grade":"A"},
        {"loan_id":2,"origination_pd":0.01,"pit_pd":0.01,"ltv":70,"ead":100000,"property_value":140000,"dpd":30,"remaining_term":5,"eir":0.04,"credit_grade":"B"},
        {"loan_id":3,"origination_pd":0.005,"pit_pd":0.02,"ltv":70,"ead":100000,"property_value":140000,"dpd":0,"remaining_term":5,"eir":0.04,"credit_grade":"B"},
        {"loan_id":4,"origination_pd":0.01,"pit_pd":0.025,"ltv":70,"ead":100000,"property_value":140000,"dpd":0,"remaining_term":5,"eir":0.04,"credit_grade":"C"},
        {"loan_id":5,"origination_pd":0.01,"pit_pd":0.01,"ltv":70,"ead":100000,"property_value":140000,"dpd":90,"remaining_term":5,"eir":0.04,"credit_grade":"D"},
    ])


def test_staging_every_trigger_and_precedence():
    config=load_config()
    df=sample_loans()
    stages=assign_stage(df,config)
    assert stages.tolist()==[1,2,2,2,3]


def test_stage2_lifetime_horizon_differs_from_stage1():
    config=load_config()
    df=sample_loans().iloc[:2].copy()
    df["remaining_term"]=[5,5]
    out=calculate_loan_ecl(df,config)
    assert out.loc[0,"ecl_base"] > 0
    assert out.loc[1,"ecl_base"] > out.loc[0,"ecl_base"]


def test_downside_worse_macro_does_not_reduce_ecl():
    config=load_config()
    df=sample_loans()
    out=calculate_loan_ecl(df,config)
    assert (out["ecl_downside"] >= out["ecl_base"] - 1e-9).all()


def test_weights_must_sum_to_one():
    config=load_config()
    config["scenarios"]["weights"]={"Base":0.2,"Upside":0.2,"Downside":0.2}
    with pytest.raises(ValueError, match="sum"):
        calculate_loan_ecl(sample_loans(),config)


def test_output_finite_and_nonnegative():
    out=calculate_loan_ecl(sample_loans(),load_config())
    cols=[c for c in out if c.startswith("ecl_") or c=="weighted_ecl"]
    assert out[cols].notna().all().all()
    assert (out[cols]>=0).all().all()
