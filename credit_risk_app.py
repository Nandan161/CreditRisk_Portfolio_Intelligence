"""CreditRisk Portfolio Intelligence Streamlit presentation layer."""
from __future__ import annotations

import copy
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import generate_drifted_snapshot, generate_mortgages
from src.ifrs9_ecl import calculate_loan_ecl, load_config
from src.basel_irb import calculate_basel_capital
from src.dashboard_analytics import (build_portfolio_view, calibration_bins, filter_portfolio,
                                     grade_analysis, ltv_band, monitoring_summary,
                                     portfolio_explorer_summary, reconcile_totals,
                                     scenario_summary, scenario_sensitivity, stage_summary)
from src.monitoring_drift import (brier_score, calculate_monitoring, grade_calibration,
                                  roc_auc_gini)
from src.reporting import add_report_metadata, build_excel_workbook

ROOT = Path(__file__).resolve().parent
NAVY, BLUE, LIGHT_BLUE = "#143B65", "#2F75B5", "#DCE8F5"
GREEN, AMBER, RED, GREY = "#2E8B57", "#D97706", "#C0392B", "#667085"

st.set_page_config(page_title="CreditRisk Portfolio Intelligence", page_icon="CRI", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
[data-testid="stAppViewContainer"]{background:#F6F8FB}[data-testid="stHeader"]{background:#F6F8FB}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #E6EAF0}
[data-testid="stMetric"]{background:#fff;border:1px solid #E7ECF2;border-radius:10px;padding:16px 18px}
[data-testid="stMetricLabel"]{color:#667085;font-size:13px}[data-testid="stMetricValue"]{color:#143B65;font-size:24px}
.block-container{padding-top:1.7rem;padding-bottom:2rem;max-width:1500px}h1,h2,h3{color:#143B65}
.risk-card{background:#fff;border:1px solid #E7ECF2;border-radius:10px;padding:14px 16px;margin-bottom:8px}
.small-note{color:#667085;font-size:12px;line-height:1.5}[data-testid="stDataFrame"]{border:1px solid #E7ECF2;border-radius:8px}
</style>""", unsafe_allow_html=True)


def gbp(value: float) -> str:
    return f"£{value:,.0f}"


def pct(value: float) -> str:
    return f"{value:.2%}"


def kpi(label: str, value: str, subtitle: str, color: str = NAVY) -> None:
    st.markdown(f'<div class="risk-card"><div style="color:{GREY};font-size:12px">{label}</div><div style="color:{color};font-size:24px;font-weight:700;margin:3px 0">{value}</div><div class="small-note">{subtitle}</div></div>', unsafe_allow_html=True)


def layout(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    fig.update_layout(title={"text": title} if title else None, height=height,
                      margin=dict(l=20,r=20,t=55 if title else 20,b=20),paper_bgcolor="white",
                      plot_bgcolor="white",font=dict(family="Arial",size=12,color="#344054"),
                      legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1))
    fig.update_xaxes(showgrid=True,gridcolor="#EEF1F5",zeroline=False)
    fig.update_yaxes(showgrid=True,gridcolor="#EEF1F5",zeroline=False)
    return fig


def download_csv(frame: pd.DataFrame, label: str, filename: str) -> None:
    st.download_button(label,frame.to_csv(index=False).encode("utf-8"),filename,"text/csv",use_container_width=True)


@st.cache_data
def load_baseline(seed: int, n: int) -> pd.DataFrame:
    return generate_mortgages(n, seed)


@st.cache_data
def load_drifted(seed: int, n: int) -> pd.DataFrame:
    base = generate_mortgages(n, seed)
    return generate_drifted_snapshot(base, seed + 1)


config = load_config(ROOT / "config.yaml")
baseline = load_baseline(config["seed"], config["n_loans"])
drifted = load_drifted(config["seed"], config["n_loans"])

with st.sidebar:
    st.markdown("### CreditRisk Portfolio Intelligence")
    st.markdown("**Integrated Credit Risk & Financial Intelligence Platform**")
    st.markdown("---")
    st.selectbox("Portfolio", ["Synthetic Residential Mortgage Portfolio"])
    reporting_date = st.date_input("Reporting date", value=pd.Timestamp("2026-11-29"))
    st.markdown("#### Scenario configuration")
    base_w = st.slider("Base weight",0.0,1.0,float(config["scenarios"]["weights"]["Base"]),0.05)
    upside_w = st.slider("Upside weight",0.0,1.0,float(config["scenarios"]["weights"]["Upside"]),0.05)
    downside_w = st.slider("Downside weight",0.0,1.0,float(config["scenarios"]["weights"]["Downside"]),0.05)
    weight_total = base_w + upside_w + downside_w
    if abs(weight_total - 1.0) > 1e-9:
        st.error(f"Scenario weights must sum to 100%. Current: {weight_total:.2%}")
        st.stop()
    unemployment = st.slider("Downside unemployment delta (pp)",-2.0,6.0,float(config["scenarios"]["Downside"]["unemployment_delta_pp"]),0.25)
    hpi = st.slider("Downside HPI delta (%)",-20.0,10.0,float(config["scenarios"]["Downside"]["hpi_delta_pct"]),1.0)
    st.markdown("---")
    section = st.radio("Dashboard sections",["Executive Overview","IFRS 9 Staging","Economic Scenario Analysis",
                      "Credit Grade Analysis","Basel IRB Capital","Model Monitoring","Portfolio Explorer","Reports & Downloads"],label_visibility="collapsed")
    st.markdown("<div class='small-note'><b>Educational use only.</b><br>100% synthetic data. Not an approved regulatory model or production banking system.</div>",unsafe_allow_html=True)

scenario_config = copy.deepcopy(config)
scenario_config["scenarios"]["weights"]={"Base":base_w,"Upside":upside_w,"Downside":downside_w}
scenario_config["scenarios"]["Downside"]["unemployment_delta_pp"] = unemployment
scenario_config["scenarios"]["Downside"]["hpi_delta_pct"] = hpi

ifrs9 = calculate_loan_ecl(baseline,scenario_config)
basel = calculate_basel_capital(baseline,config)
portfolio = build_portfolio_view(ifrs9,basel)
stages = stage_summary(ifrs9)
scenarios = scenario_summary(ifrs9)
grades = grade_analysis(ifrs9,basel,config)
reconcile = reconcile_totals(ifrs9,basel,grades)

st.markdown("# CreditRisk Portfolio Intelligence")
st.markdown("### Integrated Credit Risk & Financial Intelligence Platform")
st.caption(f"Synthetic Residential Mortgage Portfolio | Reporting date: {pd.Timestamp(reporting_date):%d %b %Y}")

if section == "Executive Overview":
    st.markdown("## Executive Portfolio Overview")
    total_ead=float(ifrs9["ead"].sum()); total_ecl=float(ifrs9["weighted_ecl"].sum())
    total_rwa=float(basel["rwa"].sum()); total_capital=float(basel["capital_requirement"].sum())
    stage_ead=ifrs9.groupby("stage")["ead"].sum()
    cards=st.columns(6)
    values=[("Total EAD",gbp(total_ead),"Portfolio exposure at default"),("Weighted IFRS 9 ECL",gbp(total_ecl),"Scenario-weighted allowance"),("ECL / EAD",pct(total_ecl/total_ead),"Accounting coverage"),("Total Basel RWA",gbp(total_rwa),"Simplified RWA"),("Regulatory capital",gbp(total_capital),"Illustrative capital proxy"),("Accounts",f"{len(ifrs9):,.0f}","Synthetic exposures")]
    for slot,(label,value,sub) in zip(cards,values):
        with slot: kpi(label,value,sub)
    stage_cards=st.columns(4)
    stage_values=[("Stage 1 exposure",gbp(float(stage_ead.get(1,0))),"12-month ECL"),("Stage 2 exposure",gbp(float(stage_ead.get(2,0))),"Lifetime ECL"),("Stage 3 exposure",gbp(float(stage_ead.get(3,0))),"Credit-impaired proxy"),("Stage 2 + 3 share",pct((stage_ead.get(2,0)+stage_ead.get(3,0))/total_ead),"Of total EAD")]
    for slot,(label,value,sub) in zip(stage_cards,stage_values):
        with slot: kpi(label,value,sub)
    left,right=st.columns(2)
    with left:
        agg=ifrs9.groupby("stage").agg(EAD=("ead","sum")).reset_index(); agg["Stage"]="Stage "+agg["stage"].astype(str)
        fig=go.Figure(go.Pie(labels=agg["Stage"],values=agg["EAD"],hole=.68,marker=dict(colors=[BLUE,AMBER,RED]),textinfo="label+percent",hovertemplate="%{label}<br>£%{value:,.0f}<extra></extra>"))
        st.plotly_chart(layout(fig,"Exposure distribution by IFRS 9 stage"),use_container_width=True)
    with right:
        fig=go.Figure()
        for stage,color in [(1,BLUE),(2,AMBER),(3,RED)]:
            subset=ifrs9.loc[ifrs9["stage"]==stage]
            fig.add_trace(go.Bar(name=f"Stage {stage}",x=["Portfolio"],y=[subset["ead"].sum()],marker_color=color,hovertemplate="£%{y:,.0f}<extra></extra>"))
        fig.update_layout(barmode="stack",yaxis_title="GBP EAD")
        st.plotly_chart(layout(fig,"Stacked IFRS 9 exposure"),use_container_width=True)
    if all(reconcile.values()): st.success("Stage and grade-level EAD/ECL and Basel totals reconcile to portfolio totals.")
    else: st.error("A reconciliation check did not pass. Review portfolio totals.")

elif section == "IFRS 9 Staging":
    st.markdown("## IFRS 9 Staging Analytics")
    metric=st.radio("Distribution metric",["Account count","EAD","ECL"],horizontal=True)
    agg=ifrs9.groupby("stage").agg(Account_count=("loan_id","count"),EAD=("ead","sum"),ECL=("weighted_ecl","sum")).reset_index()
    col={"Account count":"Account_count","EAD":"EAD","ECL":"ECL"}[metric]
    fig=go.Figure(go.Pie(labels=[f"Stage {int(x)}" for x in agg["stage"]],values=agg[col],hole=.58,marker=dict(colors=[BLUE,AMBER,RED]),textinfo="label+percent",hovertemplate="%{label}<br>%{value:,.0f}<extra></extra>"))
    st.plotly_chart(layout(fig,f"Stage distribution — {metric}"),use_container_width=True)
    fig=go.Figure()
    for stage,color in [(1,BLUE),(2,AMBER),(3,RED)]:
        subset=ifrs9.loc[ifrs9["stage"]==stage]
        fig.add_trace(go.Bar(name=f"Stage {stage}",x=["EAD"],y=[subset["ead"].sum()],marker_color=color,customdata=[subset["weighted_ecl"].sum()],hovertemplate="EAD £%{y:,.0f}<br>ECL £%{customdata:,.0f}<extra></extra>"))
    fig.update_layout(barmode="stack",yaxis_title="GBP")
    st.plotly_chart(layout(fig,"Exposure distribution across IFRS 9 stages"),use_container_width=True)
    display=stages.rename(columns={"Metric":"Metric","Accounts":"Account count"}).copy()
    display["EAD"]=display["EAD"].map(gbp); display["ECL"]=display["ECL"].map(gbp); display["ECL / EAD"]=display["ECL / EAD"].map(pct)
    st.dataframe(display,use_container_width=True,hide_index=True)
    c1,c2,c3=st.columns(3)
    with c1: st.info("**Stage 1 — 12-month ECL**\nNo qualifying significant increase under illustrative rules.")
    with c2: st.warning("**Stage 2 — Lifetime ECL**\nLifetime ECL follows arrears or configured PD deterioration triggers.")
    with c3: st.error("**Stage 3 — Credit-impaired proxy**\nSimplified discounted LGD × EAD; not a complete cash-shortfall method.")

elif section == "Economic Scenario Analysis":
    st.markdown("## Economic Scenario Analysis")
    display=scenarios.copy()
    for col in ["ECL","Stage 1 ECL","Stage 2 ECL","Stage 3 ECL"]: display[col]=display[col].map(gbp)
    display["ECL / EAD"]=display["ECL / EAD"].map(pct)
    st.dataframe(display,use_container_width=True,hide_index=True)
    names=["Base","Upside","Downside","Weighted"]
    fig=go.Figure(go.Bar(x=names,y=scenarios["ECL"],marker=dict(color=[BLUE,GREEN,RED,NAVY]),text=[gbp(v) for v in scenarios["ECL"]],textposition="outside",hovertemplate="%{x}<br>ECL £%{y:,.0f}<extra></extra>"))
    fig.update_layout(yaxis_title="GBP ECL",showlegend=False)
    st.plotly_chart(layout(fig,"Illustrative ECL comparison"),use_container_width=True)
    sensitivity=scenario_sensitivity(baseline,scenario_config,np.linspace(0,1,21))
    fig=go.Figure(go.Scatter(x=sensitivity["Downside Weight"]*100,y=sensitivity["Weighted ECL"],mode="lines+markers",line=dict(color=NAVY,width=3),hovertemplate="Downside %{x:.1f}%<br>ECL £%{y:,.0f}<extra></extra>"))
    fig.update_layout(xaxis_title="Downside scenario weight (%)",yaxis_title="GBP weighted ECL")
    st.plotly_chart(layout(fig,"Weighted ECL sensitivity to downside weight"),use_container_width=True)
    st.markdown("**Macro impact**")
    st.write("Downside unemployment and HPI condition PIT PD through the configured probit relationship. Scenario LGD is HPI and delta sensitive. EAD is unchanged. These factors alter lifetime and Stage 3 ECL under the existing methodology.")
    download_csv(scenarios,"Download scenario comparison","credit-risk-portfolio-intelligence_scenario_comparison.csv")

elif section == "Credit Grade Analysis":
    st.markdown("## Credit Grade Analysis — IFRS 9 vs Basel")
    sort_col=st.selectbox("Sort grades by",["EAD","Average_PIT_PD","IFRS9_ECL","Basel_Capital","RWA"],index=0)
    grade_display=grades.sort_values(sort_col,ascending=False)
    fig=go.Figure()
    fig.add_trace(go.Bar(name="IFRS 9 ECL",x=grade_display["Credit Grade"],y=grade_display["IFRS9_ECL"],marker_color=BLUE))
    fig.add_trace(go.Bar(name="Simplified expected loss",x=grade_display["Credit Grade"],y=grade_display["Expected_Loss"],marker_color=GREEN))
    fig.add_trace(go.Bar(name="Basel capital",x=grade_display["Credit Grade"],y=grade_display["Basel_Capital"],marker_color=AMBER))
    fig.update_layout(barmode="group",yaxis_title="GBP")
    st.plotly_chart(layout(fig,"Accounting ECL, expected loss and capital by grade"),use_container_width=True)
    table=grade_display.rename(columns={"Average_PIT_PD":"Average PD","Average_LGD":"Average LGD","Average_TTC_PD":"Average TTC PD","IFRS9_ECL":"IFRS 9 ECL","Expected_Loss":"Expected Loss","Basel_Capital":"Basel Capital"}).copy()
    for col in ["EAD","IFRS 9 ECL","Expected Loss","Basel Capital","RWA"]:
        if col in table: table[col]=table[col].map(gbp)
    st.dataframe(table,use_container_width=True,hide_index=True)
    st.markdown("**Distinction:** IFRS 9 ECL is an accounting allowance across applicable stages and scenarios. Basel EL is `PD × LGD × EAD`. Capital is the illustrative unexpected-loss proxy `K × EAD`; RWA is `K × 12.5 × EAD`.")
    download_csv(grades,"Download grade-level Basel analysis","credit-risk-portfolio-intelligence_grade_basel.csv")

elif section == "Basel IRB Capital":
    st.markdown("## Basel IRB Capital Analytics")
    avg_pd=float(basel["ttc_pd_after_floor"].mean()); avg_lgd=float(basel["downturn_lgd_after_floor"].mean())
    avg_rw=total_rwa/total_ead if total_ead else 0
    cards=st.columns(5)
    for slot,(label,value,sub) in zip(cards,[("Total RWA",gbp(total_rwa),"Simplified Basel proxy"),("Capital requirement",gbp(total_capital),"K × EAD"),("Average risk weight",pct(avg_rw),"RWA / EAD"),("Average TTC PD",pct(avg_pd),"After PD floor"),("Average LGD",pct(avg_lgd),"Illustrative downturn LGD")]):
        with slot: kpi(label,value,sub)
    left,right=st.columns(2)
    with left:
        fig=go.Figure(go.Bar(x=grades["Credit Grade"],y=grades["RWA"],marker_color=NAVY,hovertemplate="%{x}<br>RWA £%{y:,.0f}<extra></extra>")); fig.update_layout(yaxis_title="GBP RWA")
        st.plotly_chart(layout(fig,"RWA by credit grade"),use_container_width=True)
    with right:
        fig=go.Figure(go.Bar(x=grades["Credit Grade"],y=grades["Basel_Capital"],marker_color=AMBER,hovertemplate="%{x}<br>Capital £%{y:,.0f}<extra></extra>")); fig.update_layout(yaxis_title="GBP capital")
        st.plotly_chart(layout(fig,"Basel capital by credit grade"),use_container_width=True)
    left,right=st.columns(2)
    with left:
        rw=basel["rwa"]/basel["ead"].replace(0,np.nan)
        fig=go.Figure(go.Histogram(x=rw,nbinsx=30,marker_color=BLUE,hovertemplate="Risk weight %{x:.2%}<extra></extra>")); fig.update_layout(xaxis_title="Loan risk weight",yaxis_title="Account count")
        st.plotly_chart(layout(fig,"Risk weight distribution"),use_container_width=True)
    with right:
        fig=go.Figure(go.Scatter(x=grades["IFRS9_ECL"],y=grades["Basel_Capital"],mode="markers+text",text=grades["Credit Grade"],textposition="top center",marker=dict(size=12,color=NAVY),hovertemplate="ECL £%{x:,.0f}<br>Capital £%{y:,.0f}<extra></extra>")); fig.update_layout(xaxis_title="IFRS 9 ECL (GBP)",yaxis_title="Basel capital (GBP)")
        st.plotly_chart(layout(fig,"ECL versus Basel capital"),use_container_width=True)
    detail=grades[["Credit Grade","Accounts","EAD","Average_PIT_PD","Average_LGD","Average_TTC_PD","Correlation","Basel_Capital","RWA"]].rename(columns={"Average_PIT_PD":"Average PIT PD","Average_LGD":"Average LGD","Average_TTC_PD":"Average TTC PD","Basel_Capital":"Capital requirement"})
    st.dataframe(detail,use_container_width=True,hide_index=True)
    st.warning("Simplified ASRF using illustrative R=0.15 and 99.9% confidence. It omits jurisdictional rules, maturity, eligible collateral, defaulted-exposure treatment and regulatory refinements.")

elif section == "Model Monitoring":
    st.markdown("## Model Monitoring")
    monitoring=calculate_monitoring(baseline,drifted,["ltv","ead","pit_pd"],config)
    auc,gini=roc_auc_gini(drifted["observed_default"].to_numpy(),drifted["pit_pd"].to_numpy())
    brier=brier_score(drifted["observed_default"].to_numpy(),drifted["pit_pd"].to_numpy())
    calibration=grade_calibration(drifted)
    cards=st.columns(4)
    for slot,(label,value,sub) in zip(cards,[("ROC-AUC",f"{auc:.4f}","Discrimination"),("Gini",f"{gini:.4f}","2 × AUC − 1"),("Brier score",f"{brier:.4f}","Lower indicates better calibration"),("Overall PSI",f"{monitoring['psi'].mean():.4f}","Mean feature PSI")]):
        with slot: kpi(label,value,sub)
    left,right=st.columns(2)
    with left:
        cb=calibration_bins(drifted,10)
        fig=go.Figure(); fig.add_trace(go.Scatter(x=cb["Predicted_PD"]*100,y=cb["Observed_Default_Rate"]*100,mode="lines+markers",name="Observed by bin",line=dict(color=BLUE),hovertemplate="Predicted %{x:.2f}%<br>Observed %{y:.2f}%<extra></extra>")); fig.add_trace(go.Scatter(x=[0,100],y=[0,100],mode="lines",name="Perfect calibration",line=dict(color=GREY,dash="dash"))); fig.update_layout(xaxis_title="Predicted probability (%)",yaxis_title="Observed default rate (%)")
        st.plotly_chart(layout(fig,"Calibration: predicted vs observed"),use_container_width=True)
    with right:
        ranked=monitoring.sort_values("psi",ascending=True); colors=ranked["status"].map({"Green":GREEN,"Amber":AMBER,"Red":RED}).tolist()
        fig=go.Figure(go.Bar(y=ranked["feature"],x=ranked["psi"],orientation="h",marker_color=colors,hovertemplate="%{y}<br>PSI %{x:.4f}<extra></extra>")); fig.add_vline(x=config["monitoring"]["psi_amber"],line_dash="dash",line_color=AMBER); fig.add_vline(x=config["monitoring"]["psi_red"],line_dash="dash",line_color=RED); fig.update_layout(xaxis_title="PSI",yaxis_title="Feature")
        st.plotly_chart(layout(fig,"Feature drift ranking"),use_container_width=True)
    left,right=st.columns(2)
    with left:
        b=baseline["credit_grade"].value_counts(normalize=True).sort_index(); d=drifted["credit_grade"].value_counts(normalize=True).sort_index()
        fig=go.Figure(); fig.add_trace(go.Bar(name="Baseline",x=b.index,y=b.values,marker_color=LIGHT_BLUE)); fig.add_trace(go.Bar(name="Drifted",x=d.index,y=d.values,marker_color=NAVY)); fig.update_layout(barmode="group",yaxis_title="Portfolio share")
        st.plotly_chart(layout(fig,"Credit grade distribution shift"),use_container_width=True)
    with right:
        fig=go.Figure(go.Bar(x=monitoring["feature"],y=monitoring["ks_statistic"],marker_color=BLUE,hovertemplate="%{x}<br>KS %{y:.4f}<extra></extra>")); fig.update_layout(yaxis_title="KS statistic")
        st.plotly_chart(layout(fig,"Discrimination stability — KS statistic"),use_container_width=True)
    mon_display=monitoring.rename(columns={"feature":"Feature","psi":"PSI","csi":"CSI","status":"Status","ks_statistic":"KS"})
    st.dataframe(mon_display,use_container_width=True,hide_index=True)
    st.dataframe(monitoring_summary(monitoring,auc,gini,brier,config["monitoring"]["psi_amber"],config["monitoring"]["psi_red"]),use_container_width=True,hide_index=True)
    st.dataframe(calibration,use_container_width=True,hide_index=True)
    st.caption("AUC/Gini measure discrimination; Brier and observed-to-expected address calibration. Grade binomial p-values use average grade PD and are approximate. This is simulated drift, not genuine out-of-time monitoring evidence.")

elif section == "Portfolio Explorer":
    st.markdown("## Interactive Portfolio Explorer")
    c1,c2,c3,c4=st.columns(4)
    with c1: grades_filter=st.multiselect("Credit grade",["A","B","C","D","E","F"])
    with c2: stages_filter=st.multiselect("IFRS 9 stage",[1,2,3])
    with c3: ltv_filter=st.multiselect("LTV band",["<=60%","61-80%","81-90%","91-100%","Above 100%"])
    with c4: region_filter=st.multiselect("Region",sorted(portfolio["region"].dropna().unique().tolist()))
    pd_low,pd_high=st.slider("PIT PD range",0.0,1.0,(0.0,1.0),0.005,format="%.3f")
    ead_min=float(portfolio["ead"].min()); ead_max=float(portfolio["ead"].max())
    ead_range=st.slider("EAD range (£)",0.0,max(ead_max,1.0),(0.0,ead_max),10000.0,format="£%.0f")
    filtered=filter_portfolio(
        portfolio,
        credit_grades=grades_filter,
        stages=stages_filter,
        ltv_bands=ltv_filter,
        regions=region_filter,
        pd_range=(pd_low,pd_high),
        ead_range=ead_range,
    )
    summary=portfolio_explorer_summary(filtered)
    cards=st.columns(5)
    values=[
        ("Accounts",f"{int(summary['Accounts']):,.0f}","Matching synthetic accounts"),
        ("Filtered EAD",gbp(summary["Filtered EAD"]),"GBP"),
        ("Filtered ECL",gbp(summary["Filtered ECL"]),"Scenario-weighted GBP"),
        ("Average PIT PD",pct(summary["Average PIT PD"]),"Mean PIT PD"),
        ("Average LGD",pct(summary["Average LGD"]),"Basel downturn LGD"),
    ]
    for slot,(label,value,sub) in zip(cards,values):
        with slot: kpi(label,value,sub)
    columns=["loan_id","credit_grade","stage","region","product_type","ltv","pit_pd","ttc_pd","ead","weighted_ecl","eir","remaining_term","dpd","downturn_lgd_after_floor"]
    available=[c for c in columns if c in filtered.columns]
    page_size=st.selectbox("Rows per page",[25,50,100],index=0)
    total_pages=max(1,int(np.ceil(len(filtered)/page_size))); page=st.number_input("Page",1,total_pages,1,1)
    start=(int(page)-1)*page_size
    st.caption(f"Page {int(page)} of {total_pages} | {len(filtered):,.0f} matching accounts")
    st.dataframe(filtered[available].iloc[start:start+page_size],use_container_width=True,hide_index=True)
    if len(filtered):
        grade_view=filtered.groupby("credit_grade",observed=True).agg(EAD=("ead","sum"),ECL=("weighted_ecl","sum")).reindex(["A","B","C","D","E","F"]).dropna(how="all").reset_index()
        grade_view=grade_view.fillna(0)
        fig=go.Figure()
        fig.add_trace(go.Bar(name="EAD",x=grade_view["credit_grade"],y=grade_view["EAD"],marker_color=BLUE))
        fig.add_trace(go.Bar(name="IFRS 9 ECL",x=grade_view["credit_grade"],y=grade_view["ECL"],marker_color=AMBER))
        fig.update_layout(barmode="group",yaxis_title="GBP")
        st.plotly_chart(layout(fig,"Filtered exposure and ECL by grade"),use_container_width=True)
    else:
        st.info("No accounts match the selected filters.")

elif section == "Reports & Downloads":
    st.markdown("## Reports & Downloads")
    st.write("Exports use the reporting date and current scenario controls. The source portfolio is synthetic and contains no personal identifiers.")
    reporting_date_iso=pd.Timestamp(reporting_date).strftime("%Y-%m-%d")
    c1,c2,c3=st.columns(3)
    monitoring=calculate_monitoring(baseline,drifted,["ltv","ead","pit_pd"],config)
    export_sheets={
        "Portfolio":add_report_metadata(ifrs9,reporting_date_iso),
        "IFRS9 Stages":add_report_metadata(stages.rename(columns={"Metric":"Stage"}),reporting_date_iso),
        "Scenarios":add_report_metadata(scenarios,reporting_date_iso),
        "Grades Basel":add_report_metadata(grades,reporting_date_iso),
        "Monitoring":add_report_metadata(monitoring,reporting_date_iso),
    }
    with c1:
        download_csv(export_sheets["Portfolio"],"Download portfolio summary","credit-risk-portfolio-intelligence_portfolio_summary.csv")
        download_csv(export_sheets["IFRS9 Stages"],"Download IFRS 9 stage analysis","credit-risk-portfolio-intelligence_ifrs9_stages.csv")
    with c2:
        download_csv(export_sheets["Scenarios"],"Download scenario comparison","credit-risk-portfolio-intelligence_scenarios.csv")
        download_csv(export_sheets["Grades Basel"],"Download grade-level Basel analysis","credit-risk-portfolio-intelligence_grade_basel.csv")
    with c3:
        download_csv(export_sheets["Monitoring"],"Download monitoring metrics","credit-risk-portfolio-intelligence_monitoring.csv")
        st.download_button(
            "Download Excel workbook",
            build_excel_workbook(export_sheets.items(),reporting_date_iso),
            "credit-risk-portfolio-intelligence_report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

st.markdown("<hr><div class='small-note'>CreditRisk Portfolio Intelligence | 100% synthetic portfolio | Illustrative accounting ECL and regulatory capital. Not an approved model or official regulatory estimate.</div>",unsafe_allow_html=True)
