"""Streamlit entry point for the CreditRisk Portfolio Intelligence platform."""

# Keep app.py as the stable command entry point while presentation logic remains
# isolated from data generation and financial calculation modules.
import runpy

runpy.run_path("credit_risk_app.py", run_name="__main__")
