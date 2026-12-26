import numpy as np
import pandas as pd
from signalforge.monitoring.drift import DriftMonitor, compute_drift_report, psi


def test_psi_calculation():
    ref = pd.Series(np.random.normal(0, 1, 1000))
    cur = pd.Series(np.random.normal(0, 1, 1000))
    val = psi(ref, cur)
    assert val >= 0.0
    assert val < 0.1  # Identical distribution should have low PSI


def test_drift_report_triggers_high_status_on_shift():
    ref = pd.Series(np.random.normal(0, 1, 1000))
    shifted = pd.Series(np.random.normal(5, 1, 1000))  # Significant mean shift
    rep = compute_drift_report(ref, shifted, feature_name="return_1d")
    assert rep["status"] == "HIGH"
    assert rep["psi"] > 0.25


def test_drift_monitor():
    ref_df = pd.DataFrame({"feat_a": np.random.normal(0, 1, 100), "feat_b": np.random.normal(1, 2, 100)})
    cur_df = pd.DataFrame({"feat_a": np.random.normal(0, 1, 100), "feat_b": np.random.normal(10, 2, 100)})
    monitor = DriftMonitor(ref_df)
    res = monitor.check_drift(cur_df)
    assert len(res) == 2
    assert "psi" in res.columns
    assert "ks_pvalue_adj" in res.columns


def test_drift_report_no_false_high_on_large_n_tiny_shift():
    rng = np.random.default_rng(42)
    ref = pd.Series(rng.normal(0.0, 1.0, 3000))
    # Tiny shift: significant p-value at N=3000, but negligible PSI and KS stat
    cur = pd.Series(rng.normal(0.08, 1.0, 3000))
    rep = compute_drift_report(ref, cur, feature_name="tiny_shift", n_tests=8)
    assert rep["psi"] < 0.10
    assert rep["status"] == "LOW"


def test_psi_handles_constant_series_and_outliers():
    const_ref = pd.Series([1.0] * 100)
    assert psi(const_ref, pd.Series([1.0] * 50)) == 0.0
    assert psi(const_ref, pd.Series([2.0] * 50)) == 1.0

    # Single extreme outlier in reference should not inflate PSI on identical bulk distribution
    rng = np.random.default_rng(7)
    ref_with_outlier = pd.Series(np.append(rng.normal(0, 1, 500), 1000.0))
    cur_clean = pd.Series(rng.normal(0, 1, 500))
    assert psi(ref_with_outlier, cur_clean) < 0.15
