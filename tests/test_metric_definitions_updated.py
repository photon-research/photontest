import numpy as np

from photontest.metrics.calculator import MetricsCalculator


def test_sortino_uses_downside_deviation_rms():
    # Equity curve that produces returns: [0.1, 0.0, -0.05, 0.0]
    eq = [100.0, 110.0, 110.0, 104.5, 104.5]
    calc = MetricsCalculator(
        {"equity_curve": eq, "initial_capital": 100.0, "final_equity": eq[-1], "trades": []},
        risk_free_rate=0.0,
        periods_per_year=252,
    )
    m = calc.calculate_all()
    # Downside = [0,0,-0.05,0]; RMS downside deviation = sqrt(0.0025/4)=0.025; mean return = 0.0125
    assert abs(float(m["Sortino"]) - float(np.sqrt(252) * 0.5)) < 1e-9
    assert abs(float(m["Sortino_1y"]) - float(np.sqrt(252) * 0.5)) < 1e-9


def test_burke_ratio_uses_drawdown_episode_depths():
    # Two drawdown episodes:
    # - 110->100 (max depth 9.0909%)
    # - 120->115 (max depth 4.1667%)
    # Denom = sqrt(0.090909^2 + 0.041667^2) ~= 0.1, annualized_return=0.3 (years=1)
    eq = [100.0, 110.0, 105.0, 100.0, 120.0, 115.0, 130.0]
    calc = MetricsCalculator(
        {"equity_curve": eq, "initial_capital": 100.0, "final_equity": 130.0, "trades": []},
        risk_free_rate=0.0,
        periods_per_year=len(eq),
    )
    m = calc.calculate_all()
    assert abs(float(m["BurkeRatio"]) - 3.0) < 1e-3


def test_k_ratio_is_scale_invariant_with_log_equity():
    eq = [100.0, 102.0, 101.0, 105.0, 107.0, 106.0, 110.0]
    eq2 = [v * 10.0 for v in eq]
    m1 = MetricsCalculator({"equity_curve": eq, "initial_capital": 100.0, "final_equity": eq[-1], "trades": []}).calculate_all()
    m2 = MetricsCalculator({"equity_curve": eq2, "initial_capital": 1000.0, "final_equity": eq2[-1], "trades": []}).calculate_all()
    for k in ("KRatio1996", "KRatio2003", "KRatio2013"):
        assert abs(float(m1[k]) - float(m2[k])) < 1e-9



def test_k_ratio_variants_follow_kestner():
    # 1996: slope / (SE * sqrt(n)); 2003: slope / (SE * n), on the log equity curve.
    import numpy as np
    eq = [100.0 * (1.002 ** i) * (1.0 + 0.01 * ((-1) ** i)) for i in range(400)]
    m = MetricsCalculator({"equity_curve": eq, "initial_capital": eq[0], "final_equity": eq[-1], "trades": []}).calculate_all()
    x = np.arange(len(eq), dtype=float)
    y = np.log(eq)
    slope = np.polyfit(x, y, 1)[0]
    residuals = y - np.polyval(np.polyfit(x, y, 1), x)
    se = np.sqrt(np.sum(residuals ** 2) / (len(eq) - 2) / np.sum((x - x.mean()) ** 2))
    n = len(eq)
    assert abs(float(m["KRatio1996"]) - slope / (se * np.sqrt(n))) < 1e-6 * abs(slope / (se * np.sqrt(n)))
    assert abs(float(m["KRatio2003"]) - slope / (se * n)) < 1e-6 * abs(slope / (se * n))
