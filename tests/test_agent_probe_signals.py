from datetime import date, timedelta


def test_agent_session_probe_signals_returns_counts():
    from photontest_agent.session import AgentSession
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    end = date.today().isoformat()
    start = (date.today() - timedelta(days=90)).isoformat()
    cfg = PortfolioConfig(
        name="ProbeTest",
        data_source="yfinance:QQQ",
        start_date=start,
        end_date=end,
        strategies=[
            StrategyConfig(
                name="Always",
                side="long",
                entry_setup="C > 0",
                exit_rule="bars_held >= 1",
                max_positions=1,
                qty_type="percent",
                quantity=1.0,
                indicators=["ma"],
            )
        ],
    )
    session = AgentSession()
    probe = session.probe_signals(cfg, data_source="yfinance:QQQ", start_date=start, end_date=end, max_dates=200)
    assert "error" not in probe
    assert probe["total_bars"] > 0
    assert probe["entry_matches"] > 0









