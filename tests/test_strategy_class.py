"""
Tests for declarative Strategy class functionality
"""
from photontest.strategy import Strategy


def test_strategy_creation():
    """Test basic Strategy class creation"""
    strategy = Strategy(
        name="mr_long",
        side="long",
        entry_setup="C < 0.95 * min(O, C[1])",  # Simplified version
        exit_rule="C > C[1] or bars_held >= 5",
        entry_limit="C * 0.98",  # Enter below current price
        exit_limit="fill_price * 1.02"  # 2% profit target
    )
    
    assert strategy.name == "mr_long"
    assert strategy.side == "long"
    assert strategy.entry_setup is not None
    assert strategy.exit_rule is not None


def test_strategy_parameter_support():
    """Test strategy with parameters"""
    strategy = Strategy(
        name="mr_long_param",
        side="long",
        entry_setup="C < (1 - pct_ext/100) * min(O, C[1])",
        exit_rule="C > C[1] or bars_held >= max_hold_days",
        parameters={
            'pct_ext': 5.0,  # 5% extension
            'max_hold_days': 5
        }
    )
    
    assert strategy.parameters['pct_ext'] == 5.0
    assert strategy.parameters['max_hold_days'] == 5


def test_strategy_with_indicators():
    """Test strategy using technical indicators"""
    strategy = Strategy(
        name="ema_strategy", 
        side="long",
        entry_setup="C > ema(C, 20) and rsi(C, 14) < 30",
        exit_rule="C < ema(C, 20) or bars_held >= 10",
        indicators=['ema', 'rsi']
    )
    
    assert 'ema' in strategy.indicators
    assert 'rsi' in strategy.indicators
