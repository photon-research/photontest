"""
Advanced Metrics - Specialized ratios and advanced statistical measures

Invariants / gotchas:
- BurkeRatio uses drawdown **episode depths** (max depth per drawdown run), not per-bar drawdowns.
- K-Ratio variants regress on log-equity when equity is strictly positive (scale-invariant).
"""
import numpy as np
from typing import Dict, Any

class AdvancedMetrics:
    """Advanced performance metrics and ratios"""
    
    def __init__(self, calculator):
        self.calc = calculator
    
    def calculate(self) -> Dict[str, Any]:
        """Calculate all advanced metrics"""
        metrics = {}
        
        # Calmar ratio (3-year version - simplified to available data)
        metrics.update(self._calmar_metrics())
        
        # K-Ratio variants (Lars Kestner)
        metrics.update(self._k_ratio_metrics())
        
        # R-Squared
        metrics['R2'] = self._r_squared()
        
        # Additional advanced ratios
        metrics.update(self._additional_ratios())
        
        return metrics
    
    def _calmar_metrics(self) -> Dict[str, Any]:
        """Calmar ratio and related 3-year metrics"""
        metrics = {}
        
        # Use available data period (may be less than 3 years)
        periods_3y = min(3 * self.calc.periods_per_year, self.calc.periods)
        
        if periods_3y <= 1 or self.calc.periods <= 1:
            return {
                '_Per3Y': 0,
                '_Car3Y': 0.0,
                '_MDD3Y': 0.0,
                'Calmar': 0.0
            }
        
        metrics['_Per3Y'] = periods_3y
        
        # 3-year compound annual return
        if periods_3y < len(self.calc.equity_curve):
            equity_3y_ago = self.calc.equity_curve[-periods_3y - 1]
            current_equity = self.calc.equity_curve[-1]
            
            if equity_3y_ago > 0:
                years_3y = periods_3y / self.calc.periods_per_year
                base = float(current_equity) / float(equity_3y_ago)
                if base <= 0.0 or years_3y <= 0.0:
                    car_3y = -1.0
                else:
                    car_3y = base ** (1.0 / years_3y) - 1.0
            else:
                car_3y = 0.0
        else:
            # Use entire available period
            years = self.calc.periods / self.calc.periods_per_year
            if years <= 0.0 or self.calc.initial_capital <= 0:
                car_3y = 0.0
            else:
                total_return = float(self.calc.final_equity) / float(self.calc.initial_capital) - 1.0
                base = 1.0 + total_return
                car_3y = -1.0 if base <= 0.0 else (base ** (1.0 / years) - 1.0)
        
        metrics['_Car3Y'] = car_3y
        
        # Maximum drawdown over 3-year period
        if periods_3y < len(self.calc.drawdown_pct):
            dd_3y = self.calc.drawdown_pct[-periods_3y:]
        else:
            dd_3y = self.calc.drawdown_pct
        
        mdd_3y = -np.min(dd_3y) if len(dd_3y) > 0 else 0.0
        metrics['_MDD3Y'] = mdd_3y
        
        # car_3y is fractional while mdd_3y is stored in percentage points.
        metrics['Calmar'] = car_3y / (mdd_3y / 100.0) if mdd_3y > 0 else 0.0
        
        return metrics
    
    def _k_ratio_metrics(self) -> Dict[str, Any]:
        """Lars Kestner K-Ratio variants"""
        metrics = {}
        
        if self.calc.periods <= 2:
            return {
                'KRatio1996': 0.0,
                'KRatio2003': 0.0,
                'KRatio2013': 0.0
            }
        
        # Calculate slope of equity curve
        x = np.arange(len(self.calc.equity_curve))
        y = np.asarray(self.calc.equity_curve, dtype=float)
        if y.size == 0:
            return {'KRatio1996': 0.0, 'KRatio2003': 0.0, 'KRatio2013': 0.0}
        if np.all(np.isfinite(y)) and np.all(y > 0.0):
            y = np.log(y)
        slope, intercept, r_value, p_value, std_err = self._linear_regression(x, y)
        
        if std_err == 0:
            return {
                'KRatio1996': 0.0,
                'KRatio2003': 0.0,
                'KRatio2013': 0.0
            }
        
        n_periods = len(self.calc.equity_curve)

        # Kestner 1996: slope / (standard error of the slope * sqrt(n)).
        metrics['KRatio1996'] = slope / (std_err * np.sqrt(n_periods))

        # Kestner 2003 (AmiBroker compatible): slope / (standard error of the slope * n).
        metrics['KRatio2003'] = slope / (std_err * n_periods)
        
        # K-Ratio 2013 version
        # std_err already is the standard error of the slope, including Sxx.
        k_ratio_2013 = slope / std_err * np.sqrt(self.calc.periods_per_year) / n_periods
        metrics['KRatio2013'] = k_ratio_2013
        
        return metrics
    
    def _linear_regression(self, x, y):
        """Simple linear regression calculation"""
        n = len(x)
        if n <= 1:
            return 0, 0, 0, 1, 0
        
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        
        # Calculate slope
        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)
        
        if denominator == 0:
            return 0, y_mean, 0, 1, 0
        
        slope = numerator / denominator
        intercept = y_mean - slope * x_mean
        
        # Calculate R-squared and standard error
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y_mean) ** 2)
        
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        r_value = np.sqrt(r_squared) if r_squared >= 0 else 0
        
        # Standard error of slope
        if n > 2:
            mse = ss_res / (n - 2)
            std_err = np.sqrt(mse / denominator) if denominator > 0 else 0
        else:
            std_err = 0
        
        p_value = 0  # Simplified
        
        return slope, intercept, r_value, p_value, std_err
    
    def _r_squared(self) -> float:
        """R-Squared of time-weighted equity curve"""
        if self.calc.periods <= 2:
            return 0.0
        
        x = np.arange(len(self.calc.equity_curve))
        slope, intercept, r_value, p_value, std_err = self._linear_regression(x, self.calc.equity_curve)
        
        return r_value ** 2
    
    def _additional_ratios(self) -> Dict[str, Any]:
        """Additional advanced ratios and metrics"""
        metrics = {}
        
        # Burke Ratio (simplified)
        metrics['BurkeRatio'] = self._burke_ratio()
        
        return metrics
    
    def _burke_ratio(self) -> float:
        """Burke Ratio (return / sqrt(sum of squared drawdown-episode depths)))."""
        if len(self.calc.drawdown_pct) == 0:
            return 0.0
        
        # Calculate return
        years = self.calc.periods / self.calc.periods_per_year
        if years <= 0.0 or self.calc.initial_capital <= 0:
            annualized_return = 0.0
        else:
            total_return = float(self.calc.final_equity) / float(self.calc.initial_capital) - 1.0
            base = 1.0 + total_return
            annualized_return = -1.0 if base <= 0.0 else (base ** (1.0 / years) - 1.0)
        
        dd_pct = np.asarray(self.calc.drawdown_pct, dtype=float)
        depths = np.maximum(0.0, -dd_pct / 100.0)  # convert to decimal drawdown depths
        # Burke denominator uses drawdown episode depths, not per-bar drawdowns.
        episode_depths: list[float] = []
        cur = 0.0
        for d in depths:
            if d > 0.0 and np.isfinite(d):
                cur = max(cur, float(d))
            else:
                if cur > 0.0:
                    episode_depths.append(cur)
                    cur = 0.0
        if cur > 0.0:
            episode_depths.append(cur)
        burke_denominator = float(np.sqrt(np.sum(np.square(np.asarray(episode_depths, dtype=float))))) if episode_depths else 0.0
        
        if burke_denominator == 0.0:
            return 0.0
        
        return float(annualized_return) / burke_denominator
