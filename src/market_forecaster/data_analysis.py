"""
Time Series Data Analysis Module
Provides methods for analyzing time series data using PACF, ACF, and other statistical tests.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats
from typing import Dict, Any, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class TimeSeriesAnalyzer:
    """Class for comprehensive time series data analysis."""
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze(self, df: pd.DataFrame, value_column: str, frequency: str = 'D') -> Dict[str, Any]:
        """
        Perform comprehensive time series analysis.
        
        Args:
            df: DataFrame with time series data
            value_column: Name of the value column
            frequency: Data frequency for seasonal decomposition
            
        Returns:
            Dictionary containing analysis results
        """
        try:
            # Basic data information
            basic_info = self._get_basic_info(df, value_column)
            
            # Stationarity tests
            stationarity = self._test_stationarity(df[value_column])
            
            # ACF and PACF analysis
            acf_pacf = self._analyze_acf_pacf(df[value_column])
            
            # Seasonal decomposition
            seasonal = self._seasonal_decomposition(df, value_column, frequency)
            
            # Statistical tests
            statistical_tests = self._statistical_tests(df[value_column])
            
            # Data quality checks
            data_quality = self._check_data_quality(df, value_column)
            
            # Recommendations
            recommendations = self._generate_recommendations(
                stationarity, acf_pacf, seasonal, statistical_tests
            )
            
            self.analysis_results = {
                "basic_info": basic_info,
                "stationarity": stationarity,
                "acf_pacf": acf_pacf,
                "seasonal_decomposition": seasonal,
                "statistical_tests": statistical_tests,
                "data_quality": data_quality,
                "recommendations": recommendations,
                "analysis_timestamp": pd.Timestamp.now().isoformat()
            }
            
            return self.analysis_results
            
        except Exception as e:
            return {"error": f"Analysis failed: {str(e)}"}
    
    def _get_basic_info(self, df: pd.DataFrame, value_column: str) -> Dict[str, Any]:
        """Get basic information about the time series."""
        series = df[value_column]

        # Remove this line - it's printing to stdout which interferes with MCP protocol
        # print(df.iloc[0].name)
        
        return {
            "data_points": len(series),
            "date_range": {
                "start": df.iloc[0].name if hasattr(df.iloc[0], 'name') else "unknown",
                "end": df.iloc[-1].name if hasattr(df.iloc[-1], 'name') else "unknown"
            },
            "value_statistics": {
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
                "skewness": float(stats.skew(series.dropna())),
                "kurtosis": float(stats.kurtosis(series.dropna()))
            },
            "missing_values": int(series.isnull().sum()),
            "duplicate_dates": int(df.index.duplicated().sum()) if hasattr(df.index, 'duplicated') else 0
        }
    
    def _test_stationarity(self, series: pd.Series) -> Dict[str, Any]:
        """Perform stationarity tests."""
        # ADF Test
        adf_result = adfuller(series.dropna())
        
        # KPSS Test
        try:
            kpss_result = kpss(series.dropna(), regression='c')
        except:
            kpss_result = (np.nan, np.nan, np.nan, {})
        
        return {
            "adf_test": {
                "statistic": float(adf_result[0]),
                "p_value": float(adf_result[1]),
                "critical_values": {f"level_{k}": float(v) for k, v in adf_result[4].items()},
                "is_stationary": adf_result[1] < 0.05
            },
            "kpss_test": {
                "statistic": float(kpss_result[0]) if not np.isnan(kpss_result[0]) else None,
                "p_value": float(kpss_result[1]) if not np.isnan(kpss_result[1]) else None,
                "critical_values": {f"level_{k}": float(v) for k, v in kpss_result[3].items()} if kpss_result[3] else {},
                "is_stationary": kpss_result[1] > 0.05 if not np.isnan(kpss_result[1]) else None
            },
            "conclusion": self._stationarity_conclusion(adf_result[1], kpss_result[1])
        }
    
    def _stationarity_conclusion(self, adf_p: float, kpss_p: float) -> str:
        """Determine stationarity conclusion based on test results."""
        if np.isnan(adf_p) or np.isnan(kpss_p):
            return "Unable to determine stationarity due to test failures"
        
        if adf_p < 0.05 and kpss_p > 0.05:
            return "Series is stationary"
        elif adf_p >= 0.05 and kpss_p <= 0.05:
            return "Series is non-stationary"
        else:
            return "Mixed results - further analysis needed"
    
    def _analyze_acf_pacf(self, series: pd.Series, nlags: int = 40) -> Dict[str, Any]:
        """Analyze ACF and PACF patterns."""
        # Calculate dynamic nlags based on series length
        max_nlags = min(40, int(len(series) * 0.4))  # Use 40% of series length, max 40 lags
        nlags = max(1, max_nlags)  # Ensure at least 1 lag
        # Calculate ACF and PACF
        acf_values = acf(series.dropna(), nlags=nlags, fft=True)
        pacf_values = pacf(series.dropna(), nlags=nlags, method='ols')
        
        # Find significant lags (using 95% confidence interval)
        confidence_interval = 1.96 / np.sqrt(len(series.dropna()))
        
        significant_acf = np.where(np.abs(acf_values) > confidence_interval)[0]
        significant_pacf = np.where(np.abs(pacf_values) > confidence_interval)[0]
        
        return {
            "acf_values": acf_values.tolist(),
            "pacf_values": pacf_values.tolist(),
            "confidence_interval": float(confidence_interval),
            "significant_acf_lags": significant_acf.tolist(),
            "significant_pacf_lags": significant_pacf.tolist(),
            "acf_pattern": self._identify_acf_pattern(acf_values),
            "pacf_pattern": self._identify_pacf_pattern(pacf_values),
            "suggested_arima_orders": self._suggest_arima_orders(acf_values, pacf_values)
        }
    
    def _identify_acf_pattern(self, acf_values: np.ndarray) -> str:
        """Identify ACF pattern for model selection."""
        # Check for exponential decay
        if len(acf_values) > 1 and acf_values[1] > 0.5:
            return "Exponential decay - suggests AR process"
        elif len(acf_values) > 1 and acf_values[1] < -0.5:
            return "Oscillating decay - suggests MA process"
        else:
            return "No clear pattern - mixed AR/MA process"
    
    def _identify_pacf_pattern(self, pacf_values: np.ndarray) -> str:
        """Identify PACF pattern for model selection."""
        # Check for cut-off after lag 1
        if len(pacf_values) > 1 and abs(pacf_values[1]) > 0.5 and abs(pacf_values[2]) < 0.3:
            return "Cut-off after lag 1 - suggests AR(1)"
        elif len(pacf_values) > 2 and abs(pacf_values[2]) > 0.3:
            return "Gradual decay - suggests higher AR order"
        else:
            return "No clear cut-off pattern"
    
    def _suggest_arima_orders(self, acf_values: np.ndarray, pacf_values: np.ndarray) -> Dict[str, Any]:
        """Suggest ARIMA orders based on ACF/PACF analysis."""
        suggestions = []
        
        # Simple heuristic-based suggestions
        if len(pacf_values) > 1 and abs(pacf_values[1]) > 0.3:
            suggestions.append({"p": 1, "d": 0, "q": 0, "reason": "Strong PACF at lag 1"})
        
        if len(acf_values) > 1 and abs(acf_values[1]) > 0.3:
            suggestions.append({"p": 0, "d": 0, "q": 1, "reason": "Strong ACF at lag 1"})
        
        # Default suggestion
        if not suggestions:
            suggestions.append({"p": 1, "d": 1, "q": 1, "reason": "Default ARIMA(1,1,1) - requires further tuning"})
        
        return {
            "suggestions": suggestions,
            "note": "These are initial suggestions based on ACF/PACF analysis. Use auto_arima for optimal parameter selection."
        }
    
    def _seasonal_decomposition(self, df: pd.DataFrame, value_column: str, frequency: str) -> Dict[str, Any]:
        """Perform seasonal decomposition."""
        try:
            # Set datetime index if not already set
            if not isinstance(df.index, pd.DatetimeIndex):
                date_col = df.columns[0] if len(df.columns) > 1 else None
                if date_col and pd.api.types.is_datetime64_any_dtype(df[date_col]):
                    df = df.set_index(date_col)
                else:
                    # Create a dummy datetime index
                    df.index = pd.date_range(start='2020-01-01', periods=len(df), freq=frequency)
            
            # Calculate appropriate period based on data length
            n_obs = len(df)
            if n_obs < 4:
                period = 2
            elif n_obs < 24:
                period = max(2, n_obs // 3)  # Use 1/3 of data length as period
            else:
                period = 12  # Default period
            
            # Perform decomposition
            decomposition = seasonal_decompose(df[value_column].dropna(), model='additive', period=period)
            
            return {
                "trend": decomposition.trend.dropna().tolist(),
                "seasonal": decomposition.seasonal.dropna().tolist(),
                "residual": decomposition.resid.dropna().tolist(),
                "seasonal_strength": float(np.var(decomposition.seasonal.dropna()) / np.var(df[value_column].dropna())),
                "trend_strength": float(np.var(decomposition.trend.dropna()) / np.var(df[value_column].dropna())),
                "decomposition_successful": True
            }
        except Exception as e:
            return {
                "decomposition_successful": False,
                "error": str(e),
                "note": "Seasonal decomposition failed - data may not have clear seasonal patterns"
            }
    
    def _statistical_tests(self, series: pd.Series) -> Dict[str, Any]:
        """Perform additional statistical tests."""
        # Normality test
        shapiro_stat, shapiro_p = stats.shapiro(series.dropna().sample(min(5000, len(series))))
        
        # Ljung-Box test for autocorrelation
        from statsmodels.stats.diagnostic import acorr_ljungbox
        try:
            lb_result = acorr_ljungbox(series.dropna(), lags=10, return_df=True)
            ljung_box = {
                "statistic": lb_result['lb_stat'].tolist(),
                "p_value": lb_result['lb_pvalue'].tolist(),
                "has_autocorrelation": (lb_result['lb_pvalue'] < 0.05).any()
            }
        except:
            ljung_box = {"error": "Ljung-Box test failed"}
        
        return {
            "normality_test": {
                "shapiro_statistic": float(shapiro_stat),
                "shapiro_p_value": float(shapiro_p),
                "is_normal": shapiro_p > 0.05
            },
            "ljung_box_test": ljung_box
        }
    
    def _check_data_quality(self, df: pd.DataFrame, value_column: str) -> Dict[str, Any]:
        """Check data quality issues."""
        series = df[value_column]
        
        # Check for outliers using IQR method
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        
        return {
            "missing_values": int(series.isnull().sum()),
            "outliers_count": len(outliers),
            "outlier_percentage": float(len(outliers) / len(series) * 100),
            "outlier_values": outliers.tolist() if len(outliers) <= 10 else outliers.head(10).tolist(),
            "data_consistency": {
                "has_negative_values": (series < 0).any(),
                "has_zero_values": (series == 0).any(),
                "has_constant_values": series.nunique() == 1
            }
        }
    
    def _generate_recommendations(self, stationarity: Dict, acf_pacf: Dict, 
                                seasonal: Dict, statistical_tests: Dict) -> Dict[str, Any]:
        """Generate modeling recommendations based on analysis."""
        recommendations = []
        
        # Stationarity recommendations
        if not stationarity["adf_test"]["is_stationary"]:
            recommendations.append({
                "type": "preprocessing",
                "recommendation": "Apply differencing to achieve stationarity",
                "priority": "high"
            })
        
        # Model recommendations
        if seasonal.get("seasonal_strength", 0) > 0.1:
            recommendations.append({
                "type": "model_selection",
                "recommendation": "Strong seasonal pattern detected - consider using seasonal ARIMA (SARIMA) with appropriate seasonal parameters",
                "priority": "high"
            })
        
        if acf_pacf["suggested_arima_orders"]["suggestions"]:
            arima_suggestion = acf_pacf["suggested_arima_orders"]["suggestions"][0]
            recommendations.append({
                "type": "model_selection",
                "recommendation": f"ARIMA({arima_suggestion['p']},{arima_suggestion['d']},{arima_suggestion['q']}) suggested based on ACF/PACF analysis",
                "priority": "medium"
            })
        
        # Data quality recommendations
        if statistical_tests["normality_test"]["is_normal"]:
            recommendations.append({
                "type": "model_assumptions",
                "recommendation": "Data appears normally distributed - standard ARIMA assumptions met",
                "priority": "low"
            })
        
        return {
            "recommendations": recommendations,
            "summary": f"Generated {len(recommendations)} recommendations based on analysis"
        }
