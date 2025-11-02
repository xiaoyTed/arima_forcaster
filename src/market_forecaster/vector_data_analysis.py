"""
Vector Time Series Data Analysis Module
Provides methods for analyzing multivariate time series data for Vector ARIMA modeling.
Includes cross-correlation, cointegration tests, Granger causality, and VAR order selection.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf, grangercausalitytests
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.statespace.varmax import VARMAX
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from scipy import stats
from typing import Dict, Any, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class VectorTimeSeriesAnalyzer:
    """Class for comprehensive multivariate time series data analysis."""
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze(self, df: pd.DataFrame, value_columns: List[str], 
                max_lags: int = 10, frequency: str = 'D') -> Dict[str, Any]:
        """
        Perform comprehensive multivariate time series analysis.
        
        Args:
            df: DataFrame with time series data
            value_columns: List of column names for multiple time series
            max_lags: Maximum number of lags for tests
            frequency: Data frequency
            
        Returns:
            Dictionary containing analysis results
        """
        try:
            # Validate columns
            for col in value_columns:
                if col not in df.columns:
                    return {"error": f"Column '{col}' not found in DataFrame"}
            
            if len(value_columns) < 2:
                return {"error": "Vector analysis requires at least 2 time series"}
            
            # Extract data
            data = df[value_columns].dropna()
            
            if len(data) < max_lags + 5:
                return {"error": f"Insufficient data points (need at least {max_lags + 5})"}
            
            # Basic information
            basic_info = self._get_basic_info(data, value_columns)
            
            # Per-series stationarity tests
            stationarity = self._test_stationarity_all(data, value_columns)
            
            # Cross-correlation analysis
            cross_correlation = self._analyze_cross_correlation(data, value_columns, max_lags)
            
            # Cointegration tests
            cointegration = self._test_cointegration(data, value_columns)
            
            # Granger causality tests
            granger_causality = self._test_granger_causality(data, value_columns, max_lags)
            
            # VAR order selection
            var_order_selection = self._select_var_order(data, max_lags)
            
            # Recommendations
            recommendations = self._generate_recommendations(
                stationarity, cointegration, granger_causality, var_order_selection
            )
            
            self.analysis_results = {
                "basic_info": basic_info,
                "stationarity": stationarity,
                "cross_correlation": cross_correlation,
                "cointegration": cointegration,
                "granger_causality": granger_causality,
                "var_order_selection": var_order_selection,
                "recommendations": recommendations,
                "analysis_timestamp": pd.Timestamp.now().isoformat()
            }
            
            return self.analysis_results
            
        except Exception as e:
            return {"error": f"Vector analysis failed: {str(e)}"}
    
    def _get_basic_info(self, data: pd.DataFrame, value_columns: List[str]) -> Dict[str, Any]:
        """Get basic information about the multivariate time series."""
        info_by_series = {}
        
        for col in value_columns:
            series = data[col]
            info_by_series[col] = {
                "data_points": len(series),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
                "skewness": float(stats.skew(series.dropna())),
                "kurtosis": float(stats.kurtosis(series.dropna())),
                "missing_values": int(series.isnull().sum())
            }
        
        # Overall correlation matrix
        correlation_matrix = data.corr()
        
        return {
            "n_series": len(value_columns),
            "series_names": value_columns,
            "total_data_points": len(data),
            "date_range": {
                "start": str(data.index[0]) if hasattr(data, 'index') else "unknown",
                "end": str(data.index[-1]) if hasattr(data, 'index') else "unknown"
            },
            "by_series": info_by_series,
            "correlation_matrix": correlation_matrix.to_dict(),
            "mean_correlation": float(correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)].mean())
        }
    
    def _test_stationarity_all(self, data: pd.DataFrame, value_columns: List[str]) -> Dict[str, Any]:
        """Perform stationarity tests for all series."""
        stationarity_results = {}
        
        for col in value_columns:
            series = data[col].dropna()
            
            # ADF Test
            adf_result = adfuller(series)
            
            # KPSS Test
            try:
                kpss_result = kpss(series, regression='c')
            except:
                kpss_result = (np.nan, np.nan, np.nan, {})
            
            stationarity_results[col] = {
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
        
        # Overall stationarity summary
        all_stationary = all(
            result["adf_test"]["is_stationary"] 
            for result in stationarity_results.values()
        )
        
        return {
            "by_series": stationarity_results,
            "all_stationary": all_stationary,
            "non_stationary_series": [
                col for col, result in stationarity_results.items() 
                if not result["adf_test"]["is_stationary"]
            ]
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
    
    def _analyze_cross_correlation(self, data: pd.DataFrame, 
                                   value_columns: List[str], 
                                   max_lags: int) -> Dict[str, Any]:
        """Analyze cross-correlation between all pairs of series."""
        n_series = len(value_columns)
        cross_corr_results = {}
        
        # Calculate cross-correlation for each pair
        for i in range(n_series):
            for j in range(i + 1, n_series):
                col1, col2 = value_columns[i], value_columns[j]
                pair_name = f"{col1}_vs_{col2}"
                
                # Calculate cross-correlation at different lags
                correlations = []
                for lag in range(-max_lags, max_lags + 1):
                    if lag == 0:
                        corr = data[col1].corr(data[col2])
                    elif lag > 0:
                        corr = data[col1].iloc[:-lag].corr(data[col2].iloc[lag:])
                    else:
                        corr = data[col1].iloc[-lag:].corr(data[col2].iloc[:lag])
                    correlations.append(corr)
                
                # Find lag with maximum correlation
                max_corr_idx = np.argmax(np.abs(correlations))
                max_corr_lag = max_corr_idx - max_lags
                
                cross_corr_results[pair_name] = {
                    "series_1": col1,
                    "series_2": col2,
                    "correlations": correlations,
                    "lags": list(range(-max_lags, max_lags + 1)),
                    "max_correlation": float(correlations[max_corr_idx]),
                    "max_correlation_lag": int(max_corr_lag),
                    "zero_lag_correlation": float(correlations[max_lags])
                }
        
        return {
            "cross_correlations": cross_corr_results,
            "n_pairs": len(cross_corr_results)
        }
    
    def _test_cointegration(self, data: pd.DataFrame, value_columns: List[str]) -> Dict[str, Any]:
        """Test for cointegration using Johansen test."""
        try:
            # Johansen cointegration test
            # det_order: -1 = no deterministic term, 0 = constant, 1 = linear trend
            johansen_result = coint_johansen(data[value_columns], det_order=0, k_ar_diff=1)
            
            # Extract test results
            trace_stats = johansen_result.lr1
            trace_crit_values = johansen_result.cvt
            eigen_stats = johansen_result.lr2
            eigen_crit_values = johansen_result.cvm
            
            # Determine number of cointegrating relationships
            # Using 95% confidence level (index 1)
            n_coint_trace = sum(trace_stats > trace_crit_values[:, 1])
            n_coint_eigen = sum(eigen_stats > eigen_crit_values[:, 1])
            
            trace_results = []
            for i in range(len(trace_stats)):
                trace_results.append({
                    "rank": i,
                    "test_statistic": float(trace_stats[i]),
                    "critical_value_90": float(trace_crit_values[i, 0]),
                    "critical_value_95": float(trace_crit_values[i, 1]),
                    "critical_value_99": float(trace_crit_values[i, 2]),
                    "reject_at_95": bool(trace_stats[i] > trace_crit_values[i, 1])
                })
            
            eigen_results = []
            for i in range(len(eigen_stats)):
                eigen_results.append({
                    "rank": i,
                    "test_statistic": float(eigen_stats[i]),
                    "critical_value_90": float(eigen_crit_values[i, 0]),
                    "critical_value_95": float(eigen_crit_values[i, 1]),
                    "critical_value_99": float(eigen_crit_values[i, 2]),
                    "reject_at_95": bool(eigen_stats[i] > eigen_crit_values[i, 1])
                })
            
            return {
                "test_performed": True,
                "n_series": len(value_columns),
                "trace_test": {
                    "results": trace_results,
                    "n_cointegrating_relations": int(n_coint_trace)
                },
                "eigen_test": {
                    "results": eigen_results,
                    "n_cointegrating_relations": int(n_coint_eigen)
                },
                "is_cointegrated": n_coint_trace > 0,
                "conclusion": self._cointegration_conclusion(n_coint_trace, n_coint_eigen)
            }
            
        except Exception as e:
            return {
                "test_performed": False,
                "error": f"Cointegration test failed: {str(e)}",
                "note": "May need more data points or data preprocessing"
            }
    
    def _cointegration_conclusion(self, n_trace: int, n_eigen: int) -> str:
        """Generate conclusion from cointegration tests."""
        if n_trace == 0 and n_eigen == 0:
            return "No cointegration detected - series move independently"
        elif n_trace == n_eigen and n_trace > 0:
            return f"Strong cointegration detected ({n_trace} cointegrating relations) - series share long-run equilibrium"
        else:
            return f"Mixed results - trace suggests {n_trace}, eigenvalue suggests {n_eigen} cointegrating relations"
    
    def _test_granger_causality(self, data: pd.DataFrame, 
                                value_columns: List[str], 
                                max_lags: int) -> Dict[str, Any]:
        """Test Granger causality between all pairs of series."""
        n_series = len(value_columns)
        granger_results = {}
        
        for i in range(n_series):
            for j in range(n_series):
                if i == j:
                    continue
                
                col_cause = value_columns[i]
                col_effect = value_columns[j]
                pair_name = f"{col_cause}_causes_{col_effect}"
                
                try:
                    # Test if col_cause Granger-causes col_effect
                    test_data = data[[col_effect, col_cause]].dropna()
                    
                    # Granger causality test
                    gc_result = grangercausalitytests(test_data, maxlag=min(max_lags, len(test_data) // 5), verbose=False)
                    
                    # Extract p-values for different lags
                    p_values = {}
                    for lag in range(1, min(max_lags + 1, len(test_data) // 5 + 1)):
                        if lag in gc_result:
                            # Using F-test p-value
                            p_values[lag] = gc_result[lag][0]['ssr_ftest'][1]
                    
                    # Determine if causality exists (at 5% significance level)
                    min_p_value = min(p_values.values()) if p_values else 1.0
                    causes = min_p_value < 0.05
                    best_lag = min(p_values, key=p_values.get) if p_values else None
                    
                    granger_results[pair_name] = {
                        "cause": col_cause,
                        "effect": col_effect,
                        "p_values_by_lag": {int(k): float(v) for k, v in p_values.items()},
                        "min_p_value": float(min_p_value),
                        "granger_causes": causes,
                        "optimal_lag": int(best_lag) if best_lag else None
                    }
                    
                except Exception as e:
                    granger_results[pair_name] = {
                        "cause": col_cause,
                        "effect": col_effect,
                        "error": f"Test failed: {str(e)}"
                    }
        
        # Build causality network
        causality_network = self._build_causality_network(granger_results, value_columns)
        
        return {
            "granger_tests": granger_results,
            "causality_network": causality_network
        }
    
    def _build_causality_network(self, granger_results: Dict, value_columns: List[str]) -> Dict[str, Any]:
        """Build a causality network from Granger test results."""
        network = {col: {"causes": [], "caused_by": []} for col in value_columns}
        
        for pair_name, result in granger_results.items():
            if "error" not in result and result.get("granger_causes", False):
                cause = result["cause"]
                effect = result["effect"]
                network[cause]["causes"].append(effect)
                network[effect]["caused_by"].append(cause)
        
        return network
    
    def _select_var_order(self, data: pd.DataFrame, max_lags: int) -> Dict[str, Any]:
        """Select optimal VAR order using information criteria."""
        try:
            # Fit VAR model and get order selection
            model = VAR(data)
            
            # Limit max_lags to avoid overfitting
            safe_max_lags = min(max_lags, len(data) // 10)
            
            order_selection = model.select_order(maxlags=safe_max_lags)
            
            return {
                "order_selection_performed": True,
                "max_lags_tested": safe_max_lags,
                "selected_orders": {
                    "aic": int(order_selection.aic),
                    "bic": int(order_selection.bic),
                    "fpe": int(order_selection.fpe),
                    "hqic": int(order_selection.hqic)
                },
                "information_criteria_values": {
                    "aic": order_selection.ics['aic'].tolist(),
                    "bic": order_selection.ics['bic'].tolist(),
                    "fpe": order_selection.ics['fpe'].tolist(),
                    "hqic": order_selection.ics['hqic'].tolist()
                },
                "recommended_order": int(order_selection.bic),  # BIC tends to be more conservative
                "recommendation": f"Use VAR({order_selection.bic}) based on BIC criterion"
            }
            
        except Exception as e:
            return {
                "order_selection_performed": False,
                "error": f"VAR order selection failed: {str(e)}",
                "recommendation": "Use default order (1) or try manual selection"
            }
    
    def _generate_recommendations(self, stationarity: Dict, cointegration: Dict,
                                 granger_causality: Dict, var_order: Dict) -> Dict[str, Any]:
        """Generate modeling recommendations based on analysis."""
        recommendations = []
        
        # Stationarity recommendations
        if not stationarity["all_stationary"]:
            non_stationary = stationarity["non_stationary_series"]
            recommendations.append({
                "type": "preprocessing",
                "recommendation": f"Apply differencing to non-stationary series: {non_stationary}",
                "priority": "high",
                "action": "difference_series",
                "affected_series": non_stationary
            })
        
        # Cointegration recommendations
        if cointegration.get("test_performed", False):
            if cointegration.get("is_cointegrated", False):
                n_coint = cointegration["trace_test"]["n_cointegrating_relations"]
                recommendations.append({
                    "type": "model_selection",
                    "recommendation": f"Cointegration detected ({n_coint} relations) - consider using VECM (Vector Error Correction Model) instead of VAR/VARMAX",
                    "priority": "high",
                    "action": "use_vecm"
                })
            else:
                recommendations.append({
                    "type": "model_selection",
                    "recommendation": "No cointegration detected - VAR or VARMAX model is appropriate",
                    "priority": "medium",
                    "action": "use_var_varmax"
                })
        
        # VAR order recommendations
        if var_order.get("order_selection_performed", False):
            recommended_order = var_order["recommended_order"]
            recommendations.append({
                "type": "model_parameters",
                "recommendation": var_order["recommendation"],
                "priority": "high",
                "action": "set_var_order",
                "suggested_order": recommended_order
            })
        
        # Granger causality insights
        causality_network = granger_causality.get("causality_network", {})
        if causality_network:
            # Find the most influential series
            influence_scores = {
                col: len(info["causes"]) 
                for col, info in causality_network.items()
            }
            if max(influence_scores.values()) > 0:
                most_influential = max(influence_scores, key=influence_scores.get)
                recommendations.append({
                    "type": "insight",
                    "recommendation": f"'{most_influential}' appears to be the most influential series (Granger-causes {influence_scores[most_influential]} other series)",
                    "priority": "low",
                    "action": "consider_ordering"
                })
        
        return {
            "recommendations": recommendations,
            "summary": f"Generated {len(recommendations)} recommendations for Vector ARIMA modeling",
            "priority_counts": {
                "high": len([r for r in recommendations if r["priority"] == "high"]),
                "medium": len([r for r in recommendations if r["priority"] == "medium"]),
                "low": len([r for r in recommendations if r["priority"] == "low"])
            }
        }
    
    def get_analysis_results(self) -> Dict[str, Any]:
        """Get the last analysis results."""
        return self.analysis_results
    
    def analyze_single_pair(self, df: pd.DataFrame, col1: str, col2: str, 
                           max_lags: int = 10) -> Dict[str, Any]:
        """
        Analyze relationship between two specific series.
        
        Args:
            df: DataFrame with time series data
            col1: First column name
            col2: Second column name
            max_lags: Maximum lags for tests
            
        Returns:
            Dictionary with pairwise analysis results
        """
        try:
            data = df[[col1, col2]].dropna()
            
            # Cross-correlation
            cross_corr = self._analyze_cross_correlation(data, [col1, col2], max_lags)
            
            # Granger causality (both directions)
            granger = self._test_granger_causality(data, [col1, col2], max_lags)
            
            # Stationarity
            stationarity = self._test_stationarity_all(data, [col1, col2])
            
            return {
                "series_pair": f"{col1}_and_{col2}",
                "correlation": float(data[col1].corr(data[col2])),
                "cross_correlation": cross_corr,
                "granger_causality": granger,
                "stationarity": stationarity
            }
            
        except Exception as e:
            return {"error": f"Pairwise analysis failed: {str(e)}"}

