"""
Vector ARIMA Model Implementation
Provides Vector ARIMA (VARMAX) model fitting and forecasting for multivariate time series.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.varmax import VARMAX
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.stattools import adfuller
import warnings
from typing import Dict, Any, Optional, List, Tuple
import json
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

class VectorARIMAModel:
    """Vector ARIMA model implementation for multivariate time series."""
    
    def __init__(self):
        self.model = None
        self.fitted_model = None
        self.model_params = None
        self.model_metrics = {}
        self.is_fitted = False
        self.last_forecast = None
        self.value_columns = None
    
    def fit(self, df: pd.DataFrame, value_columns: List[str], 
            order: Tuple[int, int] = None, max_p: int = 5, 
            use_var: bool = False) -> Dict[str, Any]:
        """
        Fit Vector ARIMA model with automatic or manual parameter selection.
        
        Args:
            df: DataFrame with time series data
            value_columns: List of column names for multiple time series
            order: Tuple (p, q) for VARMAX order, or None for automatic selection
            max_p: Maximum lag order for automatic selection
            use_var: If True, use VAR model instead of VARMAX
            
        Returns:
            Dictionary containing model fitting results
        """
        try:
            # Validate columns
            for col in value_columns:
                if col not in df.columns:
                    return {"error": f"Column '{col}' not found in DataFrame"}
            
            self.value_columns = value_columns
            data = df[value_columns].dropna()
            
            if len(data) < 10:
                return {"error": "Insufficient data points for Vector ARIMA modeling (minimum 10 required)"}
            
            if len(value_columns) < 2:
                return {"error": "Vector ARIMA requires at least 2 time series. Use ARIMA for univariate series."}
            
            # Determine model order
            if order is None:
                # Automatic order selection using information criteria
                order = self._auto_select_order(data, max_p, use_var)
            
            # Fit the appropriate model
            if use_var:
                # Use VAR model (no MA component)
                p = order[0] if isinstance(order, tuple) else order
                self.fitted_model = VAR(data).fit(maxlags=p)
                model_order = (p, 0)
            else:
                # Use VARMAX model
                if not isinstance(order, tuple) or len(order) != 2:
                    order = (order, 0) if isinstance(order, int) else (1, 0)
                
                self.fitted_model = VARMAX(
                    data,
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                ).fit(disp=False, maxiter=100)
                model_order = order
            
            # Store model information
            self.model_params = {
                "order": model_order,
                "model_type": "VAR" if use_var else "VARMAX",
                "n_series": len(value_columns),
                "series_names": value_columns,
                "aic": float(self.fitted_model.aic),
                "bic": float(self.fitted_model.bic),
                "hqic": float(self.fitted_model.hqic) if hasattr(self.fitted_model, 'hqic') else None,
                "log_likelihood": float(self.fitted_model.llf)
            }
            
            # Calculate model metrics
            self.model_metrics = self._calculate_model_metrics(data)
            
            self.is_fitted = True
            
            # Generate model summary
            model_summary = self._generate_model_summary()
            
            return {
                "success": True,
                "model_params": self.model_params,
                "model_metrics": self.model_metrics,
                "model_summary": model_summary,
                "fitted_timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Vector ARIMA model fitting failed: {str(e)}",
                "suggestion": "Try different parameter ranges, use VAR instead of VARMAX, or check data quality"
            }
    
    def _auto_select_order(self, data: pd.DataFrame, max_p: int, use_var: bool) -> Tuple[int, int]:
        """Automatically select optimal model order using information criteria."""
        best_aic = np.inf
        best_order = (1, 0)
        
        try:
            if use_var:
                # For VAR, only select p
                for p in range(1, min(max_p + 1, len(data) // 4)):
                    try:
                        model = VAR(data).fit(maxlags=p)
                        if model.aic < best_aic:
                            best_aic = model.aic
                            best_order = (p, 0)
                    except:
                        continue
            else:
                # For VARMAX, select both p and q (limited search for efficiency)
                for p in range(1, min(max_p + 1, 4)):
                    for q in range(0, min(3, p + 1)):
                        try:
                            model = VARMAX(data, order=(p, q)).fit(disp=False, maxiter=50)
                            if model.aic < best_aic:
                                best_aic = model.aic
                                best_order = (p, q)
                        except:
                            continue
            
            return best_order
        except Exception as e:
            # Return default order if automatic selection fails
            return (1, 0)
    
    def _calculate_model_metrics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate model performance metrics for each series."""
        if not self.fitted_model:
            return {}
        
        try:
            # Get fitted values
            fitted_values = self.fitted_model.fittedvalues
            
            # Align data and fitted values
            aligned_data = data.iloc[-len(fitted_values):]
            
            metrics_by_series = {}
            
            for col in self.value_columns:
                series = aligned_data[col]
                fitted = fitted_values[col]
                
                # Calculate residuals
                residuals = series - fitted
                
                # Basic metrics
                mse = np.mean(residuals**2)
                rmse = np.sqrt(mse)
                mae = np.mean(np.abs(residuals))
                
                # Avoid division by zero in MAPE
                non_zero_mask = series != 0
                if non_zero_mask.sum() > 0:
                    mape = np.mean(np.abs(residuals[non_zero_mask] / series[non_zero_mask])) * 100
                else:
                    mape = np.nan
                
                # R-squared
                ss_res = np.sum(residuals**2)
                ss_tot = np.sum((series - series.mean())**2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
                
                metrics_by_series[col] = {
                    "mse": float(mse),
                    "rmse": float(rmse),
                    "mae": float(mae),
                    "mape": float(mape) if not np.isnan(mape) else None,
                    "r_squared": float(r_squared)
                }
            
            # Calculate overall metrics
            all_residuals = (aligned_data - fitted_values).values.flatten()
            overall_rmse = np.sqrt(np.mean(all_residuals**2))
            overall_mae = np.mean(np.abs(all_residuals))
            
            return {
                "by_series": metrics_by_series,
                "overall": {
                    "rmse": float(overall_rmse),
                    "mae": float(overall_mae)
                }
            }
        except Exception as e:
            return {"error": f"Metrics calculation failed: {str(e)}"}
    
    def _generate_model_summary(self) -> Dict[str, Any]:
        """Generate a comprehensive model summary."""
        if not self.fitted_model:
            return {}
        
        try:
            # Get model summary as text
            summary_text = str(self.fitted_model.summary())
            
            # Extract key information
            summary_info = {
                "model_type": f"{self.model_params['model_type']}{self.model_params['order']}",
                "n_series": self.model_params["n_series"],
                "series_names": self.model_params["series_names"],
                "aic": self.model_params["aic"],
                "bic": self.model_params["bic"],
                "log_likelihood": self.model_params["log_likelihood"],
                "summary_text": summary_text
            }
            
            return summary_info
        except Exception as e:
            return {"error": f"Summary generation failed: {str(e)}"}
    
    def forecast(self, periods: int, confidence_level: float = 0.95) -> Dict[str, Any]:
        """
        Generate forecasts using the fitted Vector ARIMA model.
        
        Args:
            periods: Number of periods to forecast
            confidence_level: Confidence level for prediction intervals
            
        Returns:
            Dictionary containing forecast results for all series
        """
        if not self.is_fitted or not self.fitted_model:
            return {"error": "Model not fitted. Please fit the model first."}
        
        try:
            # Generate forecast
            if self.model_params["model_type"] == "VAR":
                forecast_result = self.fitted_model.forecast(
                    self.fitted_model.endog[-self.fitted_model.k_ar:],
                    steps=periods
                )
                # VAR doesn't provide confidence intervals directly, estimate them
                forecast_mean = pd.DataFrame(
                    forecast_result,
                    columns=self.value_columns
                )
                # Estimate standard errors from residuals
                resid_cov = np.cov(self.fitted_model.resid.T)
                std_errors = np.sqrt(np.diag(resid_cov))
                
                # Create simple confidence intervals
                z_score = 1.96 if confidence_level == 0.95 else 2.576
                forecast_ci = {}
                for i, col in enumerate(self.value_columns):
                    lower = forecast_mean[col] - z_score * std_errors[i]
                    upper = forecast_mean[col] + z_score * std_errors[i]
                    forecast_ci[col] = pd.DataFrame({
                        'lower': lower,
                        'upper': upper
                    })
            else:
                # VARMAX provides forecast method
                forecast_obj = self.fitted_model.get_forecast(steps=periods)
                forecast_mean = forecast_obj.predicted_mean
                forecast_ci_array = forecast_obj.conf_int(alpha=1-confidence_level)
                
                # Parse confidence intervals
                forecast_ci = {}
                for i, col in enumerate(self.value_columns):
                    lower_col = f'{col}_lower'
                    upper_col = f'{col}_upper'
                    if lower_col in forecast_ci_array.columns:
                        forecast_ci[col] = pd.DataFrame({
                            'lower': forecast_ci_array[lower_col],
                            'upper': forecast_ci_array[upper_col]
                        })
                    else:
                        # Fallback if column naming is different
                        forecast_ci[col] = pd.DataFrame({
                            'lower': forecast_ci_array.iloc[:, i*2],
                            'upper': forecast_ci_array.iloc[:, i*2+1]
                        })
            
            # Create forecast dates
            last_date = self.fitted_model.data.dates[-1] if hasattr(self.fitted_model.data, 'dates') and self.fitted_model.data.dates is not None else None
            if last_date is None:
                # Fallback to simple integer indexing
                forecast_dates = list(range(len(self.fitted_model.fittedvalues), 
                                         len(self.fitted_model.fittedvalues) + periods))
            else:
                # Generate proper dates
                try:
                    if hasattr(last_date, 'freq') and last_date.freq:
                        freq = last_date.freq
                    else:
                        freq = 'D'  # Default to daily
                    
                    forecast_dates = pd.date_range(
                        start=last_date + pd.tseries.frequencies.to_offset(freq),
                        periods=periods,
                        freq=freq
                    )
                except Exception:
                    # Fallback to integer indexing if date generation fails
                    forecast_dates = list(range(len(self.fitted_model.fittedvalues), 
                                             len(self.fitted_model.fittedvalues) + periods))
            
            # Prepare forecast data by series
            forecast_by_series = {}
            for col in self.value_columns:
                series_forecast = []
                for i in range(periods):
                    series_forecast.append({
                        "date": forecast_dates[i].isoformat() if hasattr(forecast_dates[i], 'isoformat') else str(forecast_dates[i]),
                        "forecast": float(forecast_mean[col].iloc[i]),
                        "lower_bound": float(forecast_ci[col]['lower'].iloc[i]),
                        "upper_bound": float(forecast_ci[col]['upper'].iloc[i]),
                        "confidence_level": confidence_level
                    })
                forecast_by_series[col] = series_forecast
            
            # Store forecast for later use
            self.last_forecast = {
                "forecast_by_series": forecast_by_series,
                "periods": periods,
                "confidence_level": confidence_level,
                "forecast_timestamp": datetime.now().isoformat()
            }
            
            # Calculate summary statistics
            forecast_summary = {}
            for col in self.value_columns:
                forecast_summary[col] = {
                    "mean_forecast": float(forecast_mean[col].mean()),
                    "forecast_std": float(forecast_mean[col].std()),
                    "min_forecast": float(forecast_mean[col].min()),
                    "max_forecast": float(forecast_mean[col].max())
                }
            
            return {
                "success": True,
                "forecast_by_series": forecast_by_series,
                "model_info": {
                    "order": self.model_params["order"],
                    "model_type": self.model_params["model_type"],
                    "aic": self.model_params["aic"],
                    "n_series": self.model_params["n_series"]
                },
                "forecast_summary": {
                    "periods": periods,
                    "confidence_level": confidence_level,
                    "by_series": forecast_summary
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Forecast generation failed: {str(e)}"
            }
    
    def get_model_metrics(self) -> Dict[str, Any]:
        """Get current model metrics."""
        return self.model_metrics
    
    def get_model_params(self) -> Dict[str, Any]:
        """Get current model parameters."""
        return self.model_params or {}
    
    def get_last_forecast(self) -> Optional[Dict[str, Any]]:
        """Get the last generated forecast."""
        return self.last_forecast
    
    def reset(self):
        """Reset the model to initial state."""
        self.model = None
        self.fitted_model = None
        self.model_params = None
        self.model_metrics = {}
        self.is_fitted = False
        self.last_forecast = None
        self.value_columns = None
    
    def validate_data(self, df: pd.DataFrame, value_columns: List[str]) -> Dict[str, Any]:
        """Validate input data for Vector ARIMA modeling."""
        issues = []
        warnings = []
        
        # Check columns exist
        for col in value_columns:
            if col not in df.columns:
                issues.append(f"Column '{col}' not found in DataFrame")
        
        if len(issues) > 0:
            return {
                "valid": False,
                "issues": issues,
                "warnings": warnings,
                "data_points": len(df),
                "n_series": len(value_columns)
            }
        
        # Check minimum number of series
        if len(value_columns) < 2:
            issues.append("At least 2 time series required for Vector ARIMA")
        
        # Check data length
        if len(df) < 10:
            issues.append("Insufficient data points (minimum 10 required)")
        elif len(df) < 50:
            warnings.append("Limited data points - model may be less reliable")
        
        # Check for missing values
        missing_info = {}
        for col in value_columns:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                missing_info[col] = int(missing_count)
        
        if missing_info:
            issues.append(f"Missing values detected: {missing_info}")
        
        # Check for constant values
        for col in value_columns:
            if df[col].nunique() == 1:
                issues.append(f"Constant values detected in '{col}' - no variation")
        
        # Check for stationarity in each series
        non_stationary_series = []
        for col in value_columns:
            try:
                adf_result = adfuller(df[col].dropna())
                if adf_result[1] > 0.05:
                    non_stationary_series.append(col)
            except:
                pass
        
        if non_stationary_series:
            warnings.append(f"Non-stationary series detected: {non_stationary_series}")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "data_points": len(df),
            "n_series": len(value_columns),
            "missing_values": missing_info if missing_info else None
        }

