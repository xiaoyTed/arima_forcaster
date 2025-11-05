"""
ARIMA Model Implementation
Provides ARIMA model fitting, parameter selection, and forecasting capabilities.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from pmdarima import auto_arima
import warnings
from typing import Dict, Any, Optional, Tuple
import json
from datetime import datetime, timedelta
import pickle
import os

from .daily_logger import create_daily_logger
logger = create_daily_logger(name="arima_model", log_dir="logs", level="DEBUG", max_days=7)

warnings.filterwarnings('ignore')

class ARIMAModel:
    """ARIMA model implementation with automatic parameter selection."""
    
    def __init__(self):
        self.model = None
        self.fitted_model = None
        self.model_params = None
        self.model_metrics = {}
        self.is_fitted = False
        self.last_forecast = None
    
    def fit(self, df: pd.DataFrame, value_column: str, max_p: int = 5, 
            max_d: int = 2, max_q: int = 5, seasonal: bool = False) -> Dict[str, Any]:
        """
        Fit ARIMA model with automatic parameter selection.
        
        Args:
            df: DataFrame with time series data
            value_column: Name of the value column
            max_p: Maximum AR order
            max_d: Maximum differencing order
            max_q: Maximum MA order
            seasonal: Whether to use seasonal ARIMA
            
        Returns:
            Dictionary containing model fitting results
        """
        try:
            series = df[value_column].dropna()
            
            if len(series) < 10:
                return {"error": "Insufficient data points for ARIMA modeling (minimum 10 required)"}
            
            # Use auto_arima for parameter selection
            auto_model = auto_arima(
                series,
                start_p=0, start_q=0,
                max_p=max_p, max_d=max_d, max_q=max_q,
                seasonal=seasonal,
                stepwise=True,
                suppress_warnings=True,
                error_action='ignore',
                trace=False
            )
            
            # Get the best parameters
            order = auto_model.order
            seasonal_order = auto_model.seasonal_order if seasonal else None
            
            # Fit the model
            if seasonal and seasonal_order != (0, 0, 0, 0):
                self.fitted_model = SARIMAX(
                    series,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                ).fit(disp=False)
            else:
                self.fitted_model = ARIMA(series, order=order).fit()
            
            # Store model information
            self.model_params = {
                "order": order,
                "seasonal_order": seasonal_order,
                "aic": float(self.fitted_model.aic),
                "bic": float(self.fitted_model.bic),
                "hqic": float(self.fitted_model.hqic),
                "log_likelihood": float(self.fitted_model.llf)
            }
            
            # Calculate model metrics
            self.model_metrics = self._calculate_model_metrics(series)
            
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
                "error": f"ARIMA model fitting failed: {str(e)}",
                "suggestion": "Try different parameter ranges or check data quality"
            }
    
    def _calculate_model_metrics(self, series: pd.Series) -> Dict[str, Any]:
        """Calculate model performance metrics."""
        if not self.fitted_model:
            return {}
        
        try:
            # Get fitted values
            fitted_values = self.fitted_model.fittedvalues
            
            # Calculate residuals
            residuals = series - fitted_values
            
            # Basic metrics
            mse = np.mean(residuals**2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(residuals))
            mape = np.mean(np.abs(residuals / series)) * 100
            
            # R-squared
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((series - series.mean())**2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
            
            # Ljung-Box test for residuals
            try:
                lb_result = acorr_ljungbox(residuals, lags=10, return_df=True)
                ljung_box_p = lb_result['lb_pvalue'].iloc[-1]
            except:
                ljung_box_p = np.nan
            
            return {
                "mse": float(mse),
                "rmse": float(rmse),
                "mae": float(mae),
                "mape": float(mape),
                "r_squared": float(r_squared),
                "ljung_box_p_value": float(ljung_box_p),
                "residuals_autocorrelation": ljung_box_p < 0.05 if not np.isnan(ljung_box_p) else None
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
                "model_type": "ARIMA" + str(self.model_params["order"]),
                "aic": self.model_params["aic"],
                "bic": self.model_params["bic"],
                "log_likelihood": self.model_params["log_likelihood"],
                "summary_text": summary_text,
                "parameter_significance": self._check_parameter_significance()
            }
            
            return summary_info
        except Exception as e:
            return {"error": f"Summary generation failed: {str(e)}"}
    
    def _check_parameter_significance(self) -> Dict[str, Any]:
        """Check significance of model parameters."""
        if not self.fitted_model:
            return {}
        
        try:
            pvalues = self.fitted_model.pvalues
            significant_params = {}
            
            for param, pval in pvalues.items():
                significant_params[param] = {
                    "p_value": float(pval),
                    "significant": pval < 0.05,
                    "coefficient": float(self.fitted_model.params[param])
                }
            
            return significant_params
        except Exception as e:
            return {"error": f"Parameter significance check failed: {str(e)}"}
    
    def forecast(self, periods: int, confidence_level: float = 0.95, frequency: str = 'M') -> Dict[str, Any]:
        """
        Generate forecasts using the fitted ARIMA model.
        
        Args:
            periods: Number of periods to forecast
            confidence_level: Confidence level for prediction intervals
            frequency: Frequency for forecast dates (default: 'M' for monthly).
                      Common options: 'D' (daily), 'W' (weekly), 'M' (month end),
                      'MS' (month start), 'Q' (quarter end), 'Y' (year end)
            
        Returns:
            Dictionary containing forecast results
        """
        if not self.is_fitted or not self.fitted_model:
            logger.error("Model not fitted. Please fit the model first.")
            return {"error": "Model not fitted. Please fit the model first."}
        
        try:
            # Generate forecast
            forecast_result = self.fitted_model.get_forecast(steps=periods)
            forecast_mean = forecast_result.predicted_mean
            forecast_ci = forecast_result.conf_int(alpha=1-confidence_level)
            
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
                        freq = frequency  # Use provided frequency parameter
                    
                    forecast_dates = pd.date_range(
                        start=last_date + pd.tseries.frequencies.to_offset(freq),
                        periods=periods,
                        freq=freq
                    )
                except Exception:
                    # Fallback to integer indexing if date generation fails
                    forecast_dates = list(range(len(self.fitted_model.fittedvalues), 
                                             len(self.fitted_model.fittedvalues) + periods))
            
            # Prepare forecast data
            forecast_data = []
            for i in range(periods):
                forecast_data.append({
                    "date": forecast_dates[i].isoformat() if hasattr(forecast_dates[i], 'isoformat') else str(forecast_dates[i]),
                    "forecast": float(forecast_mean.iloc[i]),
                    "lower_bound": float(forecast_ci.iloc[i, 0]),
                    "upper_bound": float(forecast_ci.iloc[i, 1]),
                    "confidence_level": confidence_level
                })
            
            # Store forecast for later use
            self.last_forecast = {
                "forecast_data": forecast_data,
                "periods": periods,
                "confidence_level": confidence_level,
                "frequency": frequency,
                "forecast_timestamp": datetime.now().isoformat()
            }

            logger.debug(f"Forecast generated for {periods} periods with frequency {frequency} and confidence level {confidence_level}")
            
            return {
                "success": True,
                "forecast_data": forecast_data,
                "model_info": {
                    "order": self.model_params["order"],
                    "aic": self.model_params["aic"],
                    "r_squared": self.model_metrics.get("r_squared", None)
                },
                "forecast_summary": {
                    "periods": periods,
                    "confidence_level": confidence_level,
                    "frequency": frequency,
                    "mean_forecast": float(forecast_mean.mean()),
                    "forecast_std": float(forecast_mean.std())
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
    
    def save_model(self, filepath: str = "fitted_arima_model.pkl") -> Dict[str, Any]:
        """Save the fitted model to disk."""
        if not self.is_fitted or not self.fitted_model:
            return {"success": False, "error": "No fitted model to save"}
        
        try:
            model_data = {
                'fitted_model': self.fitted_model,
                'model_params': self.model_params,
                'model_metrics': self.model_metrics,
                'last_forecast': self.last_forecast
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.debug(f"Model saved to {filepath}")
            return {
                "success": True,
                "filepath": filepath,
                "message": "Model saved successfully"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to save model: {str(e)}"
            }
    
    def load_model(self, filepath: str = "fitted_arima_model.pkl") -> Dict[str, Any]:
        """Load a fitted model from disk."""
        try:
            if not os.path.exists(filepath):
                return {
                    "success": False,
                    "error": f"Model file not found: {filepath}"
                }
            
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            logger.debug(f"Model loaded from {filepath}")

            self.fitted_model = model_data['fitted_model']
            self.model_params = model_data['model_params']
            self.model_metrics = model_data['model_metrics']
            self.last_forecast = model_data.get('last_forecast')
            self.is_fitted = True
            
            return {
                "success": True,
                "message": "Model loaded successfully",
                "model_params": self.model_params
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to load model: {str(e)}"
            }
    
    def validate_data(self, df: pd.DataFrame, value_column: str) -> Dict[str, Any]:
        """Validate input data for ARIMA modeling."""
        issues = []
        warnings = []
        
        # Check data length
        if len(df) < 10:
            issues.append("Insufficient data points (minimum 10 required)")
        elif len(df) < 50:
            warnings.append("Limited data points - model may be less reliable")
        
        # Check for missing values
        missing_count = df[value_column].isnull().sum()
        if missing_count > 0:
            issues.append(f"Missing values detected: {missing_count}")
        
        # Check for constant values
        if df[value_column].nunique() == 1:
            issues.append("Constant values detected - no variation in data")
        
        # Check for stationarity
        try:
            adf_result = adfuller(df[value_column].dropna())
            if adf_result[1] > 0.05:
                warnings.append("Data appears non-stationary - differencing may be needed")
        except:
            warnings.append("Unable to test stationarity")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "data_points": len(df),
            "missing_values": int(missing_count)
        }
