#!/usr/bin/env python3
"""
Test script for the Time Series Forecasting MCP Server
Tests the data analysis and ARIMA modeling functionality.
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os

# Add src to path
sys.path.append('src')

from market_forecaster.data_analysis import TimeSeriesAnalyzer
from market_forecaster.arima_model import ARIMAModel

def create_sample_data(save_to_csv=False):
    """Create sample time series data for testing."""
    # Generate sample data with trend and seasonality
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    
    # Create trend and seasonal components
    trend = np.linspace(100, 200, len(dates))
    seasonal = 10 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)
    noise = np.random.normal(0, 5, len(dates))
    
    # Combine components
    values = trend + seasonal + noise
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'value': values
    })
    
    # Optionally save to CSV for testing
    if save_to_csv:
        test_csv_path = 'data/test_sample.csv'
        os.makedirs('data', exist_ok=True)
        df.to_csv(test_csv_path, index=False)
        print(f"Sample data saved to {test_csv_path}")
    
    return df

def test_time_series_analyzer():
    """Test the TimeSeriesAnalyzer class."""
    print("="*60)
    print("Testing TimeSeriesAnalyzer...")
    print("="*60)
    
    # Create sample data
    df = create_sample_data()
    
    # Initialize analyzer
    analyzer = TimeSeriesAnalyzer()
    
    # Perform analysis
    results = analyzer.analyze(df, 'value', frequency='D')
    
    # Display results
    print("\n1. Basic Information:")
    print(f"   Data points: {results['basic_info']['data_points']}")
    print(f"   Mean: {results['basic_info']['value_statistics']['mean']:.2f}")
    print(f"   Std: {results['basic_info']['value_statistics']['std']:.2f}")
    
    print("\n2. Stationarity Tests:")
    print(f"   ADF test p-value: {results['stationarity']['adf_test']['p_value']:.4f}")
    print(f"   Is stationary (ADF): {results['stationarity']['adf_test']['is_stationary']}")
    print(f"   Conclusion: {results['stationarity']['conclusion']}")
    
    print("\n3. ACF/PACF Analysis:")
    print(f"   Significant ACF lags: {results['acf_pacf']['significant_acf_lags'][:5]}")
    print(f"   Significant PACF lags: {results['acf_pacf']['significant_pacf_lags'][:5]}")
    print(f"   ACF pattern: {results['acf_pacf']['acf_pattern']}")
    
    print("\n4. Suggested ARIMA orders:")
    for suggestion in results['acf_pacf']['suggested_arima_orders']['suggestions']:
        print(f"   ARIMA({suggestion['p']},{suggestion['d']},{suggestion['q']}) - {suggestion['reason']}")
    
    print("\n5. Data Quality:")
    print(f"   Missing values: {results['data_quality']['missing_values']}")
    print(f"   Outliers count: {results['data_quality']['outliers_count']}")
    print(f"   Outlier percentage: {results['data_quality']['outlier_percentage']:.2f}%")
    
    print("\n6. Recommendations:")
    for rec in results['recommendations']['recommendations']:
        print(f"   [{rec['priority'].upper()}] {rec['recommendation']}")
    
    print("\n" + "="*60 + "\n")
    return results

def test_arima_model():
    """Test the ARIMAModel class."""
    print("="*60)
    print("Testing ARIMAModel - Fitting...")
    print("="*60)
    
    # Create sample data
    df = create_sample_data()
    
    # Initialize ARIMA model
    arima = ARIMAModel()
    
    # Validate data
    print("\n1. Data Validation:")
    validation = arima.validate_data(df, 'value')
    print(f"   Valid: {validation['valid']}")
    print(f"   Data points: {validation['data_points']}")
    print(f"   Missing values: {validation['missing_values']}")
    if validation['warnings']:
        print(f"   Warnings: {validation['warnings']}")
    if validation['issues']:
        print(f"   Issues: {validation['issues']}")
    
    # Fit ARIMA model
    print("\n2. Fitting ARIMA Model:")
    fit_results = arima.fit(df, 'value', max_p=3, max_d=2, max_q=3, seasonal=False)
    
    if fit_results.get('success'):
        print(f"   Model fitted successfully!")
        print(f"   Order: {fit_results['model_params']['order']}")
        print(f"   AIC: {fit_results['model_params']['aic']:.2f}")
        print(f"   BIC: {fit_results['model_params']['bic']:.2f}")
        print(f"   RMSE: {fit_results['model_metrics']['rmse']:.2f}")
        print(f"   R-squared: {fit_results['model_metrics']['r_squared']:.4f}")
        print(f"   MAE: {fit_results['model_metrics']['mae']:.2f}")
    else:
        print(f"   Error: {fit_results.get('error')}")
        return None
    
    print("\n" + "="*60 + "\n")
    return arima, fit_results

def test_arima_forecast():
    """Test ARIMA forecasting."""
    print("="*60)
    print("Testing ARIMAModel - Forecasting...")
    print("="*60)
    
    # First fit a model
    df = create_sample_data()
    arima = ARIMAModel()
    fit_results = arima.fit(df, 'value', max_p=3, max_d=2, max_q=3, seasonal=False)
    
    if not fit_results.get('success'):
        print(f"Model fitting failed: {fit_results.get('error')}")
        return None
    
    print(f"\nModel fitted with order: {fit_results['model_params']['order']}")
    
    # Generate forecast
    print("\n1. Generating 30-day Forecast:")
    forecast_results = arima.forecast(periods=30, confidence_level=0.95)
    
    if forecast_results.get('success'):
        print(f"   Forecast generated successfully!")
        print(f"   Periods: {forecast_results['forecast_summary']['periods']}")
        print(f"   Mean forecast: {forecast_results['forecast_summary']['mean_forecast']:.2f}")
        print(f"   Forecast std: {forecast_results['forecast_summary']['forecast_std']:.2f}")
        print(f"   Model R²: {forecast_results['model_info']['r_squared']:.4f}")
        
        print("\n2. First 5 Forecast Values:")
        for i, item in enumerate(forecast_results['forecast_data'][:5]):
            print(f"   Period {i+1}: {item['forecast']:.2f} "
                  f"[{item['lower_bound']:.2f}, {item['upper_bound']:.2f}]")
        
        print(f"\n3. Last 5 Forecast Values:")
        for i, item in enumerate(forecast_results['forecast_data'][-5:], 26):
            print(f"   Period {i}: {item['forecast']:.2f} "
                  f"[{item['lower_bound']:.2f}, {item['upper_bound']:.2f}]")
    else:
        print(f"   Error: {forecast_results.get('error')}")
    
    print("\n" + "="*60 + "\n")
    return forecast_results

def test_seasonal_arima():
    """Test Seasonal ARIMA (SARIMA) model."""
    print("="*60)
    print("Testing Seasonal ARIMA (SARIMA)...")
    print("="*60)
    
    # Create sample data with stronger seasonality
    dates = pd.date_range(start='2018-01-01', end='2023-12-31', freq='M')
    trend = np.linspace(100, 200, len(dates))
    seasonal = 20 * np.sin(2 * np.pi * np.arange(len(dates)) / 12)  # Monthly seasonality
    noise = np.random.normal(0, 3, len(dates))
    values = trend + seasonal + noise
    
    df = pd.DataFrame({
        'date': dates,
        'value': values
    })
    
    # Fit seasonal ARIMA
    arima = ARIMAModel()
    print("\n1. Fitting Seasonal ARIMA Model:")
    fit_results = arima.fit(df, 'value', max_p=2, max_d=1, max_q=2, seasonal=True)
    
    if fit_results.get('success'):
        print(f"   SARIMA fitted successfully!")
        print(f"   Order: {fit_results['model_params']['order']}")
        print(f"   Seasonal Order: {fit_results['model_params']['seasonal_order']}")
        print(f"   AIC: {fit_results['model_params']['aic']:.2f}")
        print(f"   R-squared: {fit_results['model_metrics']['r_squared']:.4f}")
        
        # Forecast
        print("\n2. Generating 12-month Forecast:")
        forecast_results = arima.forecast(periods=12, confidence_level=0.95)
        
        if forecast_results.get('success'):
            print(f"   Mean forecast: {forecast_results['forecast_summary']['mean_forecast']:.2f}")
            print("\n   Forecast values:")
            for i, item in enumerate(forecast_results['forecast_data'], 1):
                print(f"   Month {i}: {item['forecast']:.2f} "
                      f"[{item['lower_bound']:.2f}, {item['upper_bound']:.2f}]")
    else:
        print(f"   Error: {fit_results.get('error')}")
    
    print("\n" + "="*60 + "\n")

def test_csv_workflow():
    """Test the complete workflow with CSV file."""
    print("="*60)
    print("Testing Complete CSV Workflow...")
    print("="*60)
    
    # Create and save sample data
    csv_path = 'data/test_sample.csv'
    df = create_sample_data(save_to_csv=True)
    
    # Load from CSV
    print(f"\n1. Loading data from {csv_path}")
    df_loaded = pd.read_csv(csv_path)
    print(f"   Loaded {len(df_loaded)} records")
    
    # Analyze
    print("\n2. Running Analysis...")
    analyzer = TimeSeriesAnalyzer()
    analysis_results = analyzer.analyze(df_loaded, 'value', frequency='D')
    print(f"   Analysis completed: {analysis_results['basic_info']['data_points']} data points analyzed")
    
    # Fit ARIMA
    print("\n3. Fitting ARIMA Model...")
    arima = ARIMAModel()
    fit_results = arima.fit(df_loaded, 'value', max_p=3, max_d=2, max_q=3, seasonal=False)
    if fit_results.get('success'):
        print(f"   Model: ARIMA{fit_results['model_params']['order']}")
        print(f"   AIC: {fit_results['model_params']['aic']:.2f}")
    
    # Forecast
    print("\n4. Generating Forecast...")
    forecast_results = arima.forecast(periods=30)
    if forecast_results.get('success'):
        print(f"   30-period forecast generated")
        print(f"   Mean forecast: {forecast_results['forecast_summary']['mean_forecast']:.2f}")
    
    print("\n" + "="*60 + "\n")

def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("STARTING TIME SERIES FORECASTING TESTS")
    print("="*60 + "\n")
    
    try:
        # Test 1: Time Series Analyzer
        test_time_series_analyzer()
        
        # Test 2: ARIMA Model Fitting
        test_arima_model()
        
        # Test 3: ARIMA Forecasting
        test_arima_forecast()
        
        # Test 4: Seasonal ARIMA
        test_seasonal_arima()
        
        # Test 5: Complete CSV Workflow
        test_csv_workflow()
        
        print("="*60)
        print("ALL TESTS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
    except Exception as e:
        print("\n" + "="*60)
        print("TEST FAILED!")
        print("="*60)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
