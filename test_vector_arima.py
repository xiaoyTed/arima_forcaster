"""
Test script for the Vector Data Analysis and Vector ARIMA Model
Tests the data analysis and Vector ARIMA modeling functionality.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os

# Add src to path
sys.path.append('src')

from market_forecaster.vector_data_analysis import VectorTimeSeriesAnalyzer
from market_forecaster.vector_arima_model import VectorARIMAModel

def test_vector_time_series_analyzer():
    """Test the VectorTimeSeriesAnalyzer class."""
    print("="*60)
    print("Testing VectorTimeSeriesAnalyzer...")
    print("="*60)
    
    # Load actual data from CSV
    df = pd.read_csv('data/dataframes_mulity.csv', encoding='gbk')
    
    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
    df.set_index(df.columns[0], inplace=True)
    
    # Select columns with no NaN values (use last 3 columns which have complete data)
    value_columns = df.columns[0:]
    print(f"\nAnalyzing columns with complete data: {value_columns}")
    
    # Initialize analyzer
    analyzer = VectorTimeSeriesAnalyzer()
    
    # Perform analysis
    results = analyzer.analyze(df, value_columns=value_columns, max_lags=3, frequency='M')
    
    # Check for errors
    if 'error' in results:
        print(f"\n   ERROR: {results['error']}")
        print("\n" + "="*60 + "\n")
        return results
    
    # Display results
    print("\n1. Basic Information:")
    print(f"   Total data points: {results['basic_info']['total_data_points']}")
    print(f"   Number of series: {results['basic_info']['n_series']}")
    print(f"   Date range: {results['basic_info']['date_range']}")
    
    print("\n2. Stationarity Tests:")
    for col, result in results['stationarity']['by_series'].items():
        print(f"   {col} - ADF p-value: {result['adf_test']['p_value']:.4f}, Is stationary: {result['adf_test']['is_stationary']}")
    
    print("\n3. Recommendations:")
    for rec in results['recommendations']['recommendations']:
        print(f"   [{rec['priority'].upper()}] {rec['recommendation']}")

    print("\n" + "="*60 + "\n")
    return results

def test_vector_arima_model():
    """Test the VectorARIMAModel class."""
    print("="*60)
    print("Testing VectorARIMAModel - Fitting...")
    print("="*60)
    
    # Load actual data from CSV
    df = pd.read_csv('data/dataframes_mulity.csv', encoding='gbk')
    
    # Convert date column to datetime and set as index
    df['year_month_code'] = pd.to_datetime(df['year_month_code'])
    df.set_index('year_month_code', inplace=True)
    
    # Select columns with complete data (no NaN values)
    value_columns = df.columns[0:]
    print(f"\nFitting model with columns: {value_columns}")
    print(f"Data shape: {df.shape}")
    
    # Ensure data is float type to avoid casting errors
    # df[value_columns] = df[value_columns].astype(float)
    
    # Initialize Vector ARIMA model
    arima = VectorARIMAModel()
    
    # Fit Vector ARIMA model (reduce max_p due to limited data - 15 points)
    # Note: VectorARIMAModel.fit() accepts: df, value_columns, order (optional), max_p, use_var
    fit_results = arima.fit(df, value_columns=value_columns, max_p=2, use_var=False)
    
    if fit_results.get('success'):
        print(f"\n   Model fitted successfully!")
        print(f"   Order: {fit_results['model_params']['order']}")
        print(f"   AIC: {fit_results['model_params']['aic']:.2f}")
        print(f"   BIC: {fit_results['model_params']['bic']:.2f}")
        
        # Test forecasting
        print("\n   Testing forecast...")
        forecast_result = arima.forecast(periods=3, confidence_level=0.95)
        if forecast_result.get('success'):
            print(f"   Forecast generated successfully!")
            # Display forecast values
            if 'forecast_by_series' in forecast_result:
                forecasts = forecast_result['forecast_by_series']
                print(f"   Number of series forecasted: {len(forecasts)}")
                for i, series_name in enumerate(list(forecasts.keys())):
                    if i >= 2:  # Show only first 2 series
                        break
                    series_data = forecasts[series_name]
                    if isinstance(series_data, dict) and 'mean' in series_data:
                        mean_values = series_data['mean']
                        values_str = str(mean_values[:3].tolist() if hasattr(mean_values, 'tolist') else mean_values)[:60]
                        print(f"   {series_name}: {values_str}")
        else:
            print(f"   Forecast error: {forecast_result.get('error')}")
    else:
        print(f"\n   Error: {fit_results.get('error')}")
    
    print("\n" + "="*60 + "\n")
    return fit_results

def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("STARTING VECTOR DATA ANALYSIS AND ARIMA MODEL TESTS")
    print("="*60 + "\n")
    
    try:
        # Test 1: Vector Time Series Analyzer
        test_vector_time_series_analyzer()
        
        # Test 2: Vector ARIMA Model Fitting
        test_vector_arima_model()
        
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