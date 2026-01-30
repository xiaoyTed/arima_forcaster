# test analyze_time_series from run.py

import asyncio
from market_forecaster.run import analyze_time_series

async def test_analyze_time_series():
    """Test function for analyze_time_series with proper async handling."""
    try:
        print("Starting analysis...")
        result = await analyze_time_series(data_path='data/tmpnqvgcxd9.csv', frequency='MS')
        print("Analysis completed successfully!")
        print("\n" + "="*50)
        print("Results:")
        print("="*50)
        print(result)
        return result
    except Exception as e:
        print(f"Error occurred: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    # Run the async function
    asyncio.run(test_analyze_time_series())
