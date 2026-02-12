#!/usr/bin/env python3
"""
Quick test script for the Stock Market Dataset loader.

This script demonstrates how to use the stock market dataset loader
and verifies the data transformation works correctly.
"""

import sys
from pathlib import Path


def test_loader_without_data():
    """Test that the loader provides helpful error messages when data is missing."""
    print("Testing loader without data...")
    
    from src.utils.data.load_stock_market_dataset import load_stock_market_data
    
    try:
        df = load_stock_market_data(
            data_dir="data/stock_market_dataset_test",
            auto_download=False
        )
        print("❌ Expected FileNotFoundError but got data instead")
        return False
    except FileNotFoundError as e:
        print("✅ Loader correctly raises FileNotFoundError when data is missing")
        print(f"   Error message: {e}")
        return True


def test_loader_with_mock_data():
    """Test the loader with mock CSV data."""
    import pandas as pd
    import tempfile
    from pathlib import Path
    
    print("\nTesting loader with mock data...")
    
    # Create temporary directory with mock stock data
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        
        # Create a mock CSV file for AAPL
        mock_data = pd.DataFrame({
            'Date': ['2020-01-02', '2020-01-03', '2020-01-06'],
            'Open': [74.06, 74.29, 73.45],
            'High': [75.15, 75.14, 74.99],
            'Low': [73.80, 74.13, 73.19],
            'Close': [75.09, 74.36, 74.95],
            'Volume': [135480400, 146322800, 118387200]
        })
        
        csv_path = tmpdir_path / "AAPL.csv"
        mock_data.to_csv(csv_path, index=False)
        
        # Test the loader
        from src.utils.data.load_stock_market_dataset import load_stock_market_data
        
        try:
            df = load_stock_market_data(data_dir=tmpdir_path, limit=2)
            
            # Verify the data was loaded and transformed correctly
            assert len(df) == 2, f"Expected 2 rows, got {len(df)}"
            assert 'text' in df.columns, "Missing 'text' column"
            assert 'title' in df.columns, "Missing 'title' column"
            assert 'date' in df.columns, "Missing 'date' column"
            assert 'category' in df.columns, "Missing 'category' column"
            
            # Check that text field contains meaningful information
            first_text = df.iloc[0]['text']
            assert 'AAPL' in first_text, "Text should mention ticker"
            assert '2020-01-02' in first_text, "Text should mention date"
            assert '$74.06' in first_text, "Text should mention opening price"
            assert '$75.09' in first_text, "Text should mention closing price"
            
            print("✅ Loader correctly transforms OHLCV data to text")
            print(f"\n   Sample text output:")
            print(f"   {first_text}")
            return True
            
        except Exception as e:
            print(f"❌ Loader test failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def test_workflow_integration():
    """Test that the workflow can import and use the stock market loader."""
    print("\nTesting workflow integration...")
    
    try:
        # Import workflow to verify no syntax errors
        import workflow
        
        # Check that stock_market is in the dataset options
        from typing import get_args
        import inspect
        
        sig = inspect.signature(workflow.step1_load_dataset)
        dataset_param = sig.parameters['dataset_source']
        
        # Get the Literal type values
        if hasattr(dataset_param.annotation, '__args__'):
            allowed_values = dataset_param.annotation.__args__
            if 'stock_market' in allowed_values:
                print("✅ Workflow integration successful")
                print(f"   Allowed dataset sources: {allowed_values}")
                return True
            else:
                print(f"❌ 'stock_market' not found in allowed values: {allowed_values}")
                return False
        else:
            print("⚠️  Could not verify type annotation")
            return True
            
    except Exception as e:
        print(f"❌ Workflow integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*70)
    print("Stock Market Dataset Loader - Tests")
    print("="*70)
    
    results = []
    
    # Test 1: Error handling
    results.append(test_loader_without_data())
    
    # Test 2: Data transformation
    results.append(test_loader_with_mock_data())
    
    # Test 3: Workflow integration
    results.append(test_workflow_integration())
    
    # Summary
    print("\n" + "="*70)
    print("Test Summary")
    print("="*70)
    passed = sum(results)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✅ All tests passed!")
        return 0
    else:
        print(f"\n❌ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
