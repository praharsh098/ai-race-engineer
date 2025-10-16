"""
Test Installation Script

This script tests the installation and basic functionality of the AI Race Engineer system.
"""

import sys
import os
import importlib

# Add src to path
sys.path.append('src')

def test_imports():
    """Test if all required modules can be imported."""
    
    print("Testing imports...")
    
    required_modules = [
        'pandas',
        'numpy',
        'sklearn',
        'xgboost',
        'lightgbm',
        'matplotlib',
        'seaborn',
        'plotly',
        'streamlit',
        'requests'
    ]
    
    missing_modules = []
    
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"✓ {module}")
        except ImportError:
            print(f"✗ {module} - MISSING")
            missing_modules.append(module)
    
    if missing_modules:
        print(f"\nMissing modules: {missing_modules}")
        print("Please install missing modules using: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All required modules are available!")
        return True

def test_fastf1():
    """Test FastF1 installation."""
    
    print("\nTesting FastF1...")
    
    try:
        import fastf1
        print("✓ FastF1 imported successfully")
        
        # Test basic functionality
        seasons = fastf1.get_seasons()
        print(f"✓ Available seasons: {len(seasons)}")
        
        return True
    except ImportError:
        print("✗ FastF1 not available")
        return False
    except Exception as e:
        print(f"✗ FastF1 error: {e}")
        return False

def test_custom_modules():
    """Test custom modules."""
    
    print("\nTesting custom modules...")
    
    custom_modules = [
        'src.data_collection.fastf1_collector',
        'src.data_collection.ergast_collector',
        'src.data_collection.data_preprocessor',
        'src.models.lap_time_predictor',
        'src.models.tire_degradation_model',
        'src.simulation.strategy_optimizer'
    ]
    
    missing_modules = []
    
    for module in custom_modules:
        try:
            importlib.import_module(module)
            print(f"✓ {module}")
        except ImportError as e:
            print(f"✗ {module} - {e}")
            missing_modules.append(module)
    
    if missing_modules:
        print(f"\nMissing custom modules: {missing_modules}")
        return False
    else:
        print("\n✓ All custom modules are available!")
        return True

def test_data_directories():
    """Test if data directories exist."""
    
    print("\nTesting data directories...")
    
    required_dirs = [
        'data',
        'data/raw',
        'data/processed',
        'src',
        'src/data_collection',
        'src/models',
        'src/simulation',
        'src/dashboard'
    ]
    
    missing_dirs = []
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✓ {dir_path}")
        else:
            print(f"✗ {dir_path} - MISSING")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"\nMissing directories: {missing_dirs}")
        return False
    else:
        print("\n✓ All required directories exist!")
        return True

def test_basic_functionality():
    """Test basic functionality of the system."""
    
    print("\nTesting basic functionality...")
    
    try:
        # Test data collection
        from src.data_collection.fastf1_collector import FastF1Collector
        collector = FastF1Collector()
        print("✓ FastF1Collector created")
        
        # Test data preprocessing
        from src.data_collection.data_preprocessor import DataPreprocessor
        preprocessor = DataPreprocessor()
        print("✓ DataPreprocessor created")
        
        # Test ML models
        from src.models.lap_time_predictor import LapTimePredictor
        predictor = LapTimePredictor()
        print("✓ LapTimePredictor created")
        
        from src.models.tire_degradation_model import TireDegradationModel
        degradation_model = TireDegradationModel()
        print("✓ TireDegradationModel created")
        
        # Test strategy optimization
        from src.simulation.strategy_optimizer import StrategyOptimizer
        optimizer = StrategyOptimizer()
        print("✓ StrategyOptimizer created")
        
        print("\n✓ All basic functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        return False

def main():
    """Run all tests."""
    
    print("AI Race Engineer - Installation Test")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("FastF1 Test", test_fastf1),
        ("Custom Modules Test", test_custom_modules),
        ("Data Directories Test", test_data_directories),
        ("Basic Functionality Test", test_basic_functionality)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}")
        print("-" * 30)
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The AI Race Engineer system is ready to use.")
        print("\nNext steps:")
        print("1. Run the main script: python main.py")
        print("2. Start the dashboard: streamlit run src/dashboard/app.py")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please check the errors above.")
        print("\nTroubleshooting:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Check that all files are in the correct locations")
        print("3. Ensure you have the required permissions")

if __name__ == "__main__":
    main()
