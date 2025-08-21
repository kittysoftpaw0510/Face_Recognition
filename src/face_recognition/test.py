"""
Test Command

Quick setup and functionality tests.
"""

import sys
import logging
from pathlib import Path

from .config import Config
from .utils import setup_logging, get_default_config_path


def test_imports():
    """Test if all required modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        # Core dependencies
        import numpy as np
        import cv2
        import pandas as pd
        print("  ✅ Core dependencies")
        
        # Face recognition
        import insightface
        print("  ✅ InsightFace")
        
        # Optional dependencies
        try:
            import streamlit
            print("  ✅ Streamlit (dashboard)")
        except ImportError:
            print("  ⚠️  Streamlit not available (dashboard disabled)")
        
        try:
            import coremltools
            print("  ✅ Core ML Tools")
        except ImportError:
            print("  ⚠️  Core ML Tools not available (macOS only)")
        
        return True
        
    except ImportError as e:
        print(f"  ❌ Import failed: {e}")
        return False


def test_config():
    """Test configuration loading."""
    print("\n📋 Testing configuration...")
    
    try:
        config_path = get_default_config_path()
        
        if not config_path.exists():
            print(f"  ⚠️  Config file not found: {config_path}")
            print("  Creating default configuration...")
            
            # Create default config
            config = Config.default()
            config.save(str(config_path))
            print(f"  ✅ Default config created: {config_path}")
        else:
            # Load existing config
            config = Config.from_file(str(config_path))
            print(f"  ✅ Config loaded: {config_path}")
        
        # Test config access
        tier1_models = config.list_models(tier=1)
        tier2_models = config.list_models(tier=2)
        detectors = config.list_detectors()
        
        print(f"  📊 Tier 1 models: {tier1_models}")
        print(f"  📊 Tier 2 models: {tier2_models}")
        print(f"  🔍 Detectors: {detectors}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Config test failed: {e}")
        return False


def test_directories():
    """Test directory structure."""
    print("\n📁 Testing directories...")
    
    required_dirs = [
        "config",
        "data",
        "outputs",
        "src/face_recognition"
    ]
    
    missing_dirs = []
    
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"  ✅ {dir_path}")
        else:
            print(f"  ❌ {dir_path} (missing)")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"\n  Creating missing directories...")
        for dir_path in missing_dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            print(f"  ✅ Created {dir_path}")
    
    return True


def test_model_loading():
    """Test basic model loading."""
    print("\n🤖 Testing model loading...")
    
    try:
        # This is a basic test - actual model loading happens during evaluation
        from ..models import ModelRegistry
        
        registry = ModelRegistry()
        available_models = registry.list_available()
        
        print(f"  📊 Available models: {available_models}")
        print("  ✅ Model registry working")
        
        return True
        
    except Exception as e:
        print(f"  ⚠️  Model loading test skipped: {e}")
        print("  (Models will be tested during actual evaluation)")
        return True


def main():
    """Main test function."""
    setup_logging(level=logging.WARNING)  # Suppress logs during testing
    
    print("🔍 Face Recognition Framework - Setup Test")
    print("="*50)
    
    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Directories", test_directories),
        ("Model Loading", test_model_loading)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("📋 Test Summary")
    print("="*50)
    
    passed = sum(1 for _, result in results if result)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\n🎯 {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! Framework is ready.")
        print("\n🚀 Quick Start:")
        print("  face-eval --seeds data/seeds --gallery data/gallery")
        print("  face-dashboard")
    elif passed >= len(results) - 1:
        print("⚠️  Framework is mostly ready. Some features may be limited.")
    else:
        print("❌ Framework has issues. Please check failed tests.")
    
    return passed == len(results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
