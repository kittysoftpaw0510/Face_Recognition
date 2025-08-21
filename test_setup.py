#!/usr/bin/env python3
"""
Simple Setup Test

Tests the basic setup and functionality without requiring package installation.
"""

import sys
import os
from pathlib import Path


def test_python_version():
    """Test Python version."""
    print("🐍 Testing Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"  ✅ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"  ❌ Python {version.major}.{version.minor}.{version.micro} (need 3.8+)")
        return False


def test_dependencies():
    """Test core dependencies."""
    print("\n📦 Testing dependencies...")
    
    required_packages = [
        ('numpy', 'NumPy'),
        ('cv2', 'OpenCV'),
        ('pandas', 'Pandas'),
        ('yaml', 'PyYAML'),
        ('streamlit', 'Streamlit')
    ]
    
    missing = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {name}")
        except ImportError:
            print(f"  ❌ {name} (missing)")
            missing.append(name)
    
    # Optional dependencies
    optional_packages = [
        ('insightface', 'InsightFace'),
        ('plotly', 'Plotly'),
        ('coremltools', 'Core ML Tools')
    ]
    
    for package, name in optional_packages:
        try:
            __import__(package)
            print(f"  ✅ {name} (optional)")
        except ImportError:
            print(f"  ⚠️  {name} (optional, not installed)")
    
    if missing:
        print(f"\n  💡 Install missing packages: pip install {' '.join(missing.lower() for name in missing for package, n in required_packages if n == name)}")
        return False
    
    return True


def test_files():
    """Test required files exist."""
    print("\n📁 Testing file structure...")
    
    required_files = [
        'config/models.yaml',
        'dashboard/app.py',
        'main.py',
        'requirements.txt'
    ]
    
    missing = []
    
    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path} (missing)")
            missing.append(file_path)
    
    # Check directories
    required_dirs = [
        'data',
        'outputs',
        'src'
    ]
    
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"  ✅ {dir_path}/")
        else:
            print(f"  ⚠️  {dir_path}/ (will be created)")
            path.mkdir(parents=True, exist_ok=True)
    
    return len(missing) == 0


def test_config():
    """Test configuration loading."""
    print("\n⚙️  Testing configuration...")
    
    try:
        import yaml
        config_path = Path('config/models.yaml')
        
        if not config_path.exists():
            print("  ❌ Config file missing")
            return False
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Check basic structure
        if 'tier1_models' in config:
            tier1_count = len(config['tier1_models'])
            print(f"  ✅ Tier 1 models: {tier1_count}")
        else:
            print("  ⚠️  No tier1_models in config")
        
        if 'detection' in config:
            detector_count = len(config['detection'])
            print(f"  ✅ Detectors: {detector_count}")
        else:
            print("  ⚠️  No detection config")
        
        print("  ✅ Configuration loaded successfully")
        return True
        
    except Exception as e:
        print(f"  ❌ Config error: {e}")
        return False


def test_dashboard():
    """Test dashboard can be launched."""
    print("\n🖥️  Testing dashboard...")
    
    dashboard_files = [
        'dashboard.py',
        'dashboard/app.py'
    ]
    
    for file_path in dashboard_files:
        path = Path(file_path)
        if path.exists():
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path} (missing)")
            return False
    
    print("  ✅ Dashboard files ready")
    print("  💡 Launch with: python dashboard.py")
    return True


def main():
    """Run all tests."""
    print("🔍 Face Recognition Framework - Setup Test")
    print("=" * 50)
    
    tests = [
        ("Python Version", test_python_version),
        ("Dependencies", test_dependencies),
        ("File Structure", test_files),
        ("Configuration", test_config),
        ("Dashboard", test_dashboard)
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
    print("\n" + "=" * 50)
    print("📋 Test Summary")
    print("=" * 50)
    
    passed = sum(1 for _, result in results if result)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\n🎯 {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 All tests passed! Framework is ready.")
        print("\n🚀 Quick Start:")
        print("  python main.py --seeds data/seeds --gallery data/gallery")
        print("  python dashboard.py")
    elif passed >= len(results) - 1:
        print("\n⚠️  Framework is mostly ready. Some features may be limited.")
        print("\n💡 Next steps:")
        print("  1. Install missing dependencies: pip install -r requirements.txt")
        print("  2. Run: python main.py --help")
    else:
        print("\n❌ Framework has issues. Please check failed tests.")
        print("\n💡 Try:")
        print("  pip install -r requirements.txt")
    
    return passed == len(results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
