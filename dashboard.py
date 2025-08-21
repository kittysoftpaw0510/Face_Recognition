#!/usr/bin/env python3
"""
Dashboard Launcher

Simple launcher for the Face Recognition Dashboard.
"""

import subprocess
import sys
from pathlib import Path


def main():
    """Launch the dashboard."""
    dashboard_app = Path("dashboard/app.py")
    
    if not dashboard_app.exists():
        print("❌ Dashboard not found at dashboard/app.py")
        print("💡 Make sure you're running from the project root directory")
        sys.exit(1)
    
    print("🚀 Launching Face Recognition Dashboard...")
    print("📊 Opening at http://localhost:8501")
    print("🛑 Press Ctrl+C to stop")
    print("-" * 50)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", str(dashboard_app),
            "--server.port", "8501"
        ])
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped")
    except FileNotFoundError:
        print("\n❌ Streamlit not installed!")
        print("💡 Install with: pip install streamlit")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
