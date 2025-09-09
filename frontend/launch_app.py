#!/usr/bin/env python3
"""
Launch script for LegalGPT Streamlit App
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    # Get the directory of this script
    script_dir = Path(__file__).parent
    app_file = script_dir / "legal_research_app.py"
    
    # Check if the app file exists
    if not app_file.exists():
        print(f"Error: {app_file} not found!")
        sys.exit(1)
    
    # Change to the script directory
    os.chdir(script_dir)
    
    print("🚀 Starting LegalGPT Streamlit App...")
    print(f"📁 Working directory: {script_dir}")
    print(f"📄 App file: {app_file}")
    print("=" * 50)
    
    try:
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(app_file),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error launching Streamlit: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n👋 Shutting down LegalGPT...")

if __name__ == "__main__":
    main()
