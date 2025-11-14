# scripts/test_runner.py
import os
import sys
import subprocess

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pytest
except ModuleNotFoundError:
    print("❌ pytest not found! Make sure you run this script with the virtual environment Python.")
    sys.exit(1)

if __name__ == "__main__":
    # Run pytest using the virtual environment Python
    subprocess.run(
        [sys.executable, "-m", "pytest", "scripts", "-v", "--disable-warnings"],
        check=True
    )
