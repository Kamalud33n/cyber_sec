# scripts/type_check.py

import subprocess
import sys


def run_type_check():
    """Run mypy type checking on scripts folder."""
    print("🧹 Running type check...")
    result = subprocess.run(["mypy", "scripts"], text=True)
    if result.returncode != 0:
        print("❌ Type check failed!")
        sys.exit(1)
    print("✅ Type check passed!")


if __name__ == "__main__":
    run_type_check()
