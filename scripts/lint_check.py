# scripts/lint_check.py

import subprocess


def run_lint():
    """Run flake8 lint check on scripts folder."""
    print("🧹 Running lint check...")
    result = subprocess.run(["flake8", "scripts"], text=True)
    if result.returncode != 0:
        print("❌ Lint errors found!")
        exit(1)
    print("✅ Lint passed!")


if __name__ == "__main__":
    run_lint()
