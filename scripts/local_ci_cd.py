import subprocess
import sys
import time


# -------------------- Helper Functions --------------------


def run_command(cmd, step_name):
    """Run a shell command and exit on failure."""
    print(f"\n▶ Running {step_name}...")
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        print(f"❌ Step failed: {step_name}")
        sys.exit(1)
    print(f"✅ Step passed: {step_name}")


def wait_for_service(name, check_cmd, retries=10, delay=5):
    """Wait for a service to be ready, retrying a few times."""
    print(f"\n⏳ Waiting for {name} to be ready...")
    for _ in range(retries):
        result = subprocess.run(check_cmd, text=True, capture_output=True)
        if result.returncode == 0:
            print(f"✅ {name} is ready!")
            return
        time.sleep(delay)
    print(f"❌ {name} did not become ready in time")
    sys.exit(1)


# -------------------- 1️⃣ Start Integration Stack --------------------

print("🚀 Starting integration services (Postgres + MinIO)...")

run_command(
    ["docker-compose", "-f", "dockers-compose.yml", "up", "-d"],
    "Docker Compose Up"
)

# Wait for Postgres (adjust username and db as per your setup)
wait_for_service(
    "Postgres",
    ["docker", "exec", "local_postgres", "pg_isready", "-U", "postgres"]
)

# Wait for MinIO
wait_for_service(
    "MinIO",
    ["docker", "exec", "local_minio", "mc", "alias", "list"]
)

# -------------------- 2️⃣ Lint / Type / Test --------------------

run_command(["python", "scripts/lint_check.py"], "Lint Check")
run_command(["mypy"], "Type Check")
run_command(["python", "scripts/test_runner.py"], "Unit Tests")

# -------------------- 3️⃣ DQ Checks --------------------

run_command(["python", "scripts/dq_check.py"], "Data Quality Check")

# -------------------- 4️⃣ ML Metric Gate --------------------

run_command(["python", "scripts/ml_gates.py"], "ML Metric Gate")

# -------------------- 5️⃣ Publish Artifacts --------------------

run_command(["python", "scripts/publish_artifacts.py"], "Publish Artifacts")

print("\n🎉 Local CI/CD pipeline completed successfully!")
