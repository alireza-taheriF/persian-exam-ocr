#!/bin/bash
set -e

echo "================================================================="
echo "🎓 Persian Exam OCR - Golden Container Startup"
echo "================================================================="

# 1. Run Pre-flight Verification Test
echo "Running automated pre-flight self-test..."
/opt/venv-app/bin/python scripts/docker_self_test.py

if [ $? -ne 0 ]; then
    echo "❌ CRITICAL: Container self-test failed! Refusing to start broken service."
    exit 1
fi

# 2. Launch FastAPI Web Application
echo "Starting FastAPI Production Server on http://0.0.0.0:8000..."
exec /opt/venv-app/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
