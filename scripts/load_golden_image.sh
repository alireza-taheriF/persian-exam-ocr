#!/bin/bash
set -e

SOURCE_FILE="exam-ocr-golden-v2.4.tar.gz"

echo "================================================================="
echo "🚀 Importing and Running Persian Exam OCR Golden Image"
echo "================================================================="

if [ ! -f "$SOURCE_FILE" ]; then
    echo "❌ Error: $SOURCE_FILE not found in current directory!"
    exit 1
fi

echo "1. Loading image from $SOURCE_FILE into Docker..."
docker load < "$SOURCE_FILE"

echo "2. Launching container via Docker Compose..."
docker compose up -d

echo "================================================================="
echo "✅ Golden Container is up and running!"
echo "👉 Web Interface: http://127.0.0.1:8000"
echo "👉 Health Check: http://127.0.0.1:8000/health"
echo "👉 Container Logs: docker logs -f exam-ocr-golden"
echo "================================================================="
