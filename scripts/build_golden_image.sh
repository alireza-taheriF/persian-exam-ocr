#!/bin/bash
set -e

echo "================================================================="
echo "🔨 Building Persian Exam OCR Golden Offline Image"
echo "================================================================="

docker build -t exam-ocr-golden:latest .

echo "✅ Build completed successfully! Image tagged as: exam-ocr-golden:latest"
