#!/bin/bash
set -e

TARGET_FILE="exam-ocr-golden-v2.4.tar.gz"

echo "================================================================="
echo "📦 Exporting Golden Image to $TARGET_FILE"
echo "================================================================="

if [[ "$(docker images -q exam-ocr-golden:latest 2> /dev/null)" == "" ]]; then
  echo "Image exam-ocr-golden:latest not found. Building it first..."
  bash scripts/build_golden_image.sh
fi

echo "Exporting and compressing Docker image (this may take a few minutes)..."
docker save exam-ocr-golden:latest | gzip -9 > "$TARGET_FILE"

echo "================================================================="
echo "🎉 Export Complete!"
echo "File created: $(pwd)/$TARGET_FILE"
echo "Size: $(ls -lh "$TARGET_FILE" | awk '{print $5}')"
echo "You can now transfer this file to the university server via SCP / Flash drive."
echo "================================================================="
