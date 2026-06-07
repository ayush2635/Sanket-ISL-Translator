#!/bin/bash
set -e
echo "Starting Cloud Extraction..."
mkdir -p /opt/ml/processing/output/extracted
unzip -q /opt/ml/processing/input/INCLUDE_DATASET.zip -d /opt/ml/processing/output/extracted

echo "Extraction complete! Locating dataset root..."
DATA_ROOT=$(find /opt/ml/processing/output/extracted -type f -name "*.csv" -exec dirname {} \; | head -n 1)

if [ -z "$DATA_ROOT" ]; then
    echo "Warning: Could not find CSV file. Defaulting to extracted root."
    DATA_ROOT="/opt/ml/processing/output/extracted"
fi

echo "Found dataset root at: $DATA_ROOT"
echo "Uploading unzipped files back to S3..."

# Sync exactly the inner data root directly into the S3 INCLUDE_DATASET folder
aws s3 sync "$DATA_ROOT"/ s3://include-dataset/INCLUDE_DATASET/
echo "Cloud Sync Complete!"
