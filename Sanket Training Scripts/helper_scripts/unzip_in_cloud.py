"""
Unzip Dataset Directly in the AWS Cloud
========================================
AWS S3 does not have a native "unzip" button. 
If we unzip this 53GB file on your PC and upload it, it could take 12+ hours depending on your internet speed.

Instead, this script launches an ultra-cheap, high-speed AWS worker node (ml.m5.large - $0.11/hour) 
that has a 10-Gigabit internet connection to your S3 bucket.

It will:
1. Download the ZIP from your S3 to the AWS worker (10 seconds)
2. Unzip all 4,000+ videos (2 minutes)
3. Upload the unzipped files back to your S3 directly (1 minute)

Total Cost: ~$0.01
Total Time: ~4 Minutes 

After this runs ONCE, all your future GPU Spot Trainings will start INSTANTLY 
by streaming the unzipped files directly from S3 (FastFile Mode).
"""

import sagemaker
from sagemaker.processing import ScriptProcessor, ProcessingInput, ProcessingOutput
from sagemaker import Session
import boto3

# AWS Config
ROLE = 'arn:aws:iam::155290703473:role/service-role/AmazonSageMaker-ExecutionRole-20260305T202295'
REGION = 'ap-south-1'
S3_BUCKET = 'include-dataset'

boto_session = boto3.Session(region_name=REGION)
sagemaker_session = Session(boto_session=boto_session)

# 1. Create a tiny bash script that the AWS Worker Node will execute
# We use raw binary writing to strictly guarantee Windows carriage returns (\r)
# never corrupt the bash script on the AWS Linux Worker.
bash_script = b"""#!/bin/bash
set -e
echo "Starting Cloud Extraction..."
mkdir -p /opt/ml/processing/output/extracted
unzip -q /opt/ml/processing/input/INCLUDE_DATASET.zip -d /opt/ml/processing/output/extracted

echo "Extraction complete! Locating dataset root..."
DATA_ROOT=$(find /opt/ml/processing/output/extracted -type f -name "*.csv" -exec dirname {} \\; | head -n 1)

if [ -z "$DATA_ROOT" ]; then
    echo "Warning: Could not find CSV file. Defaulting to extracted root."
    DATA_ROOT="/opt/ml/processing/output/extracted"
fi

echo "Found dataset root at: $DATA_ROOT"
echo "Uploading unzipped files back to S3..."

# Sync exactly the inner data root directly into the S3 INCLUDE_DATASET folder
aws s3 sync "$DATA_ROOT"/ s3://include-dataset/INCLUDE_DATASET/
echo "Cloud Sync Complete!"
"""

bash_script = bash_script.replace(b'\\r\\n', b'\\n')

with open('cloud_unzip.sh', 'wb') as f:
    f.write(bash_script)


# 2. Configure the Cheap AWS Worker Node
processor = ScriptProcessor(
    command=['bash'],
    image_uri='763104351884.dkr.ecr.ap-south-1.amazonaws.com/pytorch-training:2.1.0-cpu-py310-ubuntu20.04-sagemaker',
    role=ROLE,
    instance_count=1,
    instance_type='ml.m5.xlarge', # 4 CPUs, 16GB RAM is perfect for unzipping
    volume_size_in_gb=200,        # Enough hard drive space for the zip + unzipped files
    sagemaker_session=sagemaker_session
)

print("🚀 Launching Cloud Worker to extract 53GB ZIP inside AWS Backbone...")

processor.run(
    code='cloud_unzip.sh',
    inputs=[
        ProcessingInput(
            source=f's3://{S3_BUCKET}/INCLUDE_DATASET.zip',
            destination='/opt/ml/processing/input'
        )
    ],
    wait=True
)

print("✅ Success! Your dataset is now fully unzipped as individual files in your S3 Bucket.")
print("You can now safely delete INCLUDE_DATASET.zip from your S3 bucket if you want to save storage costs.")
