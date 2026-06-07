"""
SageMaker Managed Spot Training Launcher
=========================================
Run this LOCALLY from your Windows PC to submit a Spot Training Job.
No need for any notebook instance — just run: python launch_spot_training.py

The training runs entirely in the cloud on a cheap Spot GPU.
"""

import os
import boto3
import sagemaker
from sagemaker.pytorch import PyTorch
from sagemaker.inputs import TrainingInput

# ============================================================
#  CONFIGURATION
# ============================================================

# Your AWS Account ID (from your console URL)
ACCOUNT_ID = '155290703473'

# The IAM role that SageMaker will use (the one you created earlier)
# Format: arn:aws:iam::ACCOUNT_ID:role/ROLE_NAME
# You can find this in AWS Console -> IAM -> Roles
ROLE = 'arn:aws:iam::155290703473:role/service-role/AmazonSageMaker-ExecutionRole-20260305T202295'

# Your S3 bucket
S3_BUCKET = 'include-dataset'

# S3 location where model outputs will be saved
S3_OUTPUT_PATH = f's3://{S3_BUCKET}/training-output/'

# AWS Region
REGION = 'ap-south-1'

# ============================================================
#  CREATE SAGEMAKER SESSION
# ============================================================

boto_session = boto3.Session(region_name=REGION)
sagemaker_session = sagemaker.Session(boto_session=boto_session)

# ============================================================
#  OPTIONAL: WIPE CORRUPTED CHECKPOINTS BEFORE LAUNCH
# ============================================================

print("\n" + "="*50)
print("  CHECKPOINT MANAGEMENT")
print("="*50)
wipe_decision = 'n' # Auto-configured to resume from S3 without wiping

if wipe_decision == 'y':
    print("[*] Contacting S3 to nuke old checkpoints...")
    s3_client = boto_session.client('s3')
    for key in ['checkpoint_latest.pth', 'model_best.pth', 'best_epoch_info.txt', 'bleu_best.txt', 'confusion_best.txt']:
        try:
            s3_client.delete_object(Bucket=S3_BUCKET, Key=key)
            print(f" -> Deleted: {key}")
        except Exception as e:
            pass
    print("[*] S3 is clean. The new AWS Spot Instance will start at Epoch 1.")
else:
    print("[*] Keeping S3 checkpoints intact. The AWS Spot Instance will attempt to resume.")

# ============================================================
#  TRAINING JOB DEFINITION
# ============================================================

estimator = PyTorch(
    entry_point='train.py',
    source_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model'),
    role=ROLE,
    framework_version='2.1',             # PyTorch version
    py_version='py310',                  # Python 3.10
    
    # === GPU Instance ===
    instance_count=1,
    instance_type='ml.g5.xlarge',        # 24GB A10G GPU
    
    # === SPOT INSTANCE CONFIG (THE MONEY SAVER) ===
    use_spot_instances=True,             # Enable Spot pricing (~70% cheaper!)
    max_run=432000,                      # Max 120 hours of pure training computation
    max_wait=518400,                     # Max 144 hours total allowed for AWS to pause/resume the spot job
    
    # === Storage ===
    volume_size=200,                     # 200GB disk for the dataset
    
    # === Checkpoint Config ===
    checkpoint_s3_uri=f's3://{S3_BUCKET}/spot-checkpoints/',
    checkpoint_local_path='/opt/ml/checkpoints',
    
    output_path=S3_OUTPUT_PATH,
    sagemaker_session=sagemaker_session,
    
    # === Hyperparameters (passed as --args to train.py) ===
    # For FastFile mode, we point 'data_dir' to the SM_CHANNEL_TRAIN environment variable path
    hyperparameters={
        'data_dir': '/opt/ml/input/data/train',
        'csv_path': '/opt/ml/input/data/train/INCLUDE_Labels.csv',
        's3_bucket': S3_BUCKET,
        'epochs': 100,                 # Total epochs across both phases
        'phase1_epochs': 20,           # Phase 1: T5 frozen, train visual encoders only
        'batch_size': 4,               # Increased from 2 (gradient checkpointing enables this)
        'learning_rate': 1e-4,         # Phase 1 LR (Phase 2 switches to 5e-6 internally)
        'patience': 15,
        'log_dir': '/opt/ml/output/tensorboard',
    },
    
    # === Enable CloudWatch Logs ===
    enable_sagemaker_metrics=True,
    keep_alive_period_in_seconds=0,
)

# ============================================================
#  LAUNCH THE TRAINING JOB
# ============================================================

print("=" * 50)
print("  LAUNCHING TWO-PHASE SPOT TRAINING JOB")
print("  Instance: ml.g5.xlarge (A10G 24GB)")
print("  Spot Pricing: ~$0.42/hr (vs $1.41 on-demand)")
print("  Phase 1 (Epochs 1-20):  T5 Frozen — Visual Encoders Only")
print("  Phase 2 (Epochs 21-50): Full Model End-to-End Fine-Tuning")
print("  Max Timeout: 120 Hours")
print("=" * 50)

# Define the blazing-fast S3 streaming connection (FastFile Mode)
dataset_streaming_input = TrainingInput(
    s3_data=f"s3://{S3_BUCKET}/INCLUDE_DATASET/", # MUST HAVE TRAILING SLASH to avoid confusing AWS with the .zip file
    input_mode='FastFile' # Instantly mounts S3 as a virtual hard drive to skip downloading
)

estimator.fit(
    inputs={'train': dataset_streaming_input}, # Maps to /opt/ml/input/data/train in the container
    wait=False  # Don't block — runs in the background
)

print("\n[*] Training Job submitted successfully!")
print("[*] Monitor progress at: AWS Console -> SageMaker AI -> Training Jobs")
print("[*] Logs stream live to: AWS CloudWatch")
print(f"[*] Job Name: {estimator.latest_training_job.name}")
print("\n[*] You can now close this terminal. Training runs independently on AWS!")
