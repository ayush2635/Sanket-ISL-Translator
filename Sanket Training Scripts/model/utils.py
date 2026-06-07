import os
import boto3
import torch
import numpy as np
import math
try:
    import evaluate
    HAS_EVALUATE = True
except ImportError:
    HAS_EVALUATE = False
    print("[Warning] 'evaluate' library not found. BLEU scoring disabled. Install with: pip install evaluate")

class EarlyStopping:
    """
    Halts training if Validation Loss stops improving to prevent severe overfitting.
    Saves the absolute best model weights locally during the process.
    """
    def __init__(self, patience=15, verbose=True, delta=0.0, path='model_best.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')
        self.delta = delta
        self.path = path

    def __call__(self, val_loss, model, epoch):
        # MATHEMATICAL FAIL-SAFE:
        # If loss is NaN, training has exploded. Stop immediately to protect the previous best weights.
        if math.isnan(val_loss):
            print(f"[CRITICAL] Validation loss is NaN at Epoch {epoch}. Training has mathematically exploded.")
            print("[CRITICAL] Halting training to permanently protect the previous model_best.pth weights from corruption.")
            self.early_stop = True
            return False

        score = -val_loss
        is_new_best = False

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, epoch)
            is_new_best = True
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, epoch)
            self.counter = 0
            is_new_best = True
            
        return is_new_best

    def save_checkpoint(self, val_loss, model, epoch):
        """Saves weights when validation loss decrease."""
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving best model...')
        
        torch.save(model.state_dict(), self.path)
        
        # Save an explicit info file so users know exactly when the best epoch was
        with open('best_epoch_info.txt', 'w') as f:
            f.write(f"Best Epoch: {epoch}\nVal Loss: {val_loss:.6f}")
            
        self.val_loss_min = val_loss

    def reset(self):
        """
        Resets the EarlyStopping counter and best score.
        Called at the Phase 1 → Phase 2 boundary to give Phase 2 a fresh patience budget.
        """
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        print("[*] EarlyStopping counter reset for Phase 2. Fresh patience budget started.")


class S3CheckpointVault:
    """
    Uses Boto3 to instantly sync local files to the user's S3 Bucket.
    This guarantees no single epoch is lost if the AWS Spot Instance gets terminated.
    """
    def __init__(self, bucket_name='include-dataset', prefix='model-checkpoints/'):
        self.bucket = bucket_name
        self.prefix = prefix
        self.s3_client = boto3.client('s3')

    def sync_file_to_s3(self, local_file_path, s3_key=None):
        """Uploads a local file (like newest_checkpoint.pth or training_log.txt) to S3"""
        if not os.path.exists(local_file_path):
            print(f"[S3 Sync Warning] Local file {local_file_path} not found.")
            return False
            
        file_name = os.path.basename(local_file_path)
        if s3_key is None:
            s3_key = f"{self.prefix}{file_name}"
        
        try:
            print(f"[AWS Vault] Initiating high-speed S3 push for {file_name}...")
            self.s3_client.upload_file(local_file_path, self.bucket, s3_key)
            print(f"[AWS Vault] Success. {file_name} permanently backed up to S3.")
            return True
        except Exception as e:
            print(f"[AWS Vault Error] Failed to upload {file_name} to S3: {str(e)}")
            return False
            
    def pull_file_from_s3(self, remote_file_name, local_destination):
        """Downloads a file from S3 (Used by train.py to pull the `latest_checkpoint.pth` when resuming)"""
        s3_key = f"{self.prefix}{remote_file_name}"
        try:
            print(f"[AWS Vault] Checking S3 for resume file: {s3_key}")
            self.s3_client.download_file(self.bucket, s3_key, local_destination)
            print(f"[AWS Vault] Found it! Resuming from state dictionary.")
            return True
        except Exception as e:
            print(f"[AWS Vault] No resume file found on S3. Starting from Epoch 1. ({e})")
            return False


def calculate_bleu(predictions_list, references_list):
    """
    Wraps the HuggingFace 'evaluate' library to calculate BLEU-1 and BLEU-4 metrics.
    predictions_list: list of strings (e.g. ['loud', 'dog'])
    references_list: list of lists of strings (e.g. [['loud'], ['dog']])
    """
    if not HAS_EVALUATE:
        print("[BLEU] Skipped. 'evaluate' library not installed.")
        return {'bleu_1': 0.0, 'bleu_4': 0.0}
    bleu = evaluate.load("bleu")
    
    # Calculate BLEU-4 (standard precision across 4-grams)
    results_4 = bleu.compute(predictions=predictions_list, references=references_list, max_order=4)
    
    # Calculate BLEU-1 (raw word-level overlap)
    results_1 = bleu.compute(predictions=predictions_list, references=references_list, max_order=1)
    
    return {
        'bleu_1': results_1['bleu'],
        'bleu_4': results_4['bleu']
    }
