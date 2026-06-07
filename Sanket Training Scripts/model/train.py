import os
import sys
import argparse
import subprocess

# 0. Hot-Patch Missing Dependencies Safely
def install_requirements():
    try:
        import timm
        import cv2
        import tensorboard
        import transformers
        import pandas
        import sklearn
        import numpy as np
        if int(np.__version__.split('.')[0]) >= 2:
            raise ImportError("Numpy 2.x detected (breaks PyTorch ABI)")
    except ImportError:
        print("[*] Auto-installing missing dependencies securely...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "numpy<2.0.0", "timm", "opencv-python-headless",
            "tensorboard", "transformers<4.40.0",
            "pandas>=2.0.0", "evaluate", "scikit-learn"
        ])
        print("[*] Safe dependency installation complete.")

install_requirements()

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np
import pandas as pd

from dataset import DualStreamDataset, get_tokenizer
from model import DualStreamGMTFormer
from engine import train_one_epoch, evaluate, evaluate_bleu
from utils import EarlyStopping, S3CheckpointVault

# ═══════════════════════════════════════════════
# TWO-PHASE TRAINING CONSTANTS
# ═══════════════════════════════════════════════
PHASE_1_EPOCHS = 20   # T5 frozen — train visual encoders + fusion only
# Phase 2 runs from PHASE_1_EPOCHS+1 to args.epochs
# Phase 2 LR starts at 5e-6 and cosine decays from there


def build_stratified_split(csv_path, data_dir, max_frames, batch_size, num_workers):
    """
    Builds DataLoaders with a Stratified 80/20 split ensuring all ~250 classes
    appear in both train and validation sets (prevents class dropout with ~17 clips/class).
    """
    df = pd.read_csv(csv_path)
    labels = df['Label'].values

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(sss.split(df, labels))

    # Build full dataset in training mode and eval mode separately
    full_train_ds = DualStreamDataset(csv_path, data_dir, max_frames=max_frames, is_training=True)
    full_val_ds   = DualStreamDataset(csv_path, data_dir, max_frames=max_frames, is_training=False)

    train_dataset = Subset(full_train_ds, train_idx)
    val_dataset   = Subset(full_val_ds, val_idx)

    print(f"[*] Stratified Split → Train: {len(train_dataset)} | Validation: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader


def save_best_metrics(vault, epoch, val_loss, bleu_scores, confusion_pairs):
    """Save BLEU and confusion matrix to txt files and sync to S3."""
    # BLEU file
    with open('bleu_best.txt', 'w') as f:
        f.write(f"Best Epoch: {epoch}\n")
        f.write(f"Val Loss: {val_loss:.6f}\n")
        f.write(f"BLEU-1: {bleu_scores['bleu_1']:.4f}\n")
        f.write(f"BLEU-4: {bleu_scores['bleu_4']:.4f}\n")
    vault.sync_file_to_s3('bleu_best.txt')

    # Confusion file
    if confusion_pairs:
        with open('confusion_best.txt', 'w') as f:
            f.write(f"Top Confused Pairs (Best Epoch {epoch}):\n")
            for pair in confusion_pairs[:10]:
                f.write(f"  \"{pair['true']}\" → predicted as \"{pair['pred']}\" ({pair['count']} times)\n")
        vault.sync_file_to_s3('confusion_best.txt')


def get_confusion_pairs(engine_model, val_loader, tokenizer, device):
    """
    Runs inference and builds a list of the top confused sign pairs.
    Returns sorted list of dicts: [{true, pred, count}]
    """
    engine_model.eval()
    confusion = {}

    use_bf16 = torch.cuda.is_bf16_supported() if device.type == 'cuda' else False
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.no_grad():
        for batch in val_loader:
            video_tensors = batch['video'].to(device)
            pose_tensors  = batch['pose'].to(device)
            target_texts  = batch['target_text']

            try:
                with autocast(enabled=use_bf16, dtype=amp_dtype):
                    generated_ids = engine_model(video_tensors, pose_tensors)
                for i, gen_ids in enumerate(generated_ids):
                    pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    true = target_texts[i].strip()
                    if pred != true:
                        key = (true, pred)
                        confusion[key] = confusion.get(key, 0) + 1
            except Exception:
                continue

    sorted_pairs = sorted(
        [{'true': k[0], 'pred': k[1], 'count': v} for k, v in confusion.items()],
        key=lambda x: x['count'], reverse=True
    )
    return sorted_pairs


def main(args):
    # 1. Initialize
    writer = SummaryWriter(log_dir=args.log_dir)
    vault  = S3CheckpointVault(bucket_name=args.s3_bucket)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = get_tokenizer()
    print(f"[*] Device: {device}")
    print(f"\n==========================================")
    print(f"  TWO-PHASE GMT-FORMER TRAINING PLAN")
    print(f"  Phase 1 (Epochs 1-{args.phase1_epochs}):  T5 Frozen — Visual Encoders Only")
    print(f"  Phase 2 (Epochs {args.phase1_epochs+1}-{args.epochs}): Full Model End-to-End")
    print(f"==========================================\n")

    # 2. Build Datasets with Stratified Split
    train_loader, val_loader = build_stratified_split(
        args.csv_path, args.data_dir, max_frames=8,
        batch_size=args.batch_size, num_workers=4
    )

    # 3. Build Model
    print("[*] Building DualStreamGMTFormer...")
    model = DualStreamGMTFormer()
    model.to(device)

    # 4. Phase 1 Setup — Freeze T5 completely
    print(f"[*] PHASE 1: Freezing T5. Only visual encoders will train for {args.phase1_epochs} epochs.")
    for param in model.text_decoder.parameters():
        param.requires_grad = False

    # 5. Optimizer and Warmup LR Scheduler
    # Warmup prevents chaotic early gradients from destabilizing pre-trained weights
    total_steps_phase1 = len(train_loader) * args.phase1_epochs
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps_phase1),  # 10% warmup
        num_training_steps=total_steps_phase1
    )

    # 6. Mixed Precision — use bfloat16 if A10G supports it (NaN-safe), else fp16
    use_bf16 = torch.cuda.is_bf16_supported() if device.type == 'cuda' else False
    scaler = GradScaler() if (device.type == 'cuda' and not use_bf16) else None
    if use_bf16:
        print("[*] bfloat16 ENABLED — mathematically cannot overflow to NaN (A10G native)")
    elif scaler:
        print("[*] float16 + GradScaler ENABLED")

    # 7. Resume from S3 Checkpoint
    start_epoch = 1
    current_phase = 1
    if not args.restart:
        downloaded = vault.pull_file_from_s3('checkpoint_latest.pth', 'checkpoint_latest.pth')
        if downloaded:
            print("[*] Resuming from S3 Checkpoint...")
            checkpoint = torch.load('checkpoint_latest.pth', map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            # Restore current phase based on epoch number
            start_epoch = checkpoint['epoch'] + 1
            if start_epoch > args.phase1_epochs:
                current_phase = 2
                
                # CRITICAL FIX: The checkpoint contains Phase 2 optimizer state (full model).
                # But currently `optimizer` is initialized for Phase 1 (frozen T5).
                # We must reinitialize the optimizer and scheduler for Phase 2 BEFORE loading dicts.
                print("[*] Resuming deeply into Phase 2. Reconfiguring optimizer to match full model parameters...")
                for param in model.text_decoder.parameters():
                    param.requires_grad = True

                phase2_remaining = args.epochs - args.phase1_epochs
                total_steps_phase2 = len(train_loader) * phase2_remaining
                optimizer = optim.AdamW(model.parameters(), lr=5e-6, weight_decay=1e-4)
                scheduler = get_cosine_schedule_with_warmup(
                    optimizer,
                    num_warmup_steps=int(0.05 * total_steps_phase2),
                    num_training_steps=total_steps_phase2
                )
            
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print(f"[*] Restored. Resuming from Epoch {start_epoch}.")

    # 8. Early Stopping
    early_stopping = EarlyStopping(patience=args.patience, path='model_best.pth')

    # 9. MAIN TRAINING LOOP
    for epoch in range(start_epoch, args.epochs + 1):

        # ══════════════════════════════════════════
        # PHASE SWITCH: Epoch 21+ → Unfreeze T5
        # ══════════════════════════════════════════
        if epoch == args.phase1_epochs + 1 and current_phase == 1:
            print(f"\n{'='*50}")
            print(f"[*] ====> SWITCHING TO PHASE 2 at Epoch {epoch} <====")
            print(f"[*] Unfreezing T5. Full model end-to-end training begins.")
            print(f"{'='*50}\n")

            # Unfreeze T5 decoder
            for param in model.text_decoder.parameters():
                param.requires_grad = True

            # Phase 2 uses a much smaller LR to avoid destroying Phase 1 gains
            phase2_remaining = args.epochs - args.phase1_epochs
            total_steps_phase2 = len(train_loader) * phase2_remaining
            optimizer = optim.AdamW(model.parameters(), lr=5e-6, weight_decay=1e-4)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(0.05 * total_steps_phase2),
                num_training_steps=total_steps_phase2
            )

            # CRITICAL: Reset EarlyStopping so Phase 2 gets a fresh patience budget
            early_stopping.reset()
            current_phase = 2

        # A. Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch, writer, scaler=scaler, scheduler=scheduler)

        # B. Evaluate (fast teacher-forcing loss)
        val_loss = evaluate(model, val_loader, device, epoch, writer)

        # C. BLEU per epoch (logged to TensorBoard so you can track real translation quality live)
        bleu_scores = evaluate_bleu(model, val_loader, tokenizer, device, epoch_idx=epoch, writer=writer)

        # D. Scheduler now steps PER-BATCH inside engine.py
        # (Removed scheduler.step() here to prevent double-stepping per epoch)

        # E. Print epoch summary
        print(f"\nEpoch [{epoch}/{args.epochs}] Phase {current_phase}")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  BLEU-1: {bleu_scores['bleu_1']:.4f} | BLEU-4: {bleu_scores['bleu_4']:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")

        # F. Save per-epoch txt log → S3
        epoch_file = f'Epoch-{epoch}.txt'
        with open(epoch_file, 'w') as f:
            f.write(f"============ EPOCH {epoch} ============\n")
            f.write(f"Phase       : {current_phase}\n")
            f.write(f"Train Loss  : {train_loss:.6f}\n")
            f.write(f"Val Loss    : {val_loss:.6f}\n")
            f.write(f"BLEU-1      : {bleu_scores['bleu_1']:.4f}\n")
            f.write(f"BLEU-4      : {bleu_scores['bleu_4']:.4f}\n")
            f.write(f"Learning Rate: {optimizer.param_groups[0]['lr']:.8f}\n")
            f.write("=====================================\n")
        vault.sync_file_to_s3(epoch_file, s3_key=f"training_info/{epoch_file}")

        # G. Save rolling checkpoint → S3
        checkpoint_path = 'checkpoint_latest.pth'
        torch.save({
            'epoch': epoch,
            'phase': current_phase,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_loss': val_loss,
        }, checkpoint_path)
        vault.sync_file_to_s3(checkpoint_path)

        # H. Check Early Stopping → Sync best model + BLEU + Confusion to S3
        is_new_best = early_stopping(val_loss, model, epoch)

        if is_new_best:
            print(f"[*] New Best Model at Epoch {epoch}! Syncing to S3...")
            vault.sync_file_to_s3('model_best.pth')

            # Update best_epoch_info
            with open('best_epoch_info.txt', 'w') as f:
                f.write(f"Best Found At Epoch: {epoch}\n")
                f.write(f"Phase: {current_phase}\n")
                f.write(f"Val Loss: {val_loss:.4f}\n")
                f.write(f"BLEU-1: {bleu_scores['bleu_1']:.4f}\n")
                f.write(f"BLEU-4: {bleu_scores['bleu_4']:.4f}\n")
            vault.sync_file_to_s3('best_epoch_info.txt')

            # Compute confusion pairs and save
            print("[*] Computing confusion matrix for best model...")
            confusion_pairs = get_confusion_pairs(model, val_loader, tokenizer, device)
            save_best_metrics(vault, epoch, val_loss, bleu_scores, confusion_pairs)

        if early_stopping.early_stop:
            print(f"[*] Early stopping triggered at Epoch {epoch}. Saving AWS credits.")
            break

    # 10. Final S3 backup
    vault.sync_file_to_s3('model_best.pth')
    vault.sync_file_to_s3('best_epoch_info.txt')
    vault.sync_file_to_s3('checkpoint_latest.pth')
    writer.close()
    print("[*] Training Complete. All models safely backed up to S3.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GMT-Former Two-Phase AWS Training Script")
    parser.add_argument('--data_dir',       type=str,   default='/opt/ml/input/data/training')
    parser.add_argument('--csv_path',       type=str,   default='/opt/ml/input/data/training/INCLUDE_Labels.csv')
    parser.add_argument('--s3_bucket',      type=str,   default='include-dataset')
    parser.add_argument('--epochs',         type=int,   default=50,   help='Total training epochs across both phases')
    parser.add_argument('--phase1_epochs',  type=int,   default=20,   help='Epochs to train with T5 frozen (Phase 1)')
    parser.add_argument('--batch_size',     type=int,   default=4,    help='Batch size (gradient checkpointing allows 4 on A10G)')
    parser.add_argument('--learning_rate',  type=float, default=1e-4, help='Phase 1 learning rate')
    parser.add_argument('--patience',       type=int,   default=15,   help='EarlyStopping patience per phase')
    parser.add_argument('--log_dir',        type=str,   default='./runs')
    parser.add_argument('--restart',        action='store_true', help='Ignore S3 checkpoint, start fresh')
    args = parser.parse_args()
    main(args)
