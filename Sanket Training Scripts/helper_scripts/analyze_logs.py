import os
import re

log_dir = r"d:\GMT - FORMER (FINAL YEAR PROJECT)\GMT-Former (Training)\training_info"

data = []
for epoch in range(1, 101):
    file_path = os.path.join(log_dir, f"Epoch-{epoch}.txt")
    if not os.path.exists(file_path):
        continue
    
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    phase_match = re.search(r"Phase\s+:\s+(\d+)", content)
    train_loss_match = re.search(r"Train Loss\s+:\s+([\d.]+)", content)
    val_loss_match = re.search(r"Val Loss\s+:\s+([\d.]+)", content)
    bleu_1_match = re.search(r"BLEU-1\s+:\s+([\d.]+)", content)
    bleu_4_match = re.search(r"BLEU-4\s+:\s+([\d.]+)", content)
    lr_match = re.search(r"Learning Rate:\s+([\d.]+)", content)
    
    if all([phase_match, train_loss_match, val_loss_match, bleu_1_match, bleu_4_match, lr_match]):
        data.append({
            "epoch": epoch,
            "phase": int(phase_match.group(1)),
            "train_loss": float(train_loss_match.group(1)),
            "val_loss": float(val_loss_match.group(1)),
            "bleu_1": float(bleu_1_match.group(1)),
            "bleu_4": float(bleu_4_match.group(1)),
            "lr": float(lr_match.group(1))
        })

print("="*80)
print(f"{'Epoch':<6} | {'Phase':<5} | {'LR':<10} | {'Train L':<8} | {'Val L':<8} | {'BLEU-1':<6} | {'BLEU-4':<6}")
print("-" * 80)
for d in data:
    print(f"{d['epoch']:<6} | {d['phase']:<5} | {d['lr']:<10.8f} | {d['train_loss']:<8.4f} | {d['val_loss']:<8.4f} | {d['bleu_1']:<6.4f} | {d['bleu_4']:<6.4f}")
print("="*80)
