import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from utils import calculate_bleu


def train_one_epoch(engine_model, data_loader, optimizer, device, epoch_idx, writer=None, scaler=None, scheduler=None):
    """
    Executes a single Training pass over the entire dataset.
    Uses T5-tokenized target labels (not class integers).
    Includes NaN/Inf guard to survive corrupt batches without crashing.
    """
    engine_model.train()
    running_loss = 0.0
    valid_batches = 0
    optimizer.zero_grad()

    progress_bar = tqdm(data_loader, desc=f"Epoch {epoch_idx} [Train]")

    accumulation_steps = 4

    for batch_idx, batch in enumerate(progress_bar):
        # 1. Mount Inputs to GPU
        video_tensors = batch['video'].to(device)
        pose_tensors = batch['pose'].to(device)

        # FIXED: Use T5-tokenized labels (not raw class_id integers)
        target_input_ids = batch['target_input_ids'].to(device)
        target_attention_mask = batch['target_attention_mask'].to(device)

        # 2. Detect unused bf16 support (A10G supports bf16, which is NaN-safe)
        use_bf16 = torch.cuda.is_bf16_supported() if device.type == 'cuda' else False
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

        # 3. Forward Pass with Mixed Precision
        with autocast(enabled=(scaler is not None or use_bf16), dtype=amp_dtype):
            loss = engine_model(
                video_tensors=video_tensors,
                pose_tensors=pose_tensors,
                target_input_ids=target_input_ids,
                target_attention_mask=target_attention_mask
            )
            loss = loss / accumulation_steps

        # ═══════════════════════════════════════════════════
        # NaN/Inf GUARD — Skip corrupt batches completely.
        # Prevents 21-hour training runs from being destroyed.
        # ═══════════════════════════════════════════════════
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n[!] WARNING: NaN/Inf loss at Epoch {epoch_idx}, Batch {batch_idx}. Skipping batch.")
            optimizer.zero_grad()
            continue

        # 4. Backward Pass
        if scaler is not None and not use_bf16:
            scaler.scale(loss).backward()
            if ((batch_idx + 1) % accumulation_steps == 0) or (batch_idx + 1 == len(data_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(engine_model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if scheduler:
                    scheduler.step()
        else:
            loss.backward()
            if ((batch_idx + 1) % accumulation_steps == 0) or (batch_idx + 1 == len(data_loader)):
                torch.nn.utils.clip_grad_norm_(engine_model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                if scheduler:
                    scheduler.step()

        # 5. Track metrics
        true_loss = loss.item() * accumulation_steps
        running_loss += true_loss
        valid_batches += 1
        progress_bar.set_postfix({'loss': f"{true_loss:.4f}"})

        if writer and batch_idx % 10 == 0:
            global_step = (epoch_idx - 1) * len(data_loader) + batch_idx
            writer.add_scalar('Training/Batch_Loss', true_loss, global_step)

    avg_train_loss = running_loss / max(valid_batches, 1)

    if writer:
        writer.add_scalar('Training/Epoch_Loss', avg_train_loss, epoch_idx)

    return avg_train_loss


def evaluate(engine_model, data_loader, device, epoch_idx, writer=None):
    """
    Executes a single Evaluation pass (teacher-forcing loss only, fast).
    Returns average validation loss.
    """
    engine_model.eval()
    running_loss = 0.0

    progress_bar = tqdm(data_loader, desc=f"Epoch {epoch_idx} [Eval ]")

    use_bf16 = torch.cuda.is_bf16_supported() if device.type == 'cuda' else False
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    with torch.no_grad():
        for batch in progress_bar:
            video_tensors = batch['video'].to(device)
            pose_tensors = batch['pose'].to(device)
            target_input_ids = batch['target_input_ids'].to(device)
            target_attention_mask = batch['target_attention_mask'].to(device)

            with autocast(enabled=use_bf16, dtype=amp_dtype):
                loss = engine_model(
                    video_tensors, pose_tensors,
                    target_input_ids=target_input_ids,
                    target_attention_mask=target_attention_mask
                )

            # NaN guard for validation too
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            running_loss += loss.item()
            progress_bar.set_postfix({'val_loss': f"{loss.item():.4f}"})

    avg_val_loss = running_loss / len(data_loader)

    if writer:
        writer.add_scalar('Validation/Epoch_Loss', avg_val_loss, epoch_idx)

    return avg_val_loss


def evaluate_bleu(engine_model, data_loader, tokenizer, device, epoch_idx=None, writer=None):
    """
    Runs full autoregressive generation on the validation set and computes BLEU-1 and BLEU-4.
    Called at the end of every epoch (for TensorBoard curve) and whenever a new best model is saved.

    Returns: dict with 'bleu_1' and 'bleu_4' float values.
    """
    engine_model.eval()
    all_predictions = []
    all_references = []

    use_bf16 = torch.cuda.is_bf16_supported() if device.type == 'cuda' else False
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    print(f"[BLEU] Running generation on {len(data_loader)} validation batches...")

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="BLEU Eval"):
            video_tensors = batch['video'].to(device)
            pose_tensors = batch['pose'].to(device)
            target_texts = batch['target_text']  # List of strings e.g. ["bus", "loud"]

            try:
                with autocast(enabled=use_bf16, dtype=amp_dtype):
                    # Use inference path: no target labels → model generates freely
                    generated_ids = engine_model(video_tensors, pose_tensors)

                # Decode each generated sequence to text
                for i, gen_ids in enumerate(generated_ids):
                    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    ref_text = target_texts[i].strip()
                    all_predictions.append(pred_text)
                    all_references.append([ref_text])  # References must be list of lists
            except Exception as e:
                print(f"[BLEU] Skipping batch due to generation error: {e}")
                continue

    bleu_scores = calculate_bleu(all_predictions, all_references)

    if writer and epoch_idx is not None:
        writer.add_scalar('Metrics/BLEU-1', bleu_scores['bleu_1'], epoch_idx)
        writer.add_scalar('Metrics/BLEU-4', bleu_scores['bleu_4'], epoch_idx)

    print(f"[BLEU] BLEU-1: {bleu_scores['bleu_1']:.4f} | BLEU-4: {bleu_scores['bleu_4']:.4f}")
    return bleu_scores
