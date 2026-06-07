# Sanket - ISL Translator: Indian Sign Language Translation System

## Project Overview

Sanket - ISL Translator is an end-to-end deep learning system for translating Indian Sign Language (ISL) into English text. It uses a **Dual-Stream Architecture** — one stream processes RGB video, the other processes 3D pose/skeleton data — and fuses them into a T5 language model to generate English words.

---

## Complete Pipeline

```
[WEBCAM / VIDEO FILE]
        ↓
┌─────────────────────────────────────────────────────────────────┐
│                    PREPROCESSING (per 1.5s chunk)               │
│                                                                 │
│  Raw Frame  ──→ Resize 224×224 ──→ RGB Tensor [1,8,3,224,224]  │
│  Raw Frame  ──→ MediaPipe Holistic ──→ Pose Tensor [1,8,195]   │
│       (21 L.Hand + 21 R.Hand + 23 Upper Body keypoints × xyz)  │
└─────────────────────────────────────────────────────────────────┘
        ↓                               ↓
┌──────────────┐               ┌─────────────────────┐
│ TimeSformer  │               │    PoseEncoder       │
│ (Pre-trained │               │  (Custom Transformer  │
│  Kinetics400)│               │   2 layers, 768 dim) │
│              │               │  + Padding Mask      │
│ Output:      │               │ Output: [B,T,768]    │
│ [B,T,768]    │               └─────────────────────┘
└──────────────┘                        ↓
        ↓                               ↓
┌─────────────────────────────────────────────────────────────────┐
│              GatedCrossModalFusion                              │
│  Concatenates both streams → learns to weight visual vs pose   │
│  Output: [B, T, 768]                                           │
└─────────────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────┐
│  dim_mapper (Linear 768→768)  │
│  + Dropout(0.3)               │
└───────────────────────────────┘
        ↓
┌────────────────────────────────────────────────────────────────┐
│                    T5-base Language Decoder                    │
│  Training:  Receives tokenized English label → returns loss   │
│  Inference: Autoregressively generates token IDs (Beam=4)     │
└────────────────────────────────────────────────────────────────┘
        ↓
┌──────────────────────────────────┐
│  tokenizer.decode(output_ids)    │
│  → "school" / "go" / "eat" etc  │
└──────────────────────────────────┘
        ↓
┌──────────────────────────────────────────────────────────────┐
│   Multi-chunk join: "me go school"                           │
│   Gemini NLP polishing: "I am going to school"              │
└──────────────────────────────────────────────────────────────┘
```

---

## Model Architecture

### Components

| Component     | Class                        | Details                                                                                                                               |
| ------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Video Encoder | `TimeSformer`                | `facebook/timesformer-base-finetuned-k400` — pre-trained on Kinetics-400. Lower 8/12 blocks frozen.                                   |
| Pose Encoder  | `PoseEncoder`                | Custom 2-layer TransformerEncoder. Input: 195 floats/frame (21×3 L.Hand + 21×3 R.Hand + 23×3 Upper Body). Supports zero-padding mask. |
| Fusion        | `GatedCrossModalFusion`      | Concatenates both streams, learns separate gate weights for visual and pose, projects back to 768 dim.                                |
| Dropout       | `nn.Dropout(0.3)`            | Applied before T5 to prevent overfitting on small dataset.                                                                            |
| Language Head | `T5ForConditionalGeneration` | `t5-base` (220M params). Trained with `label_smoothing=0.1`.                                                                          |

### Input/Output Dimensions

| Stream                | Shape                            |
| --------------------- | -------------------------------- |
| Video Input           | `[Batch, 8 frames, 3, 224, 224]` |
| Pose Input            | `[Batch, 8 frames, 195]`         |
| Fused Embeddings      | `[Batch, 8, 768]`                |
| T5 Output (training)  | scalar loss                      |
| T5 Output (inference) | token IDs → English word         |

---

## Dataset

**INCLUDE_DATASET** — Indian Sign Language dataset

- ~4284 video clips across ~250 sign categories
- ~17 clips per sign on average
- Labels stored in `INCLUDE_Labels.csv` (relative npy path, English label)
- MediaPipe pose pre-extracted as `.npy` files by `extract_mediapipe.py`
- **Stratified 80/20 split** (guarantees all 250 classes in both train/val sets)
  - Train: ~3427 clips | Validation: ~857 clips

---

## Two-Phase Training Strategy

### Phase 1 (Epochs 1–20): Visual Encoders Only

- **T5 is completely frozen** — no language weights change
- Only `TimeSformer` (top 4 blocks), `PoseEncoder`, `GatedCrossModalFusion`, `dim_mapper` train
- Goal: produce stable, meaningful visual embeddings before touching T5
- LR: starts at `1e-4` with 10% warmup ramp, cosine decay

### Phase 2 (Epochs 21–50): Full End-to-End

- **T5 is unfrozen** — cross-attention adapts to visual embeddings
- Optimizer rebuilt at `LR = 5e-6` (10× smaller, protects Phase 1 gains)
- `EarlyStopping` counter reset → Phase 2 gets fresh `patience=15` budget
- Goal: T5 learns to map visual embeddings to English tokens

---

## Training Optimizations

| Optimization           | File                    | Description                                                                       |
| ---------------------- | ----------------------- | --------------------------------------------------------------------------------- |
| T5 Tokenized Labels    | `dataset.py`            | Trains T5 on real English tokens (`"bus"` → `[5765, 1]`), not class integers      |
| NaN/Inf Guard          | `engine.py`             | Skips corrupt batches silently, prevents 21-hour run destruction                  |
| bfloat16               | `engine.py`             | A10G supports bf16 — mathematically cannot overflow to NaN                        |
| Data Augmentation      | `dataset.py`            | RandomHorizontalFlip, ColorJitter, RandomAffine on frames; Gaussian noise on pose |
| Label Smoothing        | `model.py`              | `label_smoothing=0.1` in T5 loss — prevents overconfident predictions             |
| Gradient Checkpointing | `model.py`              | Enables batch_size=4 within A10G 24GB VRAM                                        |
| Stratified Split       | `train.py`              | sklearn StratifiedShuffleSplit ensures all 250 classes in both sets               |
| Warmup LR              | `train.py`              | HuggingFace `get_cosine_schedule_with_warmup` — 10% warmup steps                  |
| EarlyStopping Reset    | `utils.py` + `train.py` | `early_stopping.reset()` called at Phase 2 boundary                               |
| Dropout(0.3)           | `model.py`              | Before T5 dim_mapper — direct regularization                                      |
| Pose Padding Mask      | `model.py`              | Ignores zero-padded frames in PoseEncoder attention                               |
| Freeze TimeSformer     | `model.py`              | Lower 8 of 12 blocks frozen — saves 60% GPU memory                                |

---

## Metrics & Checkpoints

During training, metrics are tracked and checkpoints are saved to the `model-training-checkpoints/` folder. Due to GitHub's file size limits, only the text-based progress files are kept in this repository.

| File                    | Location                              | Description                                                    |
| ----------------------- | ------------------------------------- | -------------------------------------------------------------- |
| `Epoch-N.txt`           | `training_info/`                      | Per-epoch logs: Train Loss, Val Loss, BLEU-1, BLEU-4, LR       |
| `best_epoch_info.txt`   | `model-training-checkpoints/`         | Best epoch number, val loss, BLEU scores                       |
| `bleu_best.txt`         | `model-training-checkpoints/`         | BLEU-1, BLEU-2, BLEU-4 at best model epoch                     |
| `confusion_best.txt`    | `model-training-checkpoints/`         | Top 10 confused sign pairs (e.g. "eat" confused as "drink")    |

### 📥 Downloading the Large Model Checkpoints

The actual PyTorch model weights (`.pth` files) are too large for GitHub and have been uploaded to our **[Hugging Face Repository](https://huggingface.co/ayush2635/sanket-isl-translator)**.

*   **`checkpoint_latest.pth`**: Full resume checkpoint (model + optimizer + scheduler + epoch state). Download this from Hugging Face if you wish to **resume training** from where it left off. Place it inside the `model-training-checkpoints/` folder.
*   **`model_best.pth`**: Best validation loss checkpoint. This is the final model you should download and place in the `Sanket - ISL Translator/weights/` folder for inference/demo purposes.

**TensorBoard Metrics (live during training):**

- `Training/Batch_Loss` — per batch
- `Training/Epoch_Loss` — per epoch
- `Validation/Epoch_Loss` — per epoch
- `Metrics/BLEU-1` — per epoch ← real translation quality
- `Metrics/BLEU-4` — per epoch ← real translation quality

---



## How to Run Training Locally or on AWS

To train on AWS SageMaker (Spot Instances):
```bash
cd "Sanket Training Scripts"
python launch_spot_training.py
```
- Type `y` to wipe old checkpoints (fresh start — **recommended** after architecture changes)
- Training submits to `ml.g5.xlarge` (A10G 24GB) on Spot pricing (~$0.42/hr)
- Monitor: AWS Console → SageMaker → Training Jobs
- Best model is automatically synced to your designated S3 bucket.

To train locally:
1. **Prerequisite:** Ensure you have created and activated the Python virtual environment as described in the root repository `README.md`, and installed the required dependencies.
2. Ensure your dataset is extracted and preprocessed.
3. Run the main training loop (you will need a GPU with at least 16GB VRAM):
```bash
python model/train.py
```

## 🚀 How to Improve This Model in the Future

If you are a future student, researcher, or developer looking to improve this translation system, here are the best areas to focus on:

### 1. Enhance the Dataset
Currently, the model is trained on the INCLUDE dataset (~4,284 videos). Deep learning models are extremely data-hungry. 
- **Action:** Add more signs by integrating the WLASL dataset or recording your own data. Update the `INCLUDE_Labels.csv` file and retrain.

### 2. Upgrade the Vision Encoder
The current model uses `TimeSformer` (finetuned on Kinetics-400) for processing the video frames. 
- **Action:** You can swap this out in `model/model.py` for more modern video transformers like **Video Swin Transformer** or **Uniformer**. These might provide better spatial-temporal feature extraction for hand signs.

### 3. Upgrade the Language Model Decoder
We currently use `t5-base` (220M parameters) because it fits within the VRAM limits.
- **Action:** If you have access to a 40GB+ GPU (like an A100), you can upgrade the decoder to `t5-large` or even experiment with a small LLM (like LLaMA-3 8B or Mistral) for the text generation phase, which would eliminate the need for the Gemini API post-processing entirely.

### 4. Better Pose Features
Currently, we extract MediaPipe holistic features (195 floats per frame) as raw coordinates.
- **Action:** Instead of feeding raw coordinates to the `PoseEncoder`, calculate joint angles and bone vectors. This makes the pose data invariant to camera distance and user position, drastically improving accuracy! You can modify this preprocessing step in `Dataset/extract_mediapipe.py`.

### 5. Hyperparameter Tuning
- **Action:** Experiment with the `label_smoothing` value, the `Dropout` rate, and the learning rate schedules in `model/train.py`. You might find a better configuration that prevents overfitting even more effectively.
