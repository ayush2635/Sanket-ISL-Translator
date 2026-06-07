import torch
import torch.nn as nn
from transformers import AutoModel, T5ForConditionalGeneration


class PoseEncoder(nn.Module):
    """
    Lightweight Temporal Encoder for the MediaPipe 3D coordinate stream.
    Transforms shape [Batch, Frames, 195] into [Batch, Frames, Hidden_Dim].
    Now supports src_key_padding_mask to ignore zero-padded frames.
    """
    def __init__(self, input_dim=195, hidden_dim=768, num_layers=2):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, poses, src_key_padding_mask=None):
        # poses shape: [B, T, 195]
        x = self.fc_in(poses)  # [B, T, 768]
        # Mask ignores zero-padded frames so they don't corrupt attention
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)  # [B, T, 768]
        return x


class GatedCrossModalFusion(nn.Module):
    """
    Intelligently merges the TimeSformer features (RGB) with the PoseEncoder features.
    Learns to dynamically weight which stream is more important frame-by-frame.
    """
    def __init__(self, dim=768):
        super().__init__()
        self.visual_gate = nn.Linear(dim * 2, dim)
        self.pose_gate = nn.Linear(dim * 2, dim)
        self.sigmoid = nn.Sigmoid()
        self.out_proj = nn.Linear(dim * 2, dim)

    def forward(self, vis_features, pose_features):
        concat_feat = torch.cat((vis_features, pose_features), dim=-1)  # [B, SeqLen, 1536]
        vis_g = self.sigmoid(self.visual_gate(concat_feat))
        pose_g = self.sigmoid(self.pose_gate(concat_feat))
        gated_vis = vis_features * vis_g
        gated_pose = pose_features * pose_g
        fused = torch.cat((gated_vis, gated_pose), dim=-1)  # [B, SeqLen, 1536]
        out = self.out_proj(fused)  # [B, SeqLen, 768]
        return out


class DualStreamGMTFormer(nn.Module):
    """
    The GMT-Former Architecture for Continuous Sign Language Translation.
    Dual input streams (RGB + 3D Pose) fused into a T5 Language Model head.

    Improvements:
    - Dropout(0.3) before T5 to reduce overfitting
    - Pose padding mask to ignore zero-padded frames
    - bfloat16-safe (no GradScaler needed on A10G)
    - Gradient checkpointing enabled for memory efficiency
    - Label smoothing via PyTorch CrossEntropyLoss (compatible with transformers<4.40.0)
    """
    def __init__(self, t5_model_name='t5-base', visual_model_name='facebook/timesformer-base-finetuned-k400'):
        super().__init__()

        # 1. Video Encoder (TimeSformer)
        print("[*] Initializing TimeSformer Vision Encoder...")
        self.video_encoder = AutoModel.from_pretrained(visual_model_name)
        visual_out_dim = self.video_encoder.config.hidden_size  # 768

        # Partially freeze TimeSformer lower 8 of 12 blocks
        # TimesformerModel via AutoModel stores blocks at .timesformer.encoder.layer
        # Fallback paths tried in order to handle different HuggingFace versions
        frozen_count = 0
        ts_layer_paths = [
            lambda m: m.timesformer.encoder.layer,   # TimesformerModel (most common via AutoModel)
            lambda m: m.encoder.layer,               # Direct encoder access
            lambda m: m.timesformer.encoder.layers,  # Alternative naming
        ]
        for path_fn in ts_layer_paths:
            try:
                layers = path_fn(self.video_encoder)
                for i, layer in enumerate(layers):
                    if i < 8:
                        for param in layer.parameters():
                            param.requires_grad = False
                        frozen_count += 1
                print(f"[*] Froze {frozen_count} lower TimeSformer blocks successfully.")
                break
            except AttributeError:
                continue
        if frozen_count == 0:
            print("[!] WARNING: Could not find TimeSformer layer path. Blocks NOT frozen. Training will continue.")

        # 2. Pose Encoder
        print("[*] Initializing PoseEncoder...")
        self.pose_encoder = PoseEncoder(input_dim=195, hidden_dim=visual_out_dim)

        # 3. Cross-Modal Fusion
        self.fusion = GatedCrossModalFusion(dim=visual_out_dim)

        # 4. Dimension mapper + Dropout before T5
        # Dropout(0.3) acts as strong regularizer — directly reduces overfitting
        self.dim_mapper = nn.Linear(visual_out_dim, 768)
        self.pre_t5_dropout = nn.Dropout(p=0.3)

        # 5. T5 Text Decoder
        print("[*] Initializing T5 Language Decoder...")
        self.text_decoder = T5ForConditionalGeneration.from_pretrained(t5_model_name)

        # Enable gradient checkpointing to allow batch_size=4 within A10G VRAM
        # Wrapped in try/except as TimeSformer support may vary by transformers version
        print("[*] Enabling Gradient Checkpointing...")
        try:
            self.video_encoder.gradient_checkpointing_enable()
            print("[*] TimeSformer gradient checkpointing: ON")
        except Exception as e:
            print(f"[!] TimeSformer gradient checkpointing not supported: {e}. Continuing without it.")
        try:
            self.text_decoder.gradient_checkpointing_enable()
            print("[*] T5 gradient checkpointing: ON")
        except Exception as e:
            print(f"[!] T5 gradient checkpointing not supported: {e}. Continuing without it.")

    def _build_pose_mask(self, pose_tensors):
        """
        Builds a boolean padding mask for zero-padded pose frames.
        Returns True where frames are zero-padded (should be ignored by attention).
        """
        # A frame is "padded" if all 195 coordinates are exactly zero
        is_padding = (pose_tensors.abs().sum(dim=-1) == 0)  # [B, T]
        return is_padding

    def forward(self, video_tensors, pose_tensors, target_input_ids=None, target_attention_mask=None):
        """
        video_tensors: [Batch, Frames, Channels, Height, Width]
        pose_tensors:  [Batch, Frames, 195]
        target_input_ids: T5 tokenized English sentence (training only)
        """
        b, t, c, h, w = video_tensors.shape

        # 1. Extract Visual Features
        video_outputs = self.video_encoder(video_tensors)
        vis_features = video_outputs.last_hidden_state  # [B, T*196+1, 768]

        # Drop CLS token and mean-pool spatial patches → 1 vector per frame
        vis_feat_no_cls = vis_features[:, 1:, :]
        vis_feat_reshaped = vis_feat_no_cls.view(b, t, -1, vis_feat_no_cls.shape[-1])
        vis_frame_level = vis_feat_reshaped.mean(dim=2)  # [B, T, 768]

        # 2. Extract Pose Features (with padding mask)
        pose_mask = self._build_pose_mask(pose_tensors)
        pose_features = self.pose_encoder(pose_tensors, src_key_padding_mask=pose_mask)  # [B, T, 768]

        # 3. Gated Fusion
        fused_features = self.fusion(vis_frame_level, pose_features)  # [B, T, 768]

        # 4. Project to T5 dimension + apply Dropout
        encoder_hidden_states = self.pre_t5_dropout(self.dim_mapper(fused_features))  # [B, T, 768]

        # 5. Language Generation
        if target_input_ids is not None:
            # Training: Get logits from T5, then apply label smoothing manually.
            # NOTE: transformers<4.40.0 does NOT support label_smoothing as a direct T5 param.
            # Using PyTorch's CrossEntropyLoss with label_smoothing=0.1 achieves the same effect.
            outputs = self.text_decoder(
                inputs_embeds=encoder_hidden_states,
                labels=target_input_ids,
                decoder_attention_mask=target_attention_mask,
            )
            # Apply label smoothing manually via PyTorch (compatible with any transformers version)
            logits = outputs.logits  # [B, SeqLen, VocabSize]
            loss_fct = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=-100)
            loss = loss_fct(
                logits.view(-1, logits.size(-1)),   # [B*SeqLen, VocabSize]
                target_input_ids.view(-1)            # [B*SeqLen]
            )
            return loss

        else:
            # Inference: generate token IDs autoregressively
            generated_ids = self.text_decoder.generate(
                inputs_embeds=encoder_hidden_states,
                max_new_tokens=10,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2,
                length_penalty=1.0
            )
            return generated_ids


if __name__ == "__main__":
    print("Testing DualStreamGMTFormer...")
    model = DualStreamGMTFormer()
    dummy_video = torch.rand(2, 8, 3, 224, 224)
    dummy_pose = torch.rand(2, 8, 195)
    print("Running inference forward pass...")
    try:
        with torch.no_grad():
            output_tokens = model(dummy_video, dummy_pose)
        print(f"Success! Output token shape: {output_tokens.shape}")
    except Exception as e:
        print(f"Error: {e}")
