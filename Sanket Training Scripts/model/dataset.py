import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from transformers import AutoTokenizer

# Pre-load tokenizer once at module level to avoid repeated downloads
_TOKENIZER = None

def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained('t5-base')
    return _TOKENIZER


class DualStreamDataset(Dataset):
    """
    Custom PyTorch Dataset for Dual-Stream GMT-Former.
    Loads both MediaPipe pose tensors (.npy) and raw video frames (.MOV/.mp4) simultaneously.
    Returns T5-tokenized English labels as training targets instead of raw class integers.
    """
    def __init__(self, csv_file, root_dir, max_frames=8, is_training=True):
        """
        Args:
            csv_file (string): Path to the csv file with annotations (INCLUDE_Labels.csv).
            root_dir (string): Directory with all the datasets (INCLUDE_DATASET folder).
            max_frames (int): Number of frames to sample from each video.
            is_training (bool): If True, applies data augmentation. If False, clean eval mode.
        """
        self.data_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.max_frames = max_frames
        self.is_training = is_training
        self.tokenizer = get_tokenizer()

        # Standard clean video transform (always applied)
        self.base_transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
        ])

        # Training augmentation transform — only applied during Phase 1 & 2 training
        self.aug_transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(p=0.5),      # Sign language can be left or right handed
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            T.RandomAffine(degrees=8, translate=(0.08, 0.08)),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_frame)

    def _sample_indices(self, total_frames):
        """Evenly sample frames across the video to reach max_frames"""
        if total_frames <= self.max_frames:
            indices = np.arange(total_frames).tolist()
            indices += [total_frames - 1] * (self.max_frames - total_frames)
        else:
            indices = np.linspace(0, total_frames - 1, self.max_frames, dtype=int).tolist()
        return indices

    def _load_video(self, video_path):
        """Loads and samples RGB frames from a .MOV or .mp4 file"""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        transform = self.aug_transform if self.is_training else self.base_transform

        if total_frames == 0:
            frames = []
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            total_frames = len(frames)
            sampled_indices = self._sample_indices(total_frames)
            sampled_frames = [frames[i] for i in sampled_indices]
        else:
            sampled_indices = self._sample_indices(total_frames)
            sampled_frames = []
            for idx in sampled_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    sampled_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                else:
                    sampled_frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        cap.release()

        video_tensor = []
        for frame in sampled_frames:
            tensor = transform(frame)
            video_tensor.append(tensor)

        return torch.stack(video_tensor)  # [T, C, H, W]

    def _load_pose(self, npy_path):
        """Loads and samples the MediaPipe coordinate tensor"""
        pose_data = np.load(npy_path)
        total_frames = pose_data.shape[0]
        sampled_indices = self._sample_indices(total_frames)
        sampled_pose = pose_data[sampled_indices, :]

        pose_tensor = torch.from_numpy(sampled_pose).float()

        # Add Gaussian noise during training for regularization
        if self.is_training:
            pose_tensor = pose_tensor + torch.randn_like(pose_tensor) * 0.02

        return pose_tensor  # [T, 195]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # Get paths from CSV (replace Windows backslashes for AWS compatibility)
        rel_npy_path = self.data_frame.iloc[idx, 0].replace('\\', '/')
        label_str = self.data_frame.iloc[idx, 1]

        abs_npy_path = os.path.join(self.root_dir, rel_npy_path)

        # Find the accompanying video file
        base_path = abs_npy_path.rsplit('.', 1)[0]
        if os.path.exists(base_path + '.MOV'):
            abs_vid_path = base_path + '.MOV'
        elif os.path.exists(base_path + '.mp4'):
            abs_vid_path = base_path + '.mp4'
        elif os.path.exists(base_path + '.mov'):
            abs_vid_path = base_path + '.mov'
        elif os.path.exists(base_path + '.MP4'):
            abs_vid_path = base_path + '.MP4'
        else:
            raise FileNotFoundError(f"Missing video file for {abs_npy_path}")

        # 1. Load Data Streams
        video_tensor = self._load_video(abs_vid_path)
        pose_tensor = self._load_pose(abs_npy_path)

        # 2. Tokenize the English label string properly for T5
        # This is the critical fix — we train T5 on real English tokens, not class integers.
        encoded = self.tokenizer(
            label_str,
            return_tensors='pt',
            padding='max_length',
            max_length=8,          # Single words never exceed 8 tokens
            truncation=True
        )
        target_input_ids = encoded['input_ids'].squeeze(0)           # [8]
        target_attention_mask = encoded['attention_mask'].squeeze(0) # [8]

        return {
            'video': video_tensor,
            'pose': pose_tensor,
            'target_input_ids': target_input_ids,
            'target_attention_mask': target_attention_mask,
            'target_text': label_str
        }


if __name__ == "__main__":
    print("Testing DualStreamDataset with T5 tokenized labels...")
    dataset = DualStreamDataset(
        csv_file=r"D:\GMT - FORMER (FINAL YEAR PROJECT)\Dataset\INCLUDE_DATASET\INCLUDE_Labels.csv",
        root_dir=r"D:\GMT - FORMER (FINAL YEAR PROJECT)\Dataset\INCLUDE_DATASET",
        max_frames=8,
        is_training=True
    )
    print(f"Total Database Size: {len(dataset)} items")

    sample = dataset[0]
    print(f"\nSample 0 loaded successfully:")
    print(f"Target Label: '{sample['target_text']}'")
    print(f"Target Token IDs: {sample['target_input_ids'].tolist()}")
    print(f"Video Tensor Shape: {sample['video'].shape}")
    print(f"Pose Tensor Shape:  {sample['pose'].shape}")
