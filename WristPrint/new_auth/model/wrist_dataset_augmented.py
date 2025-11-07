import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

class AugmentedWristDataset(Dataset):
    def __init__(self, folder_path, augment=True, augment_times=3):
        self.samples = []

        for file in os.listdir(folder_path):
            if not file.endswith("_valid_segments.csv"):
                continue
            df = pd.read_csv(os.path.join(folder_path, file))
            for event_id in df['event_id'].unique():
                segment = df[df['event_id'] == event_id]
                acc = segment[['acc_x', 'acc_y', 'acc_z']].values
                gyro = segment[['gyro_x', 'gyro_y', 'gyro_z']].values
                signal = np.concatenate([acc, gyro], axis=1)  # shape (T, 6)
                label = int(segment['user_id'].iloc[0])

                self.samples.append((torch.tensor(signal, dtype=torch.float32), label))

                if augment:
                    for _ in range(augment_times):
                        aug_signal = self.augment_signal(signal)
                        self.samples.append((torch.tensor(aug_signal, dtype=torch.float32), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    # ===========增强或加入早停===============
    def augment_signal(self, signal):
        signal = self.add_gaussian_noise(signal)
        signal = self.random_time_scaling(signal)
        signal = self.random_time_shift(signal)
        signal = self.random_axis_scaling(signal)
        return signal

    def add_gaussian_noise(self, signal, std=0.01):
        noise = np.random.normal(0, std, size=signal.shape)
        return signal + noise

    def random_time_scaling(self, signal, scale_range=(0.8, 1.2)):
        scale = np.random.uniform(*scale_range)
        length = int(len(signal) * scale)
        idx = np.linspace(0, len(signal)-1, num=length)
        resampled = np.array([np.interp(idx, np.arange(len(signal)), signal[:, i]) for i in range(signal.shape[1])]).T
        return resampled

    def random_time_shift(self, signal, shift_ratio=0.1):
        max_shift = int(len(signal) * shift_ratio)
        shift = np.random.randint(-max_shift, max_shift)
        if shift > 0:
            return np.pad(signal, ((shift, 0), (0, 0)), mode='edge')[:-shift]
        elif shift < 0:
            return np.pad(signal, ((0, -shift), (0, 0)), mode='edge')[-shift:]
        else:
            return signal

    def random_axis_scaling(self, signal, scale_range=(0.9, 1.1)):
        scale = np.random.uniform(*scale_range, size=(1, signal.shape[1]))
        return signal * scale

# === collate_fn 保持不变 ===
def collate_fn(batch):
    sequences, labels = zip(*batch)
    padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    return padded, torch.tensor(labels), [seq.shape[0] for seq in sequences]