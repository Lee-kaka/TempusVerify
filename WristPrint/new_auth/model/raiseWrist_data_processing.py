import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ==================== 1. 读取原始数据 ====================
df_raw = pd.read_csv("data/user0.csv")

# 时间戳
t_original = df_raw['seconds_elapsed'].values

# 加速度计三轴
a_x = df_raw['accelerationX'].values
a_y = df_raw['accelerationY'].values
a_z = df_raw['accelerationZ'].values

# 陀螺仪三轴
g_x = df_raw['rotationRateX'].values
g_y = df_raw['rotationRateY'].values
g_z = df_raw['rotationRateZ'].values

# ==================== 2. 预处理函数 ====================

def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, data)

def normalize(data):
    return (data - np.mean(data)) / np.std(data)

# ==================== 3. 加速度计预处理 ====================

# 加速度计带通滤波 (0.5-15Hz)
a_x_filtered = butter_bandpass_filter(a_x, lowcut=0.5, highcut=15, fs=100)
a_y_filtered = butter_bandpass_filter(a_y, lowcut=0.5, highcut=15, fs=100)
a_z_filtered = butter_bandpass_filter(a_z, lowcut=0.5, highcut=15, fs=100)

# 归一化
a_x_norm = normalize(a_x_filtered)
a_y_norm = normalize(a_y_filtered)
a_z_norm = normalize(a_z_filtered)

# 欧几里得融合
fused_acceleration = np.sqrt(a_x_norm**2 + a_y_norm**2 + a_z_norm**2)

# ==================== 4. 陀螺仪预处理 ====================

# 陀螺仪低通滤波 (15Hz)
g_x_filtered = butter_lowpass_filter(g_x, cutoff=15, fs=100)
g_y_filtered = butter_lowpass_filter(g_y, cutoff=15, fs=100)
g_z_filtered = butter_lowpass_filter(g_z, cutoff=15, fs=100)

# 归一化
g_x_norm = normalize(g_x_filtered)
g_y_norm = normalize(g_y_filtered)
g_z_norm = normalize(g_z_filtered)

# 欧几里得融合
fused_gyroscope = np.sqrt(g_x_norm**2 + g_y_norm**2 + g_z_norm**2)

# ==================== 5. 事件检测 (基于陀螺仪融合信号) ====================

def endpoint_detection_auto(signal, fs=100, frame_size=0.2, hop_size=0.1,
                            energy_factor=2.0, amp_factor=1.5, plot=False):
    """
    自动门限端点检测（基于能量和幅度变化）

    参数：
        signal：归一化后的信号
        fs：采样率
        frame_size：帧长（秒）
        hop_size：帧移（秒）
        energy_factor：能量阈值 = 平均能量 × energy_factor
        amp_factor：幅度变化阈值 = 平均幅度变化 × amp_factor
        plot：是否绘制能量和幅度曲线
    返回：
        检测到的动作段 [(start_idx, end_idx)], 能量序列，幅度差序列，帧起始位置
    """
    frame_len = int(frame_size * fs)
    hop_len = int(hop_size * fs)

    energy, amp_diff, indices = [], [], []

    # 分帧计算特征
    for i in range(0, len(signal) - frame_len, hop_len):
        frame = signal[i:i + frame_len]
        energy.append(np.sum(frame ** 2))
        amp_diff.append(np.mean(np.abs(np.diff(frame))))
        indices.append(i)

    energy = np.array(energy)
    amp_diff = np.array(amp_diff)
    indices = np.array(indices)

    # 自动计算门限
    energy_thresh = np.mean(energy) * energy_factor
    amp_thresh = np.mean(amp_diff) * amp_factor

    print(f"自动计算能量阈值: {energy_thresh:.4f}")
    print(f"自动计算幅度阈值: {amp_thresh:.4f}")



    # 双门限检测有效帧
    valid_mask = (energy > energy_thresh) & (amp_diff > amp_thresh)
    valid_starts = indices[valid_mask]

    # 合并连续帧为有效段
    segments = []
    if len(valid_starts) > 0:
        current_segment = [valid_starts[0]]
        for idx in valid_starts[1:]:
            if idx - current_segment[-1] <= hop_len:
                current_segment.append(idx)
            else:
                start = current_segment[0]
                end = current_segment[-1] + frame_len
                segments.append((start, end))
                current_segment = [idx]
        # 处理最后一个段
        if current_segment:
            start = current_segment[0]
            end = current_segment[-1] + frame_len
            segments.append((start, end))

    # 可选绘制能量和幅度曲线
    if plot:
        fig, axs = plt.subplots(2, 1, figsize=(10, 6))
        axs[0].plot(indices / fs, energy, label='Energy')
        axs[0].axhline(energy_thresh, color='red', linestyle='--', label='Energy Threshold')
        axs[0].set_ylabel('Energy')
        axs[0].legend()
        axs[0].grid()

        axs[1].plot(indices / fs, amp_diff, label='Amplitude Difference')
        axs[1].axhline(amp_thresh, color='red', linestyle='--', label='Amplitude Threshold')
        axs[1].set_xlabel('Time (s)')
        axs[1].set_ylabel('Amplitude Difference')
        axs[1].legend()
        axs[1].grid()

        plt.tight_layout()
        plt.show()

    return segments, energy, amp_diff, indices


# 检测动作段
segments, energy, amp_diff, frame_indices = endpoint_detection_auto(
    fused_gyroscope,
    fs=100,
    energy_factor=0.05,
    amp_factor=0.3,
    plot=False  # 可选，是否画能量和幅度曲线
)

# ==================== 6. 根据动作段截取并合并数据 ====================

valid_data = []

for event_id, (start, end) in enumerate(segments, start=1):
    df_segment = pd.DataFrame({
        'seconds_elapsed': t_original[start:end],
        # 'fused_acceleration': fused_acceleration[start:end],
        # 'fused_gyroscope': fused_gyroscope[start:end],
        'acc_x': a_x_norm[start:end],
        'acc_y': a_y_norm[start:end],
        'acc_z': a_z_norm[start:end],
        'gyro_x': g_x_norm[start:end],
        'gyro_y': g_y_norm[start:end],
        'gyro_z': g_z_norm[start:end],
        'event_id': event_id  # 添加事件编号
    })
    df_segment['user_id'] = 0
    valid_data.append(df_segment)

# 合并所有段落
df_valid = pd.concat(valid_data, ignore_index=True)

# 保存到单个CSV
df_valid.to_csv("processed_data_2/user0_valid_segments.csv", index=False)

# print("\n有效段数据已保存到：processed_data/user0_valid_segments_combined.csv")

# 打印有效段时间
time = df_raw['seconds_elapsed'].values
print("检测到的有效段：")
for i, (start, end) in enumerate(segments):
    print(f"段{i + 1}: {time[start]:.2f}s - {time[end]:.2f}s")
