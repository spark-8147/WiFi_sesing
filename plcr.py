import os
import json
import numpy as np
from scipy.signal import butter, filtfilt, stft
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = max(1e-9, lowcut / nyq)
    high = min(1.0 - 1e-9, highcut / nyq)
    if low >= high:
        raise ValueError(f"低截止 {low} >= 高截止 {high}")
    b, a = butter(order, [low, high], btype='band')
    return b, a


def bandpass_filter(data, lowcut, highcut, fs, order=4, axis=0):
    """对 data 沿指定轴进行带通滤波"""
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, data, axis=axis)



def select_top_correlated_subcarriers(power, top_k=20):
    """
    power: shape (T, nRx, n_sc)
    返回选中的子载波索引（在n_sc维度上的索引列表）
    """
    n_sc = power.shape[2]
    # 将所有接收链路的功率合并，以提高相关性计算稳定性
    merged_power = power.reshape(-1, n_sc)  # (T*nRx, n_sc)
    corr_mat = np.corrcoef(merged_power.T)  # (n_sc, n_sc)
    # 每个子载波与其他子载波的平均相关系数
    mean_corr = np.mean(corr_mat, axis=1)
    top_indices = np.argsort(mean_corr)[-top_k:][::-1]
    return top_indices


def plot_csi_amplitude(amplitude, pkt_infos, max_subcarriers=14, decimate=1, save_dir=None):
    """
    可视化所有接收天线上选定的子载波的CSI幅度（dB）随时间的变化。

    参数：
        amplitude: numpy array, shape (T, nRx, n_sc)
        pkt_infos: list of dict, 至少包含 'sc_idx' 键，表示子载波索引列表
        max_subcarriers: int, 最多显示的子载波数量（选择前 max_subcarriers 个或均匀间隔）
        decimate: int, 抽稀因子，用于减少绘图点数（如 decimate=10 每10个点画一个）
        save_dir: str or None, 如果提供则保存图像到该目录
    """
    T, nRx, n_sc = amplitude.shape
    sc_idx = pkt_infos[0]['sc_idx']  # 子载波原始索引列表（例如 [-28,-24,...]）

    # 选择要绘制的子载波：如果 n_sc > max_subcarriers，则均匀采样 max_subcarriers 个
    if n_sc > max_subcarriers:
        indices = np.linspace(0, n_sc - 1, max_subcarriers, dtype=int)
    else:
        indices = np.arange(n_sc)
    selected_sc = [sc_idx[i] for i in indices]
    n_plot_sc = len(selected_sc)

    # 抽稀数据
    if decimate > 1:
        amplitude = amplitude[::decimate, :, :]

    T_plot = amplitude.shape[0]
    time_axis = np.arange(T_plot)

    # 对每个 RX 单独绘图
    for rx in range(nRx):
        plt.figure(figsize=(14, 6))
        for i, sc_idx_orig in enumerate(selected_sc):
            # 获取该子载波的幅度（所有时间点）
            amp_series = amplitude[:, rx, indices[i]]
            amp_db = 20 * np.log10(amp_series + 1e-12)  # dB

            plt.plot(time_axis, amp_db, label=f'SC {sc_idx_orig}')

        plt.title(f'CSI Amplitude (dB) - RX {rx + 1} (nRx={nRx})')
        plt.xlabel('Packet Index (time)')
        plt.ylabel('Amplitude (dB)')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper right', ncol=2, fontsize=8)
        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'amplitude_rx{rx + 1}.png')
            plt.savefig(save_path, dpi=150)
            print(f"Saved: {save_path}")
        plt.show()

    # 可选：绘制所有RX的平均幅度（便于观察整体信号强度）
    plt.figure(figsize=(12, 4))
    mean_amp_db = 20 * np.log10(np.mean(amplitude, axis=(1, 2)) + 1e-12)
    plt.plot(time_axis, mean_amp_db, linewidth=1)
    plt.title('Mean CSI Amplitude over all RX & subcarriers (dB)')
    plt.xlabel('Packet Index')
    plt.ylabel('Mean Amplitude (dB)')
    plt.grid(True)
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'mean_amplitude.png'), dpi=150)
    plt.show()



def plot_csi_amplitude_filter_comparison(amplitude, timestamps, pkt_infos,
                                         lowcut=2.0, highcut=None,
                                         max_subcarriers=14, decimate=1,
                                         rx_to_plot=None,
                                         save_dir=None):
    """
    绘制指定接收天线上选定子载波的CSI幅度（dB）在带通滤波前后的对比图（上下布局）。
    """
    T, nRx, n_sc = amplitude.shape
    sc_idx = pkt_infos[0]['sc_idx']

    # 确定要绘制的天线索引
    if rx_to_plot is None:
        rx_indices = list(range(nRx))
    elif isinstance(rx_to_plot, int):
        rx_indices = [rx_to_plot]
    else:
        rx_indices = list(rx_to_plot)

    for rx in rx_indices:
        if rx < 0 or rx >= nRx:
            raise ValueError(f"RX索引 {rx} 超出范围 [0, {nRx-1}]")

    # 估算采样率
    diffs = np.diff(timestamps)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        raise ValueError("无效时间戳")
    fs = 1.0 / (np.median(diffs) * 1e-6)
    print(f"采样率: {fs:.2f} Hz")

    if highcut is None:
        highcut = fs / 2 * 0.95
    if highcut <= lowcut:
        raise ValueError(f"highcut ({highcut}) <= lowcut ({lowcut})")
    print(f"带通滤波范围: {lowcut} - {highcut} Hz")

    # 子载波选择
    if n_sc > max_subcarriers:
        indices = np.linspace(0, n_sc - 1, max_subcarriers, dtype=int)
    else:
        indices = np.arange(n_sc)
    selected_sc = [sc_idx[i] for i in indices]

    # 带通滤波
    print("正在对数据进行带通滤波...")
    amplitude_filtered = bandpass_filter(amplitude, lowcut, highcut, fs, axis=0)

    # 抽稀
    if decimate > 1:
        amplitude = amplitude[::decimate, :, :]
        amplitude_filtered = amplitude_filtered[::decimate, :, :]
    T_plot = amplitude.shape[0]
    packet_index = np.arange(T_plot)

    # 对每个指定的RX绘图（上下布局）
    for rx in rx_indices:
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)  # 2行1列，共享x轴

        # 上图：原始幅度
        for i, sc_idx_orig in enumerate(selected_sc):
            amp_series = amplitude[:, rx, indices[i]]
            amp_db = 20 * np.log10(amp_series + 1e-12)
            axes[0].plot(packet_index, amp_db, label=f'SC {sc_idx_orig}')
        axes[0].set_title(f'Original Amplitude (dB) - RX {rx+1}')
        axes[0].set_ylabel('Amplitude (dB)')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc='upper right', ncol=2, fontsize=8)

        # 下图：滤波后幅度
        for i, sc_idx_orig in enumerate(selected_sc):
            amp_series_filt = amplitude_filtered[:, rx, indices[i]]
            amp_db_filt = 20 * np.log10(amp_series_filt + 1e-12)
            axes[1].plot(packet_index, amp_db_filt, label=f'SC {sc_idx_orig}')
        axes[1].set_title(f'Bandpassed ({lowcut}-{highcut:.1f} Hz) - RX {rx+1}')
        axes[1].set_xlabel('Packet Index')
        axes[1].set_ylabel('Amplitude (dB)')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc='upper right', ncol=2, fontsize=8)

        plt.suptitle(f'CSI Amplitude Before and After Filtering (fs={fs:.1f} Hz, decimate={decimate})')
        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'filter_comparison_rx{rx+1}_vertical.png')
            plt.savefig(save_path, dpi=150)
            print(f"Saved: {save_path}")
        plt.show()

    # 平均幅度对比图（也改为上下布局，但按用户习惯可以保持原样，这里也改为上下？根据需求，用户未要求改平均图，故保持原状）
    for rx in rx_indices:
        mean_orig_db = 20 * np.log10(np.mean(amplitude[:, rx, :], axis=1) + 1e-12)
        mean_filt_db = 20 * np.log10(np.mean(amplitude_filtered[:, rx, :], axis=1) + 1e-12)
        plt.figure(figsize=(12, 4))
        plt.plot(packet_index, mean_orig_db, label='Original', alpha=0.7)
        plt.plot(packet_index, mean_filt_db, label='Bandpassed', alpha=0.7)
        plt.title(f'Mean CSI Amplitude (over all subcarriers) - RX {rx+1} (dB)')
        plt.xlabel('Packet Index')
        plt.ylabel('Mean Amplitude (dB)')
        plt.grid(True)
        plt.legend()
        if save_dir:
            plt.savefig(os.path.join(save_dir, f'mean_amplitude_comparison_rx{rx+1}.png'), dpi=150)
        plt.show()


# ========================== 动态规划提取主频 ==========================
def extract_plcr_abs(magnitude, f, t, max_freq_change_bins=1):
    """从时频谱图中提取最大能量路径（频率轨迹）"""
    n_freq, n_time = magnitude.shape
    dp = magnitude.copy()
    path = np.zeros((n_freq, n_time), dtype=int)
    for ti in range(1, n_time):
        for fi in range(n_freq):
            low = max(0, fi - max_freq_change_bins)
            high = min(n_freq, fi + max_freq_change_bins + 1)
            prev = dp[low:high, ti-1]
            best_idx = np.argmax(prev)
            dp[fi, ti] = magnitude[fi, ti] + prev[best_idx]
            path[fi, ti] = low + best_idx
    best_last = np.argmax(dp[:, -1])
    freq_idx = [best_last]
    for ti in range(n_time-1, 0, -1):
        best_last = path[best_last, ti]
        freq_idx.insert(0, best_last)
    freq_idx = np.array(freq_idx)
    freqs_hz = f[freq_idx]
    return freqs_hz, t

# ========================== 符号估计（基于子载波互相关） ==========================
def estimate_plcr_sign(power_single, selected_sc, fs):
    """
    使用同一接收天线上两个子载波的功率序列互相关估计全局符号。
    power_single: (T, n_sc) 单个天线的功率（线性，未经滤波）
    selected_sc: 选中的子载波索引列表
    返回符号序列 (T,)，取值为 +1 或 -1
    """
    if len(selected_sc) < 2:
        return np.ones(power_single.shape[0])
    # 选择两个间隔最远的子载波
    sc1 = selected_sc[0]
    sc2 = selected_sc[-1]
    sig1 = power_single[:, sc1]
    sig2 = power_single[:, sc2]
    # 归一化
    sig1 = (sig1 - np.mean(sig1)) / (np.std(sig1) + 1e-12)
    sig2 = (sig2 - np.mean(sig2)) / (np.std(sig2) + 1e-12)
    corr = np.correlate(sig1, sig2, mode='same')
    lags = np.arange(-len(sig1)//2, len(sig1)//2)
    tau = lags[np.argmax(corr)]
    # 根据 WiDir 论文：正时延表示长波长先变化 -> 目标朝向链路（根据实际校准可能需要取反）
    global_sign = -1 if tau > 0 else 1
    return global_sign * np.ones(len(sig1))

# ========================== 主函数：计算 PLCR（单天线） ==========================
def compute_plcr(session_dir, carrier_freq_hz=5.825e9, rx_index=0,
                 static_ref_ratio=1/3, lowcut=2.0, highcut=None,
                 top_k=20, plot=True, save_dir=None):
    """
    为指定的单个接收天线计算 PLCR。

    参数:
        session_dir: 数据会话目录（包含 csi_records 子目录）
        carrier_freq_hz: 载波频率 (Hz)
        rx_index: 天线索引 (0-based)
        static_ref_ratio: 后多少比例的数据作为静态参考 (默认 1/3)
        lowcut: 带通低截止 (Hz)
        highcut: 带通高截止 (Hz)，None 则自动设为 fs/2 * 0.95
        top_k: 选中的子载波数量
        plot: 是否绘制中间结果和最终 PLCR 曲线
        save_dir: 保存图像的目录，None 则不保存

    返回:
        plcr: (n_time,) PLCR 序列 (m/s)
        t_stft: STFT 时间轴 (s)
        info: 包含采样率、选定子载波等信息的字典
    """
    from sklearn.decomposition import PCA
    from scipy.interpolate import interp1d
    record_dir = os.path.join(session_dir, "csi_records")
    # 加载数据
    complex_csi = np.load(os.path.join(record_dir, "complex_csi.npy"))   # (T, nRx, n_sc)
    timestamps = np.load(os.path.join(record_dir, "timestamps.npy"))
    with open(os.path.join(record_dir, "pkt_infos.json"), 'r') as f:
        pkt_infos = json.load(f)

    T, nRx, n_sc = complex_csi.shape
    if rx_index >= nRx:
        raise ValueError(f"rx_index {rx_index} 超出范围 (0..{nRx-1})")

    # 1. 计算采样率
    diffs = np.diff(timestamps)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        raise ValueError("无效时间戳")
    fs = 1.0 / (np.median(diffs) * 1e-6)
    print(f"RX{rx_index+1}: 采样率 = {fs:.2f} Hz")

    if highcut is None:
        highcut = fs / 2 * 0.95
    if highcut <= lowcut:
        raise ValueError(f"高截止 {highcut} <= 低截止 {lowcut}，采样率过低")
    print(f"带通滤波范围: {lowcut} - {highcut:.2f} Hz")

    # 2. 提取该天线的 CSI 并去除静态背景（复数域）
    csi_rx = complex_csi[:, rx_index, :]                   # (T, n_sc)
    static_start = int(T * (1 - static_ref_ratio))
    static_csi = np.mean(csi_rx[static_start:], axis=0)    # (n_sc,)
    dynamic_csi = csi_rx - static_csi[np.newaxis, :]       # (T, n_sc)
    dynamic_power = np.abs(dynamic_csi) ** 2                # (T, n_sc)

    print(f"静态参考取自最后 {static_ref_ratio*100:.0f}% 数据 (包 {static_start}~{T-1})")

    # 3. 带通滤波（沿时间轴）
    power_filtered = bandpass_filter(dynamic_power, lowcut, highcut, fs, axis=0)   # (T, n_sc)

    # 4. 子载波选择：基于滤波后功率的方差（能量变化大的子载波）
    sc_var = np.var(power_filtered, axis=0)
    top_k = min(top_k, n_sc)
    selected_sc = np.argsort(sc_var)[-top_k:][::-1]
    print(f"选中的子载波索引: {selected_sc.tolist()}")

    power_selected = power_filtered[:, selected_sc]        # (T, top_k)

    # 5. PCA 降维
    if power_selected.shape[1] > 1:
        data_norm = (power_selected - np.mean(power_selected, axis=0, keepdims=True)) / (np.std(power_selected, axis=0, keepdims=True) + 1e-12)
        pca = PCA(n_components=1)
        principal = pca.fit_transform(data_norm).flatten()
    else:
        principal = power_selected.flatten()

    # 6. STFT
    nperseg = min(256, int(fs * 0.2))
    nperseg = nperseg if nperseg % 2 == 0 else nperseg + 1
    noverlap = nperseg // 2
    f, t_stft, Zxx = stft(principal, fs=fs, nperseg=nperseg, noverlap=noverlap)
    magnitude = np.abs(Zxx)   # (n_freq, n_time)

    # 7. 动态规划提取主频轨迹
    if len(t_stft) > 1:
        max_freq_change_bins = max(1, int(1.0 / (t_stft[1] - t_stft[0]) * 0.1))   # 10 Hz/s 限幅
    else:
        max_freq_change_bins = 1
    freqs_hz, _ = extract_plcr_abs(magnitude, f, t_stft, max_freq_change_bins)

    # 8. 转换为速度绝对值
    wavelength = 3e8 / carrier_freq_hz
    plcr_abs = np.abs(freqs_hz) * wavelength   # m/s

    # 9. 符号估计（使用动态功率原始序列，两个最远子载波）
    plcr_sign_full = estimate_plcr_sign(dynamic_power, selected_sc, fs)
    timestamps_sec = (timestamps - timestamps[0]) * 1e-6
    interp_sign = interp1d(timestamps_sec, plcr_sign_full, kind='nearest', fill_value='extrapolate')
    plcr_sign_stft = interp_sign(t_stft)
    plcr = plcr_abs * plcr_sign_stft

    # 10. 可视化
    if plot:
        # 10.1 平均幅度对比（原始动态功率 vs 滤波后）
        orig_mean = 20 * np.log10(np.mean(dynamic_power, axis=1) + 1e-12)
        filt_mean = 20 * np.log10(np.mean(power_filtered, axis=1) + 1e-12)
        plt.figure(figsize=(12, 4))
        plt.plot(np.arange(T), orig_mean, label='Original (dynamic)', alpha=0.7)
        plt.plot(np.arange(T), filt_mean, label='Bandpassed', alpha=0.7)
        plt.axvline(x=static_start, color='k', linestyle='--', alpha=0.5, label='Static ref start')
        plt.title(f'Mean Amplitude (all subcarriers) - RX {rx_index+1}')
        plt.xlabel('Packet Index')
        plt.ylabel('Amplitude (dB)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(os.path.join(save_dir, f'amp_comparison_rx{rx_index+1}.png'), dpi=150)
        plt.show()

        # 10.2 最终 PLCR 曲线
        plt.figure(figsize=(12, 4))
        plt.plot(t_stft, plcr, linewidth=1)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        plt.xlabel('Time (s)')
        plt.ylabel('PLCR (m/s)')
        plt.title(f'Path Length Change Rate - RX {rx_index+1}')
        plt.grid(True)
        if save_dir:
            plt.savefig(os.path.join(save_dir, f'plcr_rx{rx_index+1}.png'), dpi=150)
        plt.show()

        # 10.3 可选：功率比值（相对静态参考）
        power_ratio = dynamic_power / (static_csi[np.newaxis, :] ** 2 + 1e-12)
        power_ratio_db = 10 * np.log10(power_ratio + 1e-12)
        plt.figure(figsize=(12, 4))
        # 显示选中的子载波的功率比值（避免拥挤，只显示前5个）
        for i, sc in enumerate(selected_sc[:5]):
            plt.plot(np.arange(T), power_ratio_db[:, sc], label=f'SC {pkt_infos[0]["sc_idx"][sc]}')
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        plt.title(f'Power Ratio (P/P_static) [dB] - RX {rx_index+1} (selected subcarriers)')
        plt.xlabel('Packet Index')
        plt.ylabel('dB')
        plt.grid(True)
        plt.legend()
        if save_dir:
            plt.savefig(os.path.join(save_dir, f'power_ratio_rx{rx_index+1}.png'), dpi=150)
        plt.show()

    # 保存 PLCR 数据
    np.save(os.path.join(record_dir, f'plcr_rx{rx_index+1}.npy'), plcr)
    np.save(os.path.join(record_dir, f'plcr_time_rx{rx_index+1}.npy'), t_stft)
    print(f"PLCR 已保存至 {record_dir}/plcr_rx{rx_index+1}.npy")

    info = {
        'fs': fs,
        'selected_sc': selected_sc,
        'static_start': static_start,
        't_stft': t_stft,
        'plcr': plcr
    }
    return plcr, t_stft, info


# ========================== 批量处理多个天线 ==========================
def compute_plcr_all(session_dir, rx_list=None, **kwargs):
    """
    为多个天线分别计算 PLCR。
    rx_list: 天线索引列表，None 表示所有天线
    其他参数同 compute_plcr
    返回字典 {rx_index: (plcr, t_stft, info)}
    """
    record_dir = os.path.join(session_dir, "csi_records")
    complex_csi = np.load(os.path.join(record_dir, "complex_csi.npy"))
    _, nRx, _ = complex_csi.shape
    if rx_list is None:
        rx_list = list(range(nRx))
    results = {}
    for rx in rx_list:
        print(f"\n========== 处理 RX {rx+1} ==========")
        plcr, t, info = compute_plcr(session_dir, rx_index=rx, **kwargs)
        results[rx] = (plcr, t, info)
    return results


def plot_power_ratio(amplitude, timestamps, pkt_infos,
                     static_ref_ratio=1/3,
                     max_subcarriers=14, decimate=1,
                     rx_to_plot=None, save_dir=None):
    """
    绘制功率比值（当前功率 / 静态平均功率），风格与 plot_csi_amplitude 类似。

    参数：
        amplitude: (T, nRx, n_sc)
        timestamps: (T,) 微秒
        pkt_infos: list[dict]
        static_ref_ratio: 最后多少比例的数据作为静态参考
        max_subcarriers: 最多显示的子载波数
        decimate: 抽稀因子
        rx_to_plot: 整数或列表，指定天线，None表示所有
        save_dir: 保存目录
    """
    T, nRx, n_sc = amplitude.shape
    sc_idx = pkt_infos[0]['sc_idx']

    # 确定要绘制的天线
    if rx_to_plot is None:
        rx_indices = list(range(nRx))
    elif isinstance(rx_to_plot, int):
        rx_indices = [rx_to_plot]
    else:
        rx_indices = list(rx_to_plot)

    # 计算功率
    power = amplitude ** 2

    # 静态参考平均值
    static_start = int(T * (1 - static_ref_ratio))
    static_power = power[static_start:]                     # (T_static, nRx, n_sc)
    static_mean = np.mean(static_power, axis=0)             # (nRx, n_sc)

    # 功率比值（线性值），加小量避免除零
    power_ratio = power / (static_mean[np.newaxis, :, :] + 1e-12)
    power_ratio_db = 10 * np.log10(power_ratio + 1e-12)    # dB

    # 抽稀
    if decimate > 1:
        power_ratio_db = power_ratio_db[::decimate, :, :]
        timestamps_plot = timestamps[::decimate]
    else:
        timestamps_plot = timestamps
    T_plot = power_ratio_db.shape[0]
    packet_index = np.arange(T_plot)
    time_sec = (timestamps_plot - timestamps_plot[0]) * 1e-6

    # 子载波选择（与 plot_csi_amplitude 相同）
    if n_sc > max_subcarriers:
        indices = np.linspace(0, n_sc - 1, max_subcarriers, dtype=int)
    else:
        indices = np.arange(n_sc)
    selected_sc = [sc_idx[i] for i in indices]

    # 对每个天线绘图
    for rx in rx_indices:
        plt.figure(figsize=(14, 6))
        for i, sc_val in enumerate(selected_sc):
            ratio_series = power_ratio_db[:, rx, indices[i]]
            plt.plot(packet_index, ratio_series, label=f'SC {sc_val}')
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='0 dB (static)')
        plt.title(f'Power Ratio (10*log10(P/P_static)) - RX {rx+1}')
        plt.xlabel('Packet Index' if time_sec is None else 'Time (s)')
        plt.ylabel('Power Ratio (dB)')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper right', ncol=2, fontsize=8)
        plt.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'power_ratio_rx{rx+1}.png')
            plt.savefig(save_path, dpi=150)
            print(f"Saved: {save_path}")
        plt.show()

    # 可选：所有天线的平均功率比值对比
    plt.figure(figsize=(12, 4))
    for rx in rx_indices:
        mean_ratio = np.mean(power_ratio_db[:, rx, :], axis=1)
        plt.plot(packet_index, mean_ratio, label=f'RX {rx+1}')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.title('Mean Power Ratio (dB) over all subcarriers')
    plt.xlabel('Packet Index')
    plt.ylabel('dB')
    plt.grid(True)
    plt.legend()
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'power_ratio_mean_all.png'), dpi=150)
    plt.show()


def plot_subcarrier_correlation_10segments(session_dir, rx_index=0, use_power=True,
                                           decimate=1, save_dir=None, show=True):
    """
    将 CSI 数据平均分成 10 段，计算每段的子载波相关系数矩阵，并整合在一张图中。

    参数：
        session_dir: 会话目录
        rx_index: 天线索引 (0-based)
        use_power: True 使用功率，False 使用幅度
        decimate: 抽稀因子（先抽稀再分段）
        save_dir: 保存图片的目录，None 则不保存
        show: 是否显示
    """
    record_dir = os.path.join(session_dir, "csi_records")
    amplitude = np.load(os.path.join(record_dir, "amplitude.npy"))   # (T, nRx, n_sc)
    with open(os.path.join(record_dir, "pkt_infos.json"), 'r') as f:
        pkt_infos = json.load(f)

    T, nRx, n_sc = amplitude.shape
    if rx_index >= nRx:
        raise ValueError(f"rx_index {rx_index} 超出范围 [0, {nRx-1}]")

    # 提取数据（功率或幅度）
    data = amplitude[:, rx_index, :] if not use_power else (amplitude[:, rx_index, :] ** 2)
    # 抽稀
    if decimate > 1:
        data = data[::decimate, :]
    T = data.shape[0]

    # 平均分成 10 段（使用 np.array_split 尽量均匀分配）
    segments = np.array_split(data, 10, axis=0)   # list of arrays, 每段形状 (seg_len, n_sc)
    n_segments = len(segments)   # 应为 10

    # 子载波原始索引（用于标注）
    sc_idx = pkt_infos[0]['sc_idx']
    # 标签：若子载波过多，只显示部分
    if n_sc <= 20:
        xticklabels = [str(s) for s in sc_idx]
    else:
        step = max(1, n_sc // 10)
        xticklabels = [str(sc_idx[i]) if i % step == 0 else '' for i in range(n_sc)]

    # 创建子图布局：2行5列
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()   # 方便索引

    # 全局颜色条设置（统一 vmin/vmax）
    vmin, vmax = -1, 1

    for idx, seg in enumerate(segments):
        # 计算相关系数矩阵 (n_sc, n_sc)
        corr = np.corrcoef(seg.T)
        ax = axes[idx]
        im = ax.imshow(corr, cmap='coolwarm', vmin=vmin, vmax=vmax, aspect='auto')
        ax.set_title(f'Seg {idx+1}\n(samples {seg.shape[0]})', fontsize=9)
        ax.set_xticks(np.arange(n_sc))
        ax.set_yticks(np.arange(n_sc))
        ax.set_xticklabels(xticklabels, rotation=90, fontsize=6)
        ax.set_yticklabels(xticklabels, fontsize=6)
        # 可选：只显示部分刻度
        if n_sc > 20:
            for label in ax.get_xticklabels():
                if label.get_text() == '':
                    label.set_visible(False)
            for label in ax.get_yticklabels():
                if label.get_text() == '':
                    label.set_visible(False)

    # 隐藏多余的子图（如果不足10个，但这里正好10个）
    # 添加全局颜色条
    fig.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.01, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Pearson Correlation')

    fig.suptitle(f'Subcarrier Correlation Matrices (10 segments) - RX {rx_index+1}\n'
                 f'Data: {"Power" if use_power else "Amplitude"}, Decimate={decimate}',
                 fontsize=14)
    plt.tight_layout(rect=[0, 0, 0.92, 0.95])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'corr_10segments_rx{rx_index+1}.png')
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()
def plot_subcarrier_correlation_20segments(session_dir, rx_index=0, use_power=True,
                                           decimate=1, save_dir=None, show=True):
    """
    将 CSI 数据平均分成 20 段，计算每段的子载波相关系数矩阵，整合在 4×5 子图中。

    参数：
        session_dir: 会话目录
        rx_index: 天线索引 (0-based)
        use_power: True 使用功率，False 使用幅度
        decimate: 抽稀因子（先抽稀再分段）
        save_dir: 保存图片的目录，None 则不保存
        show: 是否显示
    """
    record_dir = os.path.join(session_dir, "csi_records")
    amplitude = np.load(os.path.join(record_dir, "amplitude.npy"))   # (T, nRx, n_sc)
    with open(os.path.join(record_dir, "pkt_infos.json"), 'r') as f:
        pkt_infos = json.load(f)

    T, nRx, n_sc = amplitude.shape
    if rx_index >= nRx:
        raise ValueError(f"rx_index {rx_index} 超出范围 [0, {nRx-1}]")

    # 提取数据（功率或幅度）
    data = amplitude[:, rx_index, :] if not use_power else (amplitude[:, rx_index, :] ** 2)
    # 抽稀
    if decimate > 1:
        data = data[::decimate, :]
    T = data.shape[0]

    # 平均分成 20 段
    segments = np.array_split(data, 20, axis=0)   # list of arrays, 每段形状 (seg_len, n_sc)
    n_segments = len(segments)   # 应为 20

    # 子载波原始索引（用于标注）
    sc_idx = pkt_infos[0]['sc_idx']
    # 标签：若子载波过多，只显示部分
    if n_sc <= 20:
        xticklabels = [str(s) for s in sc_idx]
    else:
        step = max(1, n_sc // 10)
        xticklabels = [str(sc_idx[i]) if i % step == 0 else '' for i in range(n_sc)]

    # 创建子图布局：4行5列
    fig, axes = plt.subplots(4, 5, figsize=(24, 16))
    axes = axes.flatten()   # 方便索引

    # 全局颜色条设置
    vmin, vmax = -1, 1

    for idx, seg in enumerate(segments):
        # 计算相关系数矩阵 (n_sc, n_sc)
        corr = np.corrcoef(seg.T)
        ax = axes[idx]
        im = ax.imshow(corr, cmap='coolwarm', vmin=vmin, vmax=vmax, aspect='auto')
        ax.set_title(f'Seg {idx+1}\n(samples {seg.shape[0]})', fontsize=8)
        ax.set_xticks(np.arange(n_sc))
        ax.set_yticks(np.arange(n_sc))
        ax.set_xticklabels(xticklabels, rotation=90, fontsize=5)
        ax.set_yticklabels(xticklabels, fontsize=5)
        # 若子载波过多，隐藏空标签
        if n_sc > 20:
            for label in ax.get_xticklabels():
                if label.get_text() == '':
                    label.set_visible(False)
            for label in ax.get_yticklabels():
                if label.get_text() == '':
                    label.set_visible(False)

    # 隐藏多余的子图（如果有，但这里正好20个，无需隐藏）
    # 添加全局颜色条
    fig.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.01, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Pearson Correlation')

    fig.suptitle(f'Subcarrier Correlation Matrices (20 segments) - RX {rx_index+1}\n'
                 f'Data: {"Power" if use_power else "Amplitude"}, Decimate={decimate}',
                 fontsize=16)
    plt.tight_layout(rect=[0, 0, 0.92, 0.96])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'corr_20segments_rx{rx_index+1}.png')
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

def plot_subcarrier_correlation_segments(session_dir, rx_index=0, use_power=True,
                                          n_segments=20, decimate=1,
                                          save_dir=None, show=True):
    """
    将 CSI 数据平均分成 n_segments 段，计算每段的子载波相关系数矩阵，
    并按子载波频率递增顺序排列坐标轴（横轴左低右高，纵轴下低上高），
    整合在一张图中，自动计算行列数（优先接近正方形，或指定）。

    参数：
        session_dir: 会话目录
        rx_index: 天线索引 (0-based)
        use_power: True 使用功率，False 使用幅度
        n_segments: 分段数量（默认20）
        decimate: 抽稀因子
        save_dir: 保存图片目录
        show: 是否显示
    """
    record_dir = os.path.join(session_dir, "csi_records")
    amplitude = np.load(os.path.join(record_dir, "amplitude.npy"))   # (T, nRx, n_sc)
    with open(os.path.join(record_dir, "pkt_infos.json"), 'r') as f:
        pkt_infos = json.load(f)

    T, nRx, n_sc = amplitude.shape
    if rx_index >= nRx:
        raise ValueError(f"rx_index {rx_index} 超出范围 [0, {nRx-1}]")

    # 提取数据（功率或幅度）
    data = amplitude[:, rx_index, :] if not use_power else (amplitude[:, rx_index, :] ** 2)
    # 抽稀
    if decimate > 1:
        data = data[::decimate, :]
    T = data.shape[0]

    # 平均分成 n_segments 段
    segments = np.array_split(data, n_segments, axis=0)
    n_seg = len(segments)   # 实际分段数（可能略少，但通常等于 n_segments）

    # 获取子载波原始索引并排序
    sc_idx_orig = pkt_infos[0]['sc_idx']   # 列表，顺序可能与频率不一致
    # 创建排序索引：按频率值从小到大排序
    sorted_indices = np.argsort(sc_idx_orig)
    # 排序后的子载波索引列表（原始值）
    sc_sorted = [sc_idx_orig[i] for i in sorted_indices]
    # 重新排列数据列顺序，使得列索引对应频率递增
    data_sorted = data[:, sorted_indices]   # (T, n_sc)

    # 重新分段
    segments_sorted = np.array_split(data_sorted, n_seg, axis=0)

    # 子图布局：自动选择行列数，尽量接近正方形
    n_cols = int(np.ceil(np.sqrt(n_seg)))
    n_rows = int(np.ceil(n_seg / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten()

    # 全局颜色条范围
    vmin, vmax = -1, 1

    # 准备标签：只显示部分子载波索引，避免拥挤
    if n_sc <= 20:
        xticklabels = [str(f) for f in sc_sorted]
    else:
        step = max(1, n_sc // 10)
        xticklabels = [str(sc_sorted[i]) if i % step == 0 else '' for i in range(n_sc)]

    for idx in range(n_seg):
        seg = segments_sorted[idx]   # (seg_len, n_sc)
        corr = np.corrcoef(seg.T)    # (n_sc, n_sc)
        ax = axes[idx]
        # 使用 origin='lower' 使得 Y 轴从下到上频率增加
        im = ax.imshow(corr, cmap='coolwarm', vmin=vmin, vmax=vmax,
                       aspect='auto', origin='lower')
        ax.set_title(f'Seg {idx+1}\n(samples: {seg.shape[0]})', fontsize=8)
        ax.set_xticks(np.arange(n_sc))
        ax.set_yticks(np.arange(n_sc))
        ax.set_xticklabels(xticklabels, rotation=90, fontsize=5)
        ax.set_yticklabels(xticklabels, fontsize=5)
        if n_sc > 20:
            for label in ax.get_xticklabels():
                if label.get_text() == '':
                    label.set_visible(False)
            for label in ax.get_yticklabels():
                if label.get_text() == '':
                    label.set_visible(False)
        # 可选：添加网格线
        ax.grid(False)

    # 隐藏多余子图
    for idx in range(n_seg, len(axes)):
        axes[idx].set_visible(False)

    # 添加全局颜色条
    fig.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.01, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Pearson Correlation')

    fig.suptitle(f'Subcarrier Correlation Matrices ({n_seg} segments) - RX {rx_index+1}\n'
                 f'Data: {"Power" if use_power else "Amplitude"}, Decimate={decimate}, '
                 f'Subcarriers sorted by frequency', fontsize=14)
    plt.tight_layout(rect=[0, 0, 0.92, 0.96])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'corr_{n_seg}segments_rx{rx_index+1}_sorted.png')
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    if show:
        plt.show()
    else:
        plt.close()

if __name__ == "__main__":
    # timestamps = np.load("timestamps.npy")
    # print("时间戳范围:", timestamps[0], timestamps[-1])
    # print("平均间隔 (us):", np.mean(np.diff(timestamps)))

    # 这里 session_dir 是 data/sessions/20260520_210419/
    session_dir = r"csi\data\sessions\20260520_210419"

    record_dir = os.path.join(session_dir, "csi_records")

    # 加载数据
    amplitude = np.load(os.path.join(record_dir, "amplitude.npy"))
    timestamps = np.load(os.path.join(record_dir, "timestamps.npy"))
    with open(os.path.join(record_dir, "pkt_infos.json"), 'r') as f:
        pkt_infos = json.load(f)

    # 绘制第一个接收天线，前3个子载波的对比图，抽稀因子10（若数据量大）
    # 在你的主脚本中调用

    plot_subcarrier_correlation_segments(
        session_dir,
        rx_index=0,
        use_power=True,
        n_segments=20,
        decimate=10,
        save_dir=r"I:\EXP\WiFiStudio\data\sessions\20260520_210419\csi_records\figures",
        show=True
    )


    compute_plcr(session_dir, rx_index=1, plot=True, save_dir=os.path.join(session_dir, "csi_records", "figures"))

    plot_power_ratio(amplitude, timestamps, pkt_infos,
                     static_ref_ratio=1 / 3,
                     max_subcarriers=8, decimate=10,
                     rx_to_plot=0,  # 只画天线1和天线2
                     save_dir=os.path.join(record_dir, "figures"))




    plot_csi_amplitude_filter_comparison(
        amplitude, timestamps, pkt_infos,
        lowcut=2.0, highcut=None,
        max_subcarriers=14, decimate=10,
        rx_to_plot=None,  # 指定只画 RX 1
        save_dir=record_dir)

    plot_csi_amplitude_filter_comparison(
        amplitude, timestamps, pkt_infos,
        lowcut=2.0, highcut=40,
        max_subcarriers=14, decimate=10,
        rx_to_plot=1,  # 指定只画 RX 1
        save_dir=record_dir
    )




    # 绘制（抽稀因子根据数据量调整，你的数据包较多时可设置 decimate=10）
    plot_csi_amplitude(amplitude, pkt_infos, max_subcarriers=8, decimate=10, save_dir=record_dir)




    compute_plcr(session_dir)

