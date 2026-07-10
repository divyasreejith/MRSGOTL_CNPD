import numpy as np
import matplotlib.pyplot as plt
import mne
import emd
from scipy.signal import hilbert
import pandas as pd
import os


gdf_file = "Chronic Neuropathic Pain EEG data/ID0.gdf"

channel_name = "FP1"

low_cut = 0.5

high_cut = 45

output_folder = "HHT_output_no_PyEMD"

# Hampel filter settings (artifact/spike removal before EMD)
hampel_window = 15       # samples on each side of the rolling window
hampel_n_sigmas = 3      # MAD-based threshold multiplier


os.makedirs(output_folder, exist_ok=True)


def hampel_filter(signal, window_size=15, n_sigmas=3):
    """
    Detects and replaces isolated spike artifacts using a rolling
    median + MAD (median absolute deviation) threshold. Preserves
    normal signal variance far better than a fixed amplitude clip.
    Returns the cleaned signal and a boolean mask of replaced samples.
    """
    s = pd.Series(signal)
    rolling_median = s.rolling(window_size, center=True, min_periods=1).median()
    diff = np.abs(s - rolling_median)
    mad = diff.rolling(window_size, center=True, min_periods=1).median()
    threshold = n_sigmas * 1.4826 * mad
    outliers = (diff > threshold).values
    s_clean = s.copy()
    s_clean[outliers] = rolling_median[outliers]
    return s_clean.values, outliers


print("Loading EEG file...")

raw = mne.io.read_raw_gdf(gdf_file, preload=True)

sfreq = raw.info['sfreq']

total_duration = raw.times[-1]

print(f"Sampling Frequency: {sfreq} Hz")

print(f"Total Duration: {total_duration:.2f} sec")

raw.filter(low_cut, high_cut)

data, times = raw.get_data(picks=channel_name, return_times=True)

signal_raw = data[0]

print("Removing spike artifacts (Hampel filter)...")

signal, spike_mask = hampel_filter(signal_raw, window_size=hampel_window, n_sigmas=hampel_n_sigmas)

n_spikes = int(spike_mask.sum())

print(f"  {n_spikes} sample(s) flagged and replaced "
      f"({100 * n_spikes / len(signal_raw):.3f}% of signal)")

# Visual check: raw vs Hampel-cleaned signal, with flagged points marked
plt.figure(figsize=(14, 5))

plt.plot(times, signal_raw, label="Raw (filtered)", alpha=0.5, color="tab:blue")

plt.plot(times, signal, label="Hampel-cleaned", linewidth=1.2, color="tab:orange")

if n_spikes > 0:
    plt.scatter(times[spike_mask], signal_raw[spike_mask],
                color="red", s=25, zorder=5, label="Flagged spikes")

plt.legend(prop={'size': '12', 'weight': 'bold'})

plt.title("Spike Artifact Removal (Hampel Filter)", fontsize=14, fontweight='bold')

plt.xlabel("Time (s)", fontsize=14, fontweight='bold')

plt.ylabel("Amplitude", fontsize=14, fontweight='bold')

plt.xticks(fontsize=14, fontweight='bold')

plt.yticks(fontsize=14, fontweight='bold')

plt.grid(True)

plt.tight_layout()

plt.savefig(f"{output_folder}/Hampel_cleaning.png", dpi=300)

plt.show()

print("Performing EMD...")

imfs = emd.sift.sift(signal)

num_imfs = imfs.shape[1]

print(f"Extracted {num_imfs} IMFs")

instantaneous_frequencies = []

amplitude_envelopes = []

for i in range(num_imfs):
   
    analytic_signal = hilbert(imfs[:, i])
    
    amplitude = np.abs(analytic_signal)
    
    phase = np.unwrap(np.angle(analytic_signal))
    
    inst_freq = np.diff(phase) * sfreq / (2 * np.pi)

    instantaneous_frequencies.append(inst_freq)
    
    amplitude_envelopes.append(amplitude)

instantaneous_frequencies = np.array(instantaneous_frequencies)


plt.figure(figsize=(12, 2*(num_imfs+1)))

plt.subplot(num_imfs+1, 1, 1)

plt.plot(times, signal, 'black')

plt.xticks(fontsize=14, fontweight='bold')

plt.yticks(fontsize=14, fontweight='bold')

plt.title("Original Signal (Hampel-cleaned)",fontsize=14, fontweight='bold')

for i in range(num_imfs):
    
    plt.subplot(num_imfs+1, 1, i+2)
    
    plt.plot(times, imfs[:, i])
    
    plt.title(f"IMF {i+1}", fontsize=14, fontweight='bold')
    
    plt.xticks(fontsize=14, fontweight='bold')
    
    plt.yticks(fontsize=14, fontweight='bold')

plt.tight_layout()

plt.savefig(f"{output_folder}/IMFs.png", dpi=300)

plt.show()

print("Reconstructing signal...")

if num_imfs > 2:
    reconstructed = np.sum(imfs[:, 1:-1], axis=1)
else:
    reconstructed = np.sum(imfs, axis=1)


plt.figure(figsize=(14,6))

plt.plot(times, signal, label="Original", alpha=0.5)

plt.plot(times, reconstructed, label="Reconstructed", linewidth=2)

plt.legend(prop={'size': '14', 'weight': 'bold'})

plt.title("Original vs HHT Reconstructed Signal", fontsize=14, fontweight='bold')

plt.xlabel("Time (s)", fontsize=14, fontweight='bold')

plt.ylabel("Amplitude", fontsize=14, fontweight='bold')

plt.xticks(fontsize=14, fontweight='bold')

plt.yticks(fontsize=14, fontweight='bold')

plt.grid(True)

plt.savefig(f"{output_folder}/Reconstructed.png", dpi=300)

plt.show()

print("\n✅ HHT pipeline completed WITHOUT PyEMD!")