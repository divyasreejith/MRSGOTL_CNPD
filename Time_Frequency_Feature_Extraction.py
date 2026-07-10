import numpy as np
import mne
import scipy.stats as stats
from scipy.signal import welch
import matplotlib.pyplot as plt


gdf_file = "Chronic Neuropathic Pain EEG data/ID0.gdf"
channel_name = "FP1"
low_cut = 0.5
high_cut = 45

bands = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}

print("Loading EEG file...")
raw = mne.io.read_raw_gdf(gdf_file, preload=True)

raw.filter(low_cut, high_cut)

sfreq = raw.info['sfreq']
data, times = raw.get_data(picks=channel_name, return_times=True)
signal = data[0]

print(f"Sampling Frequency: {sfreq} Hz")

# Optional: limit signal length for faster plotting
# signal = signal[:int(10 * sfreq)]
# times = times[:int(10 * sfreq)]

print("\nExtracting Time-Domain Features...")

mean_val = np.mean(signal)
std_val = np.std(signal)
var_val = np.var(signal)
rms_val = np.sqrt(np.mean(signal**2))
skew_val = stats.skew(signal)
kurt_val = stats.kurtosis(signal)
ptp_val = np.ptp(signal)
zcr = np.mean(np.diff(np.sign(signal)) != 0)

first_deriv = np.diff(signal)
second_deriv = np.diff(first_deriv)

activity = var_val
mobility = np.sqrt(np.var(first_deriv) / var_val)
complexity = np.sqrt(np.var(second_deriv) / np.var(first_deriv)) / mobility

time_features = {
    "Mean": mean_val,
    "Std Dev": std_val,
    "Variance": var_val,
    "RMS": rms_val,
    "Skewness": skew_val,
    "Kurtosis": kurt_val,
    "Peak-to-Peak": ptp_val,
    "Zero Crossing Rate": zcr,
    "Hjorth Activity": activity,
    "Hjorth Mobility": mobility,
    "Hjorth Complexity": complexity
}


print("Extracting Frequency-Domain Features...")

freqs, psd = welch(signal, sfreq, nperseg=2*sfreq)

total_power = np.sum(psd)

band_powers = {}
relative_powers = {}

for band, (low, high) in bands.items():
    idx = np.logical_and(freqs >= low, freqs <= high)
    band_power = np.sum(psd[idx])
    band_powers[band] = band_power
    relative_powers[band] = band_power / total_power


peak_freq = freqs[np.argmax(psd)]


psd_norm = psd / np.sum(psd)
spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-12))

freq_features = {
    "Total Power": total_power,
    "Peak Frequency": peak_freq,
    "Spectral Entropy": spectral_entropy
}

freq_features.update(band_powers)
freq_features.update({f"Relative {k}": v for k, v in relative_powers.items()})


print("\n========== TIME DOMAIN FEATURES ==========")
for k, v in time_features.items():
    print(f"{k}: {v:.6f}")

print("\n========== FREQUENCY DOMAIN FEATURES ==========")
for k, v in freq_features.items():
    print(f"{k}: {v:.6f}")


plt.figure(figsize=(12, 4))
plt.plot(times, signal)
plt.title(f"EEG Signal - Channel {channel_name}", fontsize=14, fontweight='bold')
plt.xlabel("Time (seconds)", fontsize=14, fontweight='bold')
plt.ylabel("Amplitude", fontsize=14, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.grid(True)
plt.tight_layout()
plt.savefig("EEG Signal - Channel {channel_name}.png", dpi=300)
plt.show()


plt.figure(figsize=(10, 5))
plt.semilogy(freqs, psd, linewidth=3)
plt.title("Power Spectral Density (PSD)", fontsize=14, fontweight='bold')
plt.xlabel("Frequency (Hz)", fontsize=14, fontweight='bold')
plt.ylabel("Power", fontsize=14, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.xlim(0, 50)
#plt.grid(True)
plt.tight_layout()
plt.savefig("Power Spectral Density.png", dpi=300)
plt.show()


plt.figure(figsize=(8, 5))
plt.bar(band_powers.keys(), band_powers.values())
plt.title("EEG Band Powers", fontsize=14, fontweight='bold')
plt.xlabel("Frequency Band", fontsize=14, fontweight='bold')
plt.ylabel("Power", fontsize=14, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("EEG Band Powers.png", dpi=300)
plt.show()


plt.figure(figsize=(8, 5))
plt.bar(relative_powers.keys(), relative_powers.values())
plt.title("Relative EEG Band Powers", fontsize=14, fontweight='bold')
plt.xlabel("Frequency Band", fontsize=14, fontweight='bold')
plt.ylabel("Relative Power", fontsize=14, fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("Relative EEG Band Powers.png", dpi=300)
plt.show()

print("\n✅ Feature extraction and plotting completed successfully!")