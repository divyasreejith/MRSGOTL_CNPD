import numpy as np
import matplotlib.pyplot as plt
import mne
import os


gdf_file = "Chronic Neuropathic Pain EEG data/ID0.gdf"
channel_name = "FP1"
output_folder = "EEG_Bands_Output"
os.makedirs(output_folder, exist_ok=True)

bands = {
    "Delta (0.5-4 Hz)": (0.5, 4),
    "Theta (4-8 Hz)": (4, 8),
    "Alpha (8-13 Hz)": (8, 13),
    "Beta (13-30 Hz)": (13, 30),
    "Gamma (30-45 Hz)": (30, 45),
}


print("Loading EEG file...")
raw = mne.io.read_raw_gdf(gdf_file, preload=True)

sfreq = raw.info['sfreq']
times = raw.times

data, _ = raw.get_data(picks=channel_name, return_times=True)
signal = data[0]

print(f"Sampling Frequency: {sfreq} Hz")

band_signals = {}

for band_name, (low, high) in bands.items():
    print(f"Filtering {band_name}...")
    filtered = raw.copy().filter(low, high, fir_design='firwin')
    band_data = filtered.get_data(picks=channel_name)[0]
    band_signals[band_name] = band_data

plt.figure(figsize=(14, 12))

plt.subplot(len(bands)+1, 1, 1)
plt.plot(times, signal, color='black')
plt.title("Original Signal", fontweight='bold')
plt.xticks(fontweight='bold')    
plt.yticks(fontweight='bold')
plt.grid(True)

for i, (band_name, band_data) in enumerate(band_signals.items()):
    plt.subplot(len(bands)+1, 1, i+2)
    plt.plot(times, band_data)
    plt.title(band_name, fontweight='bold')
    plt.xticks(fontweight='bold')    
    plt.yticks(fontweight='bold')
    plt.grid(True)

plt.tight_layout()
plt.savefig(f"{output_folder}/EEG_Frequency_Bands.png", dpi=300)
plt.show()

print("\n Signal successfully divided into frequency bands!")
