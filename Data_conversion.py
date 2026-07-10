
import mne
import pandas as pd
import numpy as np
import os


gdf_file = "Chronic Neuropathic Pain EEG data/ID0.gdf"          
output_folder = "output"     

os.makedirs(output_folder, exist_ok=True)

print("Loading GDF file...")
raw = mne.io.read_raw_gdf(gdf_file, preload=True)

print("File loaded successfully!")
print(raw.info)

print("\nExtracting signal data...")

data = raw.get_data()              
times = raw.times                  
sfreq = raw.info['sfreq']          
channel_names = raw.ch_names

print(f"Number of channels: {len(channel_names)}")
print(f"Number of samples: {data.shape[1]}")
print(f"Sampling frequency: {sfreq} Hz")


df_signal = pd.DataFrame(data.T, columns=channel_names)
df_signal.insert(0, "Time", times)
 
signal_csv_path = os.path.join(output_folder, "ID0_signal.csv")
df_signal.to_csv(signal_csv_path, index=False)

print(f"Signal saved to: {signal_csv_path}")

print("\nExtracting events...")

events, event_id = mne.events_from_annotations(raw)

if len(events) > 0:
    df_events = pd.DataFrame(events, columns=["Sample", "Previous", "Event_ID"])
    events_csv_path = os.path.join(output_folder, "ID0_events.csv")
    df_events.to_csv(events_csv_path, index=False)
    print(f"Events saved to: {events_csv_path}")
else:
    print("No events found in file.")

print("\nSaving metadata...")

metadata = {
    "Sampling Frequency (Hz)": sfreq,
    "Number of Channels": len(channel_names),
    "Channel Names": channel_names,
    "Duration (seconds)": raw.times[-1]
}

metadata_path = os.path.join(output_folder, "ID0_metadata.txt")

with open(metadata_path, "w") as f:
    for key, value in metadata.items():
        f.write(f"{key}: {value}\n")

print(f"Metadata saved to: {metadata_path}")


fif_path = os.path.join(output_folder, "ID0_raw.fif")
raw.save(fif_path, overwrite=True)
print(f"FIF file saved to: {fif_path}")

print("\n Conversion completed successfully!")
