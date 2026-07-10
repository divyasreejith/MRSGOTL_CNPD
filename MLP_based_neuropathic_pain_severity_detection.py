import numpy as np
import pandas as pd
import mne
from scipy.signal import welch
import scipy.stats as stats
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ==============================
# SETTINGS
# ==============================
data_folder = "Chronic Neuropathic Pain EEG data"
excel_file = "Chronic Neuropathic Pain EEG data/Demographics_Questionnaires_Dataset_v4.xlsx"
channel_name = "FP1"

bands = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}


df = pd.read_excel(excel_file)


df.columns = df.columns.str.strip()


print("Columns in Excel:", df.columns.tolist())


df = df[["ID", "Pain Score (Actual Pain of Brief Pain Inventory)"]]


df = df.rename(columns={
    "Pain Score (Actual Pain of Brief Pain Inventory)": "PainScore"
})


df = df.dropna()


def pain_to_class(score):
    if score <= 3:
        return 0   # LOW
    elif score < 7:
        return 1   # MODERATE
    else:
        return 2   # HIGH

df["Class"] = df["PainScore"].apply(pain_to_class)


def extract_features(file_path):
    raw = mne.io.read_raw_gdf(file_path, preload=True, verbose=False)
    raw.filter(0.5, 45, verbose=False)

    sfreq = raw.info['sfreq']
    data = raw.get_data(picks=channel_name)
    signal = data[0]

    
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

    mobility = np.sqrt(np.var(first_deriv) / var_val)
    complexity = np.sqrt(np.var(second_deriv) / np.var(first_deriv)) / mobility

    
    freqs, psd = welch(signal, sfreq, nperseg=2*sfreq)

    total_power = np.sum(psd)

    band_features = []
    for low, high in bands.values():
        idx = np.logical_and(freqs >= low, freqs <= high)
        band_power = np.sum(psd[idx])
        band_features.append(band_power / total_power)

    peak_freq = freqs[np.argmax(psd)]

    psd_norm = psd / np.sum(psd)
    spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-12))

    features = [
        mean_val, std_val, var_val, rms_val,
        skew_val, kurt_val, ptp_val, zcr,
        mobility, complexity,
        peak_freq, spectral_entropy
    ] + band_features

    return features

X, y, ids = [], [], []

print("\nExtracting features from all subjects...")

for _, row in df.iterrows():
    subject_id = int(row["ID"])
    label = row["Class"]

    file_path = os.path.join(data_folder, f"ID{subject_id}.gdf")

    if not os.path.exists(file_path):
        print(f"Missing file: ID{subject_id}.gdf")
        continue

    try:
        features = extract_features(file_path)
        X.append(features)
        y.append(label)
        ids.append(subject_id)
    except Exception as e:
        print(f"Error processing ID{subject_id}: {e}")

X = np.array(X)
y = np.array(y)
ids = np.array(ids)

print(f"Dataset shape: {X.shape}")

X_train, X_test, y_train, y_test, train_ids, test_ids = train_test_split(
    X, y, ids, test_size=0.2, random_state=42, stratify=y
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    max_iter=500,
    random_state=42
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("\n===== MODEL PERFORMANCE =====")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


class_map = {0: "LOW", 1: "MODERATE", 2: "HIGH"}


print("\n===== TEST SET PREDICTIONS =====")
for i in range(len(y_test)):
    print(f"ID: {test_ids[i]} | Predicted: {class_map[y_pred[i]]} | Actual: {class_map[y_test[i]]}")


y_all_pred = model.predict(scaler.transform(X))

print("\n===== ALL SUBJECT PREDICTIONS =====")
for i in range(len(ids)):
    print(f"ID: {ids[i]} | Predicted: {class_map[y_all_pred[i]]}")