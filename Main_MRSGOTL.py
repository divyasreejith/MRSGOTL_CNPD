import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import subprocess
import os
import sys


def run_script(script_name):
   
    try:
        script_path = os.path.join(os.getcwd(), script_name)

        if not os.path.exists(script_path):
            messagebox.showerror("Missing File", f"{script_name} not found!")
            return

        subprocess.Popen([sys.executable, script_path])

    except Exception as e:
        messagebox.showerror("Execution Error", str(e))        

def DATA_SELECT(): run_script("Data_Select.py")

def DATA_COLLECTION(): run_script("Signal_plot.py")

def PP(): run_script("HILBERT_HUANG_TRANSFORM_EEG_PREPROCESSING.py")

def FE(): run_script("Time_Frequency_Feature_Extraction.py")

def MLP(): run_script("MLP_based_neuropathic_pain_severity_detection.py")

def tt(): run_script("Accuracy.py")
def psnr(): run_script("Precision.py")
def pr(): run_script("Recall.py")
def re(): run_script("F1_score.py")
def ac(): run_script("Chronic_neuropathic_pain_detection_time.py")

root = tk.Tk()
root.title("EEG based Brain Computer Interface using Multinomial Regressive Transformer Learning for Chronic neuropathic pain detection")
root.geometry("1366x768")
root.configure(bg="#0F172A")

TITLE_FONT = ("Poppins", 20, "bold")
SUB_FONT   = ("Poppins", 15, "bold")
BTN_FONT   = ("Montserrat", 12, "bold")


header = tk.Frame(root, bg="#020617", pady=15)
header.pack(fill="x")

tk.Label(
    header,
    text="EEG based Brain Computer Interface using Multinomial Regressive Transformer Learning for",
    bg="#020617",
    fg="#38BDF8",
    font=TITLE_FONT
).pack()

tk.Label(
    header,
    text="Chronic neuropathic pain detection",
    bg="#020617",
    fg="#A5F3FC",
    font=SUB_FONT
).pack(pady=(5, 0))


content = tk.Frame(root, bg="#0F172A")
content.pack(expand=True, fill="both", pady=30)

left_frame = tk.Frame(content, bg="#020617", padx=25, pady=25)
right_frame = tk.Frame(content, bg="#020617", padx=25, pady=25)

left_frame.pack(side="left", padx=80)
right_frame.pack(side="right", padx=80)

left_buttons = [
    ("Chronic Neuropathic Pain: EEG data ", DATA_SELECT),
    ("Signal acquisition ", DATA_COLLECTION),
    ("Hilbert–Huang transformation_signal preprocessing  ", PP),
    ("Time_Frequency_Feature_Extraction ", FE),
    ("MLP_based_neuropathic_pain_severity_detection", MLP)    
]

for text, cmd in left_buttons:
    tk.Button(
        left_frame,
        text=text,
        command=cmd,
        font=BTN_FONT,
        bg="#1E40AF",
        fg="white",
        activebackground="#2563EB",
        activeforeground="white",
        relief="flat",
        width=50,
        pady=10,
        cursor="hand2"
    ).pack(pady=10)


tk.Label(
    right_frame,
    text="Performance Metrics",
    bg="#020617",
    fg="#4ADE80",
    font=("Poppins", 14, "bold")
).pack(pady=(0, 20))

right_buttons = [
    ("Accuracy (%)", tt),
    ("Precision  ", psnr),
    ("Recall", pr),
    ("F1 score ", re),    
    ("Chronic neuropathic pain detection time (sec)", ac)    
]

for text, cmd in right_buttons:
    tk.Button(
        right_frame,
        text=text,
        command=cmd,
        font=BTN_FONT,
        bg="#065F46",
        fg="white",
        activebackground="#047857",
        activeforeground="white",
        relief="flat",
        width=40,
        pady=10,
        cursor="hand2"
    ).pack(pady=10)

root.mainloop()
