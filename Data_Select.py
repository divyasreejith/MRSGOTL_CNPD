import tkinter as tk
from tkinter import filedialog, messagebox
import os
def choose_directory():
    
    folder_path = filedialog.askdirectory(
        title="Select Chronic Neuropathic Pain EEG Data Directory",
        initialdir=os.getcwd()
    )
        
    if folder_path:
        
        messagebox.showinfo(
            "Selected Directory",
            f"You selected:\n{folder_path}"
        )
    else:
        messagebox.showwarning(
            "No Selection",
            "No directory was selected."
        )

root = tk.Tk()
root.title("EEG Data Folder Selector")
root.geometry("400x200")

btn = tk.Button(
    root,
    text="Choose EEG Data Folder",
    command=choose_directory,
    height=2,
    width=25
)
btn.pack(pady=50)
root.mainloop()