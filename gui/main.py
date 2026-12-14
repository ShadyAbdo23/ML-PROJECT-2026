"""
Machine Learning Prediction System - main window.

Run from the project root:
    python gui/main.py

The GUI only LOADS the models saved by the notebooks. It never trains, tunes, splits data
or fits a scaler / PCA / TF-IDF / label encoder.
"""

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

# ---------------------------------------------------------------------------
# 1. Make the prediction modules of the three parts importable.
#    The paths are built from this file's location, so the GUI works from any working directory.
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "part_a_numerical"))  # predict_insurance.py
sys.path.insert(0, str(PROJECT_DIR / "part_b_images"))     # predict_flower.py
sys.path.insert(0, str(PROJECT_DIR / "part_c_text"))       # predict_sms.py

# The tab files are next to this file (they import the modules above, so they come after sys.path)
from insurance_tab import create_insurance_tab  # noqa: E402
from flowers_tab import create_flowers_tab      # noqa: E402
from sms_tab import create_sms_tab              # noqa: E402

# Colors used by every tab
HEADER_COLOR = "#1F3A5F"
BACKGROUND_COLOR = "#F4F6F9"


def setup_styles():
    """A few ttk styles so all tabs look the same."""
    style = ttk.Style()
    style.theme_use("clam")  # a built-in theme that allows custom colors on Windows
    style.configure("TFrame", background=BACKGROUND_COLOR)
    style.configure("TLabel", background=BACKGROUND_COLOR, font=("Segoe UI", 10))
    style.configure("TLabelframe", background=BACKGROUND_COLOR)
    style.configure("TLabelframe.Label", background=BACKGROUND_COLOR, foreground=HEADER_COLOR,
                    font=("Segoe UI", 10, "bold"))
    style.configure("TNotebook", background=BACKGROUND_COLOR)
    style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(14, 6))
    style.configure("TButton", font=("Segoe UI", 10), padding=(10, 4))
    style.configure("Predict.TButton", font=("Segoe UI", 10, "bold"), foreground="white", background="#2E7D32")
    style.map("Predict.TButton", background=[("active", "#1B5E20")])
    style.configure("Result.TLabel", font=("Segoe UI", 13, "bold"))
    style.configure("Note.TLabel", font=("Segoe UI", 9), foreground="#555555")


def main():
    # Main window
    root = tk.Tk()
    root.title("Machine Learning Prediction System")
    root.configure(background=BACKGROUND_COLOR)
    setup_styles()

    # Header: project title + short description
    header = tk.Frame(root, background=HEADER_COLOR)
    header.pack(fill="x")
    tk.Label(header, text="Machine Learning Prediction System", background=HEADER_COLOR,
             foreground="white", font=("Segoe UI", 18, "bold")).pack(pady=(12, 0))
    tk.Label(header, text="Insurance cost regression  |  Flower image classification  |  SMS spam detection\n"
                          "All predictions use the models saved by the project notebooks (no retraining).",
             background=HEADER_COLOR, foreground="#DDE6F0", font=("Segoe UI", 10)).pack(pady=(2, 12))

    # Notebook with the three tabs
    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=12, pady=12)

    insurance_frame = create_insurance_tab(notebook)
    flowers_frame = create_flowers_tab(notebook)
    sms_frame = create_sms_tab(notebook)

    notebook.add(insurance_frame, text="Insurance Prediction")
    notebook.add(flowers_frame, text="Flower Classification")
    notebook.add(sms_frame, text="SMS Spam Detection")

    # The window takes the size its widgets need (this works on any screen scaling),
    # and it cannot be made smaller than that, so widgets never overlap or get cut.
    root.update_idletasks()
    root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())

    # Close the window normally when the user clicks X
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
