"""
Tab 2 - Flower Classification (Part B, images).

The user uploads a flower photo, chooses a model and gets the predicted flower.
The prediction is done by predict_flower() in part_b_images/predict_flower.py, which uses the
team's feature extraction (HOG + color histogram) with the saved scaler and PCA.
"""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import ImageTk

from predict_flower import (DEFAULT_MODEL, MODEL_DISPLAY_NAMES, SUPPORTED_EXTENSIONS, get_class_names,
                            load_all_files, open_image, predict_flower)

PREVIEW_SIZE = 260  # the preview fits in a 260 x 260 box


def create_flowers_tab(notebook):
    """Build the Flowers tab and return its frame."""
    frame = ttk.Frame(notebook, padding=15)

    # The chosen image path and its preview picture. Tkinter needs us to keep a reference to the
    # PhotoImage, otherwise Python deletes it and the preview becomes empty.
    selected = {"path": None, "photo": None}

    # ------------------------------------------------------------------
    # Load the scaler, PCA, label encoder and the three models once
    # ------------------------------------------------------------------
    try:
        load_all_files()
        status_text = "Saved scaler, PCA, label encoder and models loaded. Classes: " + ", ".join(get_class_names())
        status_color = "#2E7D32"
    except Exception as error:
        status_text = f"Model files could not be loaded: {error}"
        status_color = "#C62828"

    model_choices = {}
    for key, name in MODEL_DISPLAY_NAMES.items():
        if key == DEFAULT_MODEL:
            name = name + " (default)"
        model_choices[name] = key
    default_model_name = MODEL_DISPLAY_NAMES[DEFAULT_MODEL] + " (default)"
    model_var = tk.StringVar(value=default_model_name)

    # ------------------------------------------------------------------
    # Left side: upload + preview
    # ------------------------------------------------------------------
    image_frame = ttk.LabelFrame(frame, text="Flower image", padding=15)
    image_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

    preview_label = tk.Label(image_frame, text="No image selected", width=36, height=16,
                             background="white", relief="solid", borderwidth=1)
    preview_label.pack(pady=(0, 8))

    filename_label = ttk.Label(image_frame, text="File: -", wraplength=300)
    filename_label.pack(anchor="w")

    # ------------------------------------------------------------------
    # Right side: model choice + result
    # ------------------------------------------------------------------
    result_frame = ttk.LabelFrame(frame, text="Model and prediction", padding=15)
    result_frame.grid(row=0, column=1, sticky="nsew")

    ttk.Label(result_frame, text="Model:").pack(anchor="w")
    ttk.Combobox(result_frame, textvariable=model_var, values=list(model_choices.keys()),
                 state="readonly", width=32).pack(anchor="w", pady=(2, 15))

    result_label = ttk.Label(result_frame, text="Upload an image and press Predict.",
                             style="Result.TLabel", wraplength=360)
    result_label.pack(anchor="w", pady=(0, 10))

    details_label = ttk.Label(result_frame, text="", wraplength=360, justify="left", font=("Consolas", 10))
    details_label.pack(anchor="w")

    ttk.Label(result_frame, style="Note.TLabel", wraplength=360, justify="left",
              text="Test accuracy of the saved models: Logistic Regression 49.2%, KNN 46.5%, "
                   "K-Means 28.9%. Wrong predictions are common, especially between flowers "
                   "with similar colors.").pack(anchor="w", side="bottom")

    status_label = tk.Label(frame, text=status_text, foreground=status_color, background="#F4F6F9",
                            font=("Segoe UI", 9), wraplength=860, justify="left")
    status_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))

    frame.columnconfigure(0, weight=1)
    frame.columnconfigure(1, weight=1)
    frame.rowconfigure(0, weight=1)

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------
    def show_error(message):
        result_label.config(text="Prediction failed", foreground="#C62828")
        details_label.config(text=message)
        messagebox.showerror("Flower Classification", message)

    def upload_image():
        """Ask the user for an image file, check it and show a preview."""
        patterns = " ".join("*" + extension for extension in SUPPORTED_EXTENSIONS)
        path = filedialog.askopenfilename(title="Choose a flower image",
                                          filetypes=[("Image files", patterns), ("All files", "*.*")])
        if path == "":  # the user pressed Cancel
            return
        show_image(path)

    def show_image(path):
        """Open the image (this also checks it), then show it in the preview box."""
        try:
            image = open_image(path)
        except ValueError as error:
            selected["path"] = None
            show_error(str(error))
            return

        preview = image.convert("RGB")
        preview.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))  # keeps the width / height ratio
        selected["photo"] = ImageTk.PhotoImage(preview)
        selected["path"] = path
        preview_label.config(image=selected["photo"], text="", width=PREVIEW_SIZE, height=PREVIEW_SIZE)
        width, height = image.size
        filename_label.config(text=f"File: {Path(path).name}  ({width} x {height} pixels)")
        result_label.config(text="Image loaded. Press Predict Flower.", foreground="black")
        details_label.config(text="")

    def predict():
        """Predict the flower in the selected image with the selected model."""
        if selected["path"] is None:
            show_error("Please upload an image first.")
            return
        if model_var.get() not in model_choices:
            show_error("Please choose a model.")
            return
        model_key = model_choices[model_var.get()]

        try:
            result = predict_flower(selected["path"], model_key)
        except Exception as error:
            show_error(f"The prediction could not be made:\n{error}")
            return

        result_label.config(text=f"Predicted flower: {result['label'].capitalize()}", foreground="#1F3A5F")

        if model_key == "kmeans":
            # K-Means is clustering: show the cluster AND the flower name it was mapped to
            details = (f"Model: {MODEL_DISPLAY_NAMES[model_key]}\n"
                       f"Cluster number: {result['cluster']}\n"
                       f"Mapped flower: {result['label']} (most frequent training label in this cluster)\n\n"
                       "K-Means did not use labels during training, and no cluster is mapped to rose, "
                       "so it can never predict rose.")
        else:
            if model_key == "logistic_regression":
                details = f"Model: {MODEL_DISPLAY_NAMES[model_key]}\nClass probabilities:"
            else:
                details = (f"Model: {MODEL_DISPLAY_NAMES[model_key]}\n"
                           "Share of the weighted vote of the 7 nearest training images:")
            # Sort the classes from the highest to the lowest value
            sorted_items = sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True)
            for name, value in sorted_items:
                details += f"\n   {name:<10} {value * 100:5.1f}%"
        details_label.config(text=details)

    def reset():
        """Remove the image and the result."""
        selected["path"] = None
        selected["photo"] = None
        preview_label.config(image="", text="No image selected", width=36, height=16)
        filename_label.config(text="File: -")
        model_var.set(default_model_name)
        result_label.config(text="Upload an image and press Predict.", foreground="black")
        details_label.config(text="")

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------
    button_frame = ttk.Frame(frame)
    button_frame.grid(row=1, column=0, columnspan=2, sticky="w", pady=(12, 0))
    ttk.Button(button_frame, text="Upload Image", command=upload_image).pack(side="left", padx=(0, 10))
    ttk.Button(button_frame, text="Predict Flower", style="Predict.TButton",
               command=predict).pack(side="left", padx=(0, 10))
    ttk.Button(button_frame, text="Reset", command=reset).pack(side="left")

    return frame
