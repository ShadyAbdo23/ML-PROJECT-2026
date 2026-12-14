"""
Tab 1 - Insurance Prediction (Part A, regression).

The user types the customer information, chooses a model and gets the predicted yearly charges.
The prediction itself is done by predict_charges() in part_a_numerical/predict_insurance.py,
which applies the saved preprocessor (fitted on the training set) and the saved model.
"""

import tkinter as tk
from tkinter import messagebox, ttk

from predict_insurance import (AGE_RANGE, BMI_RANGE, CHILDREN_RANGE, DEFAULT_MODEL, MODEL_DISPLAY_NAMES,
                               MODEL_PATHS, PREPROCESSOR_PATH, REGION_VALUES, load_file, predict_charges)

# Ranges seen in the training data (from the data preparation notebook).
# Inputs outside them are allowed but the prediction is less reliable (extrapolation).
TRAINING_AGE = (18, 64)
TRAINING_BMI = (15.96, 53.13)
TRAINING_CHILDREN = (0, 5)


def create_insurance_tab(notebook):
    """Build the Insurance tab and return its frame."""
    frame = ttk.Frame(notebook, padding=15)

    # ------------------------------------------------------------------
    # Load the preprocessor and both models once, when the tab is created
    # ------------------------------------------------------------------
    try:
        load_file(PREPROCESSOR_PATH)
        for path in MODEL_PATHS.values():
            load_file(path)
        status_text = "Saved preprocessor and models loaded."
        status_color = "#2E7D32"
    except Exception as error:
        status_text = f"Model files could not be loaded: {error}"
        status_color = "#C62828"

    # Model names shown in the dropdown, and the key that predict_charges() expects
    model_choices = {}
    for key, name in MODEL_DISPLAY_NAMES.items():
        if key == DEFAULT_MODEL:
            name = name + " (default)"
        model_choices[name] = key
    default_model_name = MODEL_DISPLAY_NAMES[DEFAULT_MODEL] + " (default)"
    region_names = [region.capitalize() for region in REGION_VALUES]  # northeast -> Northeast

    # ------------------------------------------------------------------
    # Input widgets (left side)
    # ------------------------------------------------------------------
    input_frame = ttk.LabelFrame(frame, text="Customer information", padding=15)
    input_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

    age_var = tk.StringVar()
    sex_var = tk.StringVar(value="Male")
    bmi_var = tk.StringVar()
    children_var = tk.StringVar(value="0")
    smoker_var = tk.StringVar(value="No")
    region_var = tk.StringVar(value=region_names[0])
    model_var = tk.StringVar(value=default_model_name)

    ttk.Label(input_frame, text="Age (years):").grid(row=0, column=0, sticky="w", pady=6)
    ttk.Entry(input_frame, textvariable=age_var, width=30).grid(row=0, column=1, padx=(10, 0), pady=6)

    ttk.Label(input_frame, text="Sex:").grid(row=1, column=0, sticky="w", pady=6)
    ttk.Combobox(input_frame, textvariable=sex_var, values=["Male", "Female"],
                 state="readonly", width=27).grid(row=1, column=1, padx=(10, 0), pady=6)

    ttk.Label(input_frame, text="BMI:").grid(row=2, column=0, sticky="w", pady=6)
    ttk.Entry(input_frame, textvariable=bmi_var, width=30).grid(row=2, column=1, padx=(10, 0), pady=6)

    ttk.Label(input_frame, text="Children:").grid(row=3, column=0, sticky="w", pady=6)
    ttk.Entry(input_frame, textvariable=children_var, width=30).grid(row=3, column=1, padx=(10, 0), pady=6)

    ttk.Label(input_frame, text="Smoker:").grid(row=4, column=0, sticky="w", pady=6)
    ttk.Combobox(input_frame, textvariable=smoker_var, values=["Yes", "No"],
                 state="readonly", width=27).grid(row=4, column=1, padx=(10, 0), pady=6)

    ttk.Label(input_frame, text="Region:").grid(row=5, column=0, sticky="w", pady=6)
    ttk.Combobox(input_frame, textvariable=region_var, values=region_names,
                 state="readonly", width=27).grid(row=5, column=1, padx=(10, 0), pady=6)

    ttk.Label(input_frame, text="Model:").grid(row=6, column=0, sticky="w", pady=6)
    ttk.Combobox(input_frame, textvariable=model_var, values=list(model_choices.keys()),
                 state="readonly", width=27).grid(row=6, column=1, padx=(10, 0), pady=6)

    ttk.Label(input_frame, style="Note.TLabel",
              text=f"Training data range: age {TRAINING_AGE[0]}-{TRAINING_AGE[1]}, "
                   f"BMI {TRAINING_BMI[0]}-{TRAINING_BMI[1]},\nchildren {TRAINING_CHILDREN[0]}-{TRAINING_CHILDREN[1]}."
              ).grid(row=7, column=0, columnspan=2, sticky="w", pady=(10, 0))

    # ------------------------------------------------------------------
    # Result area (right side)
    # ------------------------------------------------------------------
    result_frame = ttk.LabelFrame(frame, text="Prediction result", padding=15)
    result_frame.grid(row=0, column=1, sticky="nsew")

    result_label = ttk.Label(result_frame, text="Fill in the form and press Predict.",
                             style="Result.TLabel", wraplength=380)
    result_label.pack(anchor="w", pady=(0, 10))

    details_label = ttk.Label(result_frame, text="", wraplength=380, justify="left")
    details_label.pack(anchor="w")

    status_label = tk.Label(frame, text=status_text, foreground=status_color,
                            background="#F4F6F9", font=("Segoe UI", 9))
    status_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))

    frame.columnconfigure(0, weight=1)
    frame.columnconfigure(1, weight=1)
    frame.rowconfigure(0, weight=1)

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------
    def show_error(message):
        """Show an input or prediction error in the result area and in a message box."""
        result_label.config(text="Prediction failed", foreground="#C62828")
        details_label.config(text=message)
        messagebox.showerror("Insurance Prediction", message)

    def predict():
        """Read the inputs, check them, call predict_charges() and show the result."""
        age_text = age_var.get().strip()
        bmi_text = bmi_var.get().strip()
        children_text = children_var.get().strip()

        # 1. Empty fields
        if age_text == "" or bmi_text == "" or children_text == "":
            show_error("Please fill in Age, BMI and Children.")
            return

        # 2. Convert the text to numbers
        try:
            age = int(age_text)
        except ValueError:
            show_error("Age must be a whole number, for example 35.")
            return
        try:
            bmi = float(bmi_text)
        except ValueError:
            show_error("BMI must be a number, for example 27.5.")
            return
        try:
            children = int(children_text)
        except ValueError:
            show_error("Children must be a whole number, for example 2.")
            return

        # 3. Ranges (negative values are not allowed)
        if age < AGE_RANGE[0] or age > AGE_RANGE[1]:
            show_error(f"Age must be between {AGE_RANGE[0]} and {AGE_RANGE[1]}.")
            return
        if bmi < BMI_RANGE[0] or bmi > BMI_RANGE[1]:
            show_error(f"BMI must be between {BMI_RANGE[0]} and {BMI_RANGE[1]}.")
            return
        if children < CHILDREN_RANGE[0] or children > CHILDREN_RANGE[1]:
            show_error(f"Children must be between {CHILDREN_RANGE[0]} and {CHILDREN_RANGE[1]}.")
            return

        # 4. Dropdown values (they are read-only, but we still check them)
        if model_var.get() not in model_choices:
            show_error("Please choose a model.")
            return
        model_key = model_choices[model_var.get()]

        # 5. Predict with the saved preprocessor + saved model
        try:
            charges = predict_charges(age=age, sex=sex_var.get(), bmi=bmi, children=children,
                                      smoker=smoker_var.get(), region=region_var.get(),
                                      model_name=model_key)
        except Exception as error:
            show_error(f"The prediction could not be made:\n{error}")
            return

        # 6. Show the result in a readable currency format
        if charges < 0:
            result_label.config(text=f"Predicted charges: -${abs(charges):,.2f} per year", foreground="#C62828")
        else:
            result_label.config(text=f"Predicted charges: ${charges:,.2f} per year", foreground="#1F3A5F")

        details = f"Model: {MODEL_DISPLAY_NAMES[model_key]}"
        if charges < 0:
            details += ("\n\nNote: a negative cost is not possible in reality. Linear Regression fits a straight "
                        "line, so for some young, low-BMI non-smokers the line goes below zero. This is a "
                        "limitation of the model, not of your input. Try the KNN Regressor for comparison.")
        if not (TRAINING_AGE[0] <= age <= TRAINING_AGE[1] and TRAINING_BMI[0] <= bmi <= TRAINING_BMI[1]
                and TRAINING_CHILDREN[0] <= children <= TRAINING_CHILDREN[1]):
            details += "\n\nWarning: some inputs are outside the training data range, so this prediction is less reliable."
        details_label.config(text=details)

    def reset():
        """Put every field back to its starting value."""
        age_var.set("")
        sex_var.set("Male")
        bmi_var.set("")
        children_var.set("0")
        smoker_var.set("No")
        region_var.set(region_names[0])
        model_var.set(default_model_name)
        result_label.config(text="Fill in the form and press Predict.", foreground="black")
        details_label.config(text="")

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------
    button_frame = ttk.Frame(frame)
    button_frame.grid(row=1, column=0, sticky="w", pady=(12, 0))
    ttk.Button(button_frame, text="Predict Insurance Cost", style="Predict.TButton",
               command=predict).pack(side="left", padx=(0, 10))
    ttk.Button(button_frame, text="Reset", command=reset).pack(side="left")

    return frame
