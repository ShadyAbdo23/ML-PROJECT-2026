"""
Tab 3 - SMS Spam Detection (Part C, text).

The user types an SMS message and gets SPAM or HAM.
The prediction is done by predict_message() in part_c_text/predict_sms.py, which uses the team's
text cleaning, the saved TF-IDF vectorizer (fitted on the training set) and the saved Linear SVM.
Only this one model was saved by the notebook, so there is no model dropdown.
"""

import tkinter as tk
from tkinter import messagebox, ttk

from predict_sms import MODEL_DISPLAY_NAME, load_model, load_preprocess_function, predict_message

SPAM_COLOR = "#C62828"  # red
HAM_COLOR = "#2E7D32"   # green


def create_sms_tab(notebook):
    """Build the SMS tab and return its frame."""
    frame = ttk.Frame(notebook, padding=15)

    # ------------------------------------------------------------------
    # Load the text cleaning function, the TF-IDF vectorizer and the model once
    # ------------------------------------------------------------------
    try:
        load_preprocess_function()
        load_model()
        status_text = "Saved TF-IDF vectorizer and Linear SVM model loaded."
        status_color = HAM_COLOR
    except Exception as error:
        status_text = f"Model files could not be loaded: {error}"
        status_color = SPAM_COLOR

    # ------------------------------------------------------------------
    # Message input
    # ------------------------------------------------------------------
    input_frame = ttk.LabelFrame(frame, text="SMS message", padding=15)
    input_frame.pack(fill="both", expand=True)

    ttk.Label(input_frame, text=f"Model: {MODEL_DISPLAY_NAME}").pack(anchor="w", pady=(0, 8))

    message_text = tk.Text(input_frame, height=8, wrap="word", font=("Segoe UI", 11),
                           relief="solid", borderwidth=1)
    message_text.pack(fill="both", expand=True)

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------
    button_frame = ttk.Frame(frame)
    button_frame.pack(anchor="w", pady=12)

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------
    result_frame = ttk.LabelFrame(frame, text="Prediction result", padding=15)
    result_frame.pack(fill="x")

    result_label = tk.Label(result_frame, text="Type a message and press Predict.",
                            font=("Segoe UI", 16, "bold"), background="#F4F6F9", anchor="w")
    result_label.pack(fill="x")

    details_label = ttk.Label(result_frame, text="", wraplength=840, justify="left")
    details_label.pack(anchor="w", pady=(6, 0))

    status_label = tk.Label(frame, text=status_text, foreground=status_color, background="#F4F6F9",
                            font=("Segoe UI", 9))
    status_label.pack(anchor="w", pady=(10, 0))

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------
    def predict():
        """Read the message, predict it and color the result."""
        message = message_text.get("1.0", "end").strip()  # "1.0" = line 1, character 0
        if message == "":
            result_label.config(text="Prediction failed", foreground=SPAM_COLOR)
            details_label.config(text="The message is empty. Please type an SMS message.")
            messagebox.showerror("SMS Spam Detection", "The message is empty. Please type an SMS message.")
            return

        try:
            result = predict_message(message)
        except Exception as error:
            result_label.config(text="Prediction failed", foreground=SPAM_COLOR)
            details_label.config(text=str(error))
            messagebox.showerror("SMS Spam Detection", f"The prediction could not be made:\n{error}")
            return

        if result["label"] == "spam":
            result_label.config(text="SPAM", foreground=SPAM_COLOR)
        else:
            result_label.config(text="HAM — Not Spam", foreground=HAM_COLOR)

        details = f"Message after cleaning: \"{result['clean_text']}\""
        if result["known_words"] == 0:
            details += ("\nWarning: none of the words are in the model's vocabulary (or nothing is left after "
                        "removing numbers, symbols and stopwords), so this prediction is not reliable.")
        details_label.config(text=details)

    def clear():
        """Empty the text box and the result."""
        message_text.delete("1.0", "end")
        result_label.config(text="Type a message and press Predict.", foreground="black")
        details_label.config(text="")

    ttk.Button(button_frame, text="Predict Message", style="Predict.TButton",
               command=predict).pack(side="left", padx=(0, 10))
    ttk.Button(button_frame, text="Clear", command=clear).pack(side="left")

    return frame
