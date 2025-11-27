import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import numpy as np


# ---------------------------------------------------------
# Load trained model + preprocessor
# ---------------------------------------------------------
try:
    model = joblib.load("rf_model.pkl")
    prep = joblib.load("preprocessor.pkl")
except FileNotFoundError:
    raise FileNotFoundError(
        "❌ Missing rf_model.pkl or preprocessor.pkl. Train and save both first."
    )


# ---------------------------------------------------------
# Preprocess user input using the SAME steps as training
# ---------------------------------------------------------
def preprocess_features(raw_features):
    try:
        features = np.array([float(x) for x in raw_features]).reshape(1, -1)
    except:
        return None

    # Impute
    features = prep.imputer.transform(features)

    # Scale (if scaler is enabled)
    if prep.scaler is not None:
        features = prep.scaler.transform(features)

    return features


# ---------------------------------------------------------
# Predict Button Handler
# ---------------------------------------------------------
def on_predict():
    material = entry_material.get().strip()

    if material == "":
        messagebox.showerror("Error", "Please enter a material name.")
        return

    raw_features = [
        entry_f1.get(),
        entry_f2.get(),
        entry_f3.get(),
        entry_f4.get(),
        entry_f5.get(),
        entry_f6.get(),
        entry_f7.get(),
        entry_f8.get(),
    ]

    # Preprocess
    features = preprocess_features(raw_features)
    if features is None:
        messagebox.showerror("Error", "All features must be valid numbers.")
        return

    # Predict
    pred = model.predict(features)[0]

    label_result.config(text=f"Material: {material}\nPredicted Label: {pred}")


# ---------------------------------------------------------
# Pink Button UI (identical to your original)
# ---------------------------------------------------------
def pink_button(parent, text, command):
    canvas = tk.Canvas(
        parent, width=280, height=70, bg=window['bg'], highlightthickness=0
    )
    canvas.pack(pady=15)

    def rounded_rect(x1, y1, x2, y2, r, **kwargs):
        points = [
            x1+r, y1, x2-r, y1, x2, y1,
            x2, y1+r, x2, y2-r, x2, y2,
            x2-r, y2, x1+r, y2, x1, y2,
            x1, y2-r, x1, y1+r, x1, y1
        ]
        return canvas.create_polygon(points, smooth=True, **kwargs)

    rounded_rect(12, 12, 260, 60, 20, fill="#C21871", outline="#C21871")
    rounded_rect(7, 7, 255, 55, 20, fill="#FF1493", outline="#FF1493")

    canvas.create_text(131, 32, text=text, fill="white",
                       font=("Arial", 15, "bold"))

    canvas.bind("<Button-1>", lambda event: command())

    import random
    def sparkle():
        x = random.randint(20, 240)
        y = random.randint(10, 50)
        sparkle_obj = canvas.create_text(
            x, y, text="✦", fill="white",
            font=("Arial", random.randint(8, 12))
        )
        canvas.after(300, lambda: canvas.delete(sparkle_obj))
        canvas.after(150, sparkle)
    sparkle()

    return canvas


# ---------------------------------------------------------
# GUI Layout
# ---------------------------------------------------------
window = tk.Tk()
window.title("Random Forest Predictor — 8 Features")
window.geometry("520x720")
window.resizable(False, False)

frame = ttk.Frame(window, padding=20)
frame.pack(fill="both", expand=True)

label_material = ttk.Label(frame, text="Material Name:", font=("Arial", 13))
label_material.pack()
entry_material = ttk.Entry(frame, width=40, font=("Arial", 12))
entry_material.pack(pady=(0, 10))

entry_boxes = []
for i in range(1, 9):
    ttk.Label(frame, text=f"Feature {i}:", font=("Arial", 13)).pack()
    entry = ttk.Entry(frame, width=40, font=("Arial", 12))
    entry.pack(pady=(0, 10))
    entry_boxes.append(entry)

entry_f1, entry_f2, entry_f3, entry_f4, entry_f5, entry_f6, entry_f7, entry_f8 = entry_boxes

pink_button(frame, "Predict Label", on_predict)

label_result = ttk.Label(frame, text="", font=("Arial", 15))
label_result.pack(pady=20)

window.mainloop()
