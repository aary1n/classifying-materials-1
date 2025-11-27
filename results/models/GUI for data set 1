import tkinter as tk
from tkinter import ttk, messagebox


# -----------------------------
# with band gap rule integrated in 
# -----------------------------
def predict_label(band_gap):
    try:
        bg = float(band_gap)
    except:
        return None
    
    return 1 if bg <= 0 else 0



# -----------------------------
# Button callback
# -----------------------------
def on_predict():
    compound = entry_compound.get()
    band_gap = entry_band_gap.get()

    if compound.strip() == "":
        messagebox.showerror("Error", "Please enter a compound name.")
        return
    
    result = predict_label(band_gap)

    if result is None:
        messagebox.showerror("Error", "Band gap must be a number.")
        return

    # ----- NEW LABEL-BASED OUTPUT -----
    if result == 1:
        output = f"{compound} is predicted as: 1 (conductive)"
    else:
        output = f"{compound} is predicted as: 0 (non-conductive)"

    label_result.config(text=output)



def pink_button(parent, text, command):
    canvas = tk.Canvas(
        parent,
        width=280,
        height=70,
        bg=window['bg'],
        highlightthickness=0
    )
    canvas.pack(pady=15)

    def rounded_rect(x1, y1, x2, y2, r, **kwargs):
        points = [
            x1+r, y1,
            x2-r, y1,
            x2, y1,
            x2, y1+r,
            x2, y2-r,
            x2, y2,
            x2-r, y2,
            x1+r, y2,
            x1, y2,
            x1, y2-r,
            x1, y1+r,
            x1, y1
        ]
        return canvas.create_polygon(points, smooth=True, **kwargs)

    # 3D Shadow
    rounded_rect(
        12, 12, 260, 60, 20,
        fill="#C21871", outline="#C21871"
    )

    # Main button
    rounded_rect(
        7, 7, 255, 55, 20,
        fill="#FF1493", outline="#FF1493"
    )

    # Text
    canvas.create_text(
        131, 32,
        text=text,
        fill="white",
        font=("Arial", 15, "bold")
    )

    # Click
    canvas.bind("<Button-1>", lambda event: command())

    # Sparkle animation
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



# -----------------------------
# UI SETUP
# -----------------------------
window = tk.Tk()
window.title("Label Predictor — Dataset 2")
window.geometry("500x360")
window.resizable(False, False)

frame = ttk.Frame(window, padding=20)
frame.pack(fill="both", expand=True)

label_compound = ttk.Label(frame, text="Compound Name:", font=("Arial", 13))
label_compound.pack(pady=(5, 5))

entry_compound = ttk.Entry(frame, width=40, font=("Arial", 12))
entry_compound.pack(pady=(0, 10))

label_band_gap = ttk.Label(frame, text="Band Gap (eV):", font=("Arial", 13))
label_band_gap.pack(pady=(5, 5))

entry_band_gap = ttk.Entry(frame, width=40, font=("Arial", 12))
entry_band_gap.pack(pady=(0, 15))


# -----------------------------
# HOT PINK BUTTON
# -----------------------------
pink_button(frame, "Predict Label", on_predict)

label_result = ttk.Label(frame, text="", font=("Arial", 14))
label_result.pack(pady=10)

window.mainloop()
