import threading
import tkinter as tk
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageTk
from scipy import ndimage

# 1. SETTINGS
CANVAS_SIZE = 280
BRUSH_RADIUS = 9
MODEL_PATH = Path(__file__).parent / "models" / "digit_model.keras"
LIVE_UPDATE_MS = 50  # while drawing, re-guess at most this often (about 20 times a second)

# Colours for the dark theme
BG = "#16181d"
PANEL = "#1f2229"
TEXT = "#e8eaed"
MUTED = "#8b919c"
ACCENT = "#4f8cff"
BAR_BG = "#2a2e37"
BUTTON = "#2d323c"
BUTTON_HOVER = "#3a404c"

# 2. STATE
# "L" makes the canvas grayscale: one number per pixel, 0 to 255, just like MNIST
image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
draw = ImageDraw.Draw(image)

strokes = []        # every stroke is a list of (x, y) points, kept so Undo can redraw
model = None        # filled in by the background loader
pending_job = None  # the scheduled live prediction, if there is one


# 3. TURN THE DRAWING INTO AN MNIST-STYLE 28x28 IMAGE
def to_mnist(img):
    """MNIST digits fit in a 20x20 box, centred by mass inside a 28x28 frame."""
    box = img.getbbox()
    if box is None:
        return None

    digit = img.crop(box)
    w, h = digit.size
    scale = 20.0 / max(w, h)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    digit = digit.resize(new_size, Image.LANCZOS)

    small = Image.new("L", (28, 28), 0)
    small.paste(digit, ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2))

    pixels = np.array(small, dtype=np.float32)
    cy, cx = ndimage.center_of_mass(pixels)
    pixels = ndimage.shift(pixels, (14 - cy, 14 - cx), order=1, mode="constant")
    return np.clip(pixels, 0, 255) / 255.0


# 4. DRAWING
def draw_segment(x0, y0, x1, y1):
    r = BRUSH_RADIUS
    canvas.create_line(x0, y0, x1, y1, fill="white", width=r * 2,
                       capstyle=tk.ROUND, joinstyle=tk.ROUND)
    draw.line([x0, y0, x1, y1], fill=255, width=r * 2)
    draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=255)


def start_stroke(event):
    strokes.append([(event.x, event.y)])
    draw_segment(event.x, event.y, event.x, event.y)
    if live_var.get():
        throttle_predict()


def paint(event):
    if not strokes:
        return
    x0, y0 = strokes[-1][-1]
    strokes[-1].append((event.x, event.y))
    draw_segment(x0, y0, event.x, event.y)
    if live_var.get():
        throttle_predict()


def end_stroke(event):
    if live_var.get():
        cancel_pending()
        predict()  # one final guess with the finished stroke


def redraw():
    canvas.delete("all")
    draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=0)
    for stroke in strokes:
        prev = stroke[0]
        for point in stroke:
            draw_segment(*prev, *point)
            prev = point


def clear(event=None):
    cancel_pending()
    strokes.clear()
    redraw()
    reset_results()


def undo(event=None):
    if not strokes:
        return
    strokes.pop()
    redraw()
    if strokes:
        predict()
    else:
        reset_results()


# 5. PREDICTING
def cancel_pending():
    global pending_job
    if pending_job is not None:
        root.after_cancel(pending_job)
        pending_job = None


def throttle_predict():
    """Called on every mouse move. Only queues a guess if one isn't already waiting,
    so the model runs about every LIVE_UPDATE_MS instead of on every single pixel."""
    global pending_job
    if pending_job is None:
        pending_job = root.after(LIVE_UPDATE_MS, predict)


def predict(event=None):
    global pending_job
    pending_job = None

    pixels = to_mnist(image)
    if pixels is None:
        reset_results()
        return

    show_preview(pixels)

    if model is None:
        status_label.config(text="Model is still loading…")
        return

    probs = model(pixels[np.newaxis, ...], training=False).numpy()[0]
    digit = int(np.argmax(probs))
    digit_label.config(text=str(digit), fg=TEXT)
    confidence_label.config(text=f"{probs[digit] * 100:.1f}% confident")
    show_bars(probs)


# 6. RESULT DISPLAYS
def show_preview(pixels):
    small = Image.fromarray((pixels * 255).astype(np.uint8))
    big = small.resize((PREVIEW_SIZE, PREVIEW_SIZE), Image.NEAREST)
    preview_label.photo = ImageTk.PhotoImage(big)  # keep a reference or Tk drops it
    preview_label.config(image=preview_label.photo)


def show_bars(probs):
    bars.delete("all")
    top = int(np.argmax(probs)) if probs is not None else -1
    for i in range(10):
        y = i * BAR_ROW + 4
        p = 0.0 if probs is None else float(probs[i])
        colour = ACCENT if i == top else "#5b6170"
        bars.create_text(10, y + BAR_H / 2, text=str(i), fill=TEXT if i == top else MUTED,
                         font=("Helvetica", 12, "bold"))
        bars.create_rectangle(26, y, 26 + BAR_W, y + BAR_H, fill=BAR_BG, width=0)
        if p > 0:
            bars.create_rectangle(26, y, 26 + max(2, BAR_W * p), y + BAR_H, fill=colour, width=0)
        bars.create_text(26 + BAR_W + 8, y + BAR_H / 2, text=f"{p * 100:4.1f}%", anchor="w",
                         fill=TEXT if i == top else MUTED, font=("Menlo", 10))


def reset_results():
    digit_label.config(text="?", fg=MUTED)
    confidence_label.config(text="Draw a digit")
    preview_label.config(image=blank_preview)
    show_bars(None)


# 7. LOAD THE MODEL WITHOUT FREEZING THE WINDOW
# TensorFlow is slow to import, so it loads on a background thread.
# Tkinter must only be touched from the main thread, so the main thread checks back.
load_result = {}


def load_model():
    try:
        import tensorflow as tf
        load_result["model"] = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:  # missing file, broken install, etc.
        load_result["error"] = e


def check_model_loaded():
    global model
    if "error" in load_result:
        status_label.config(text=f"Could not load model: {load_result['error']}", fg="#ff6b6b")
    elif "model" in load_result:
        model = load_result["model"]
        status_label.config(text="Model ready  ·  Enter = predict  ·  Esc = clear  ·  Ctrl/⌘+Z = undo")
        if strokes:
            predict()
    else:
        root.after(100, check_model_loaded)


# 8. A FLAT BUTTON (tk.Button ignores colours on macOS, so build one from a Label)
def make_button(parent, text, command):
    b = tk.Label(parent, text=text, bg=BUTTON, fg=TEXT, padx=16, pady=8,
                 font=("Helvetica", 12, "bold"), cursor="hand2")
    b.bind("<Button-1>", lambda e: command())
    b.bind("<Enter>", lambda e: b.config(bg=BUTTON_HOVER))
    b.bind("<Leave>", lambda e: b.config(bg=BUTTON))
    return b


# 9. WINDOW AND WIDGETS
root = tk.Tk()
root.title("Digit Recognizer")
root.configure(bg=BG, padx=20, pady=20)
root.resizable(False, False)

title = tk.Label(root, text="Digit Recognizer", bg=BG, fg=TEXT, font=("Helvetica", 20, "bold"))
title.grid(row=0, column=0, columnspan=2, sticky="w")
subtitle = tk.Label(root, text="Draw a single digit (0–9) in the box", bg=BG, fg=MUTED,
                    font=("Helvetica", 12))
subtitle.grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 14))

# Left side: the drawing area and controls
left = tk.Frame(root, bg=BG)
left.grid(row=2, column=0, sticky="n")

canvas = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black",
                   highlightthickness=2, highlightbackground=BAR_BG, cursor="crosshair")
canvas.pack()

controls = tk.Frame(left, bg=BG)
controls.pack(fill="x", pady=(12, 0))
make_button(controls, "Clear", clear).pack(side="left")
make_button(controls, "Undo", undo).pack(side="left", padx=8)
predict_button = make_button(controls, "Predict", predict)
predict_button.config(bg=ACCENT)
predict_button.bind("<Enter>", lambda e: predict_button.config(bg="#6a9dff"))
predict_button.bind("<Leave>", lambda e: predict_button.config(bg=ACCENT))
predict_button.pack(side="right")

live_var = tk.BooleanVar(value=True)
live_check = tk.Checkbutton(left, text="Live prediction", variable=live_var, bg=BG, fg=MUTED,
                            selectcolor=PANEL, activebackground=BG, activeforeground=TEXT,
                            highlightthickness=0, font=("Helvetica", 11))
live_check.pack(anchor="w", pady=(8, 0))

# Right side: the answer, the probabilities and what the model sees
right = tk.Frame(root, bg=PANEL, padx=16, pady=14)
right.grid(row=2, column=1, sticky="n", padx=(20, 0))

top_row = tk.Frame(right, bg=PANEL)
top_row.pack(fill="x")

answer = tk.Frame(top_row, bg=PANEL)
answer.pack(side="left", anchor="n")
tk.Label(answer, text="PREDICTION", bg=PANEL, fg=MUTED, font=("Helvetica", 10, "bold")).pack(anchor="w")
digit_label = tk.Label(answer, text="?", bg=PANEL, fg=MUTED, font=("Helvetica", 64, "bold"))
digit_label.pack(anchor="w")
confidence_label = tk.Label(answer, text="Draw a digit", bg=PANEL, fg=MUTED, font=("Helvetica", 12))
confidence_label.pack(anchor="w")

PREVIEW_SIZE = 112  # 28 x 4
seen = tk.Frame(top_row, bg=PANEL)
seen.pack(side="right", anchor="n", padx=(24, 0))
tk.Label(seen, text="MODEL SEES (28×28)", bg=PANEL, fg=MUTED, font=("Helvetica", 10, "bold")).pack(anchor="w")
blank_preview = ImageTk.PhotoImage(Image.new("L", (PREVIEW_SIZE, PREVIEW_SIZE), 0))
preview_label = tk.Label(seen, image=blank_preview, bg="black", bd=0)
preview_label.pack(anchor="w", pady=(6, 0))

tk.Label(right, text="PROBABILITIES", bg=PANEL, fg=MUTED,
         font=("Helvetica", 10, "bold")).pack(anchor="w", pady=(16, 4))
BAR_W, BAR_H, BAR_ROW = 200, 14, 22
bars = tk.Canvas(right, width=26 + BAR_W + 60, height=BAR_ROW * 10 + 4, bg=PANEL, highlightthickness=0)
bars.pack(anchor="w")

status_label = tk.Label(root, text="Loading model…", bg=BG, fg=MUTED, font=("Helvetica", 11))
status_label.grid(row=3, column=0, columnspan=2, sticky="w", pady=(14, 0))

# 10. CONNECT THE MOUSE AND KEYBOARD
canvas.bind("<ButtonPress-1>", start_stroke)
canvas.bind("<B1-Motion>", paint)
canvas.bind("<ButtonRelease-1>", end_stroke)
root.bind("<Return>", predict)
root.bind("<Escape>", clear)
root.bind("<Control-z>", undo)
try:
    root.bind("<Command-z>", undo)  # macOS only
except tk.TclError:
    pass

# 11. START THE APP
reset_results()
threading.Thread(target=load_model, daemon=True).start()
check_model_loaded()
root.mainloop()
