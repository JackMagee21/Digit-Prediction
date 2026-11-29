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

# Network view layout, in pixels: input thumbnail, 8x16 grid of hidden neurons, column of outputs
NET_W, NET_H = 500, 310
THUMB, THUMB_X, THUMB_Y = 84, 12, 120
HID_COLS, HID_ROWS, HID_GAP = 8, 16, 13
HID_X, HID_Y = 200, 58
OUT_X, OUT_Y, OUT_GAP = 430, 60, 21.5

# Colours for the dark theme
BG = "#16181d"
PANEL = "#1f2229"
TEXT = "#e8eaed"
MUTED = "#8b919c"
ACCENT = "#4f8cff"
NODE_OFF = "#2f3440"
BUTTON = "#2d323c"
BUTTON_HOVER = "#3a404c"

# 2. STATE
# "L" makes the canvas grayscale: one number per pixel, 0 to 255, just like MNIST
image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
draw = ImageDraw.Draw(image)

last_point = None   # where the mouse was last, so strokes join up into lines
model = None        # filled in by the background loader
weights = None      # (W1, b1, W2, b2) read from the model, used to show the neurons firing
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
    global last_point
    last_point = (event.x, event.y)
    draw_segment(event.x, event.y, event.x, event.y)
    throttle_predict()


def paint(event):
    global last_point
    if last_point is None:
        return
    draw_segment(*last_point, event.x, event.y)
    last_point = (event.x, event.y)
    throttle_predict()


def end_stroke(event):
    global last_point
    last_point = None
    cancel_pending()
    predict()  # one final guess with the finished stroke


def clear(event=None):
    cancel_pending()
    canvas.delete("all")
    draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=0)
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


def predict():
    global pending_job
    pending_job = None

    pixels = to_mnist(image)
    if pixels is None:
        reset_results()
        return
    if model is None:
        status_label.config(text="Model is still loading…")
        return

    probs = model(pixels[np.newaxis, ...], training=False).numpy()[0]
    digit = int(np.argmax(probs))
    digit_label.config(text=str(digit), fg=TEXT)
    confidence_label.config(text=f"{probs[digit] * 100:.1f}% sure")
    show_network(pixels, probs)


def reset_results():
    digit_label.config(text="?", fg=MUTED)
    confidence_label.config(text="Draw a digit")
    show_network(None, None)


# 6. THE NETWORK VIEW: watch the neurons fire while you draw
# Tk has no transparency, so "faint" is done by mixing a colour towards the background.
def mix(c1, c2, t):
    t = max(0.0, min(1.0, t))
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def glow(t):
    """0 = off, 0.6 = blue, 1 = white hot."""
    if t < 0.6:
        return mix(NODE_OFF, ACCENT, t / 0.6)
    return mix(ACCENT, "#ffffff", (t - 0.6) / 0.4)


def hidden_xy(i):
    return HID_X + (i % HID_COLS) * HID_GAP, HID_Y + (i // HID_COLS) * HID_GAP


def output_xy(d):
    return OUT_X, OUT_Y + d * OUT_GAP


def show_network(pixels, probs):
    net.delete("edge")

    if pixels is None or weights is None:
        net.itemconfig(net_input, image=blank_thumb)
        for dot in hidden_dots:
            net.itemconfig(dot, fill=NODE_OFF)
        for d in range(10):
            net.itemconfig(out_dots[d], fill=NODE_OFF, outline=NODE_OFF)
            net.itemconfig(out_texts[d], fill=MUTED)
            net.itemconfig(out_probs[d], text="", fill=MUTED)
        return

    W1, b1, W2, b2 = weights
    # The same sum every hidden neuron does inside the model: weights × pixels + bias, then ReLU
    hidden = np.maximum(0, pixels.reshape(-1) @ W1 + b1)
    strength = hidden / hidden.max() if hidden.max() > 0 else hidden
    top = int(np.argmax(probs))

    # Input thumbnail: the 28x28 image the model is actually given
    thumb = Image.fromarray((pixels * 255).astype(np.uint8)).resize((THUMB, THUMB), Image.NEAREST)
    net.thumb = ImageTk.PhotoImage(thumb)  # keep a reference or Tk drops it
    net.itemconfig(net_input, image=net.thumb)

    # Pixels -> hidden: a line into every neuron that is firing strongly
    for i in np.flatnonzero(strength > 0.35):
        x, y = hidden_xy(i)
        src_y = THUMB_Y + THUMB * ((i // HID_COLS) + 0.5) / HID_ROWS
        net.create_line(THUMB_X + THUMB, src_y, x, y, fill=mix(PANEL, ACCENT, strength[i] * 0.45),
                        tags="edge")

    # Hidden -> output: how much each firing neuron pushes each digit up (activation × weight)
    votes = hidden[:, None] * W2
    vmax = votes.max()
    if vmax > 0:
        strong = np.argwhere(votes > 0.15 * vmax)
        strong = strong[np.argsort(votes[strong[:, 0], strong[:, 1]])]  # weakest first, strongest on top
        for h, d in strong:
            v = votes[h, d] / vmax
            x0, y0 = hidden_xy(h)
            x1, y1 = output_xy(d)
            colour = mix(PANEL, ACCENT if d == top else "#9aa3b5", v * (0.9 if d == top else 0.5))
            net.create_line(x0, y0, x1, y1, fill=colour, width=1 + 2 * v if d == top else 1, tags="edge")
    net.tag_lower("edge")

    for i, dot in enumerate(hidden_dots):
        net.itemconfig(dot, fill=glow(strength[i]))
    for d in range(10):
        p = float(probs[d])
        net.itemconfig(out_dots[d], fill=glow(p), outline="#ffffff" if d == top else NODE_OFF)
        net.itemconfig(out_texts[d], fill="#ffffff" if p > 0.3 else TEXT if p > 0.05 else MUTED)
        net.itemconfig(out_probs[d], text=f"{p * 100:.0f}%", fill=TEXT if d == top else MUTED)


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


def load_weights():
    """Read (never change) the two Dense layers' numbers so the network view can show them."""
    global weights
    try:
        dense = [layer for layer in model.layers if len(layer.get_weights()) == 2]
        W1, b1 = dense[0].get_weights()
        W2, b2 = dense[1].get_weights()
        if W1.shape == (784, 128) and W2.shape == (128, 10):
            weights = (W1, b1, W2, b2)
    except Exception:
        weights = None  # the network view just stays dark


def check_model_loaded():
    global model
    if "error" in load_result:
        status_label.config(text=f"Could not load model: {load_result['error']}", fg="#ff6b6b")
    elif "model" in load_result:
        model = load_result["model"]
        load_weights()
        status_label.config(text="Model ready  ·  Esc = clear")
        predict()  # catch up on anything drawn while loading
    else:
        root.after(100, check_model_loaded)


# 8. WINDOW AND WIDGETS
root = tk.Tk()
root.title("Digit Recognizer")
root.configure(bg=BG, padx=20, pady=20)
root.resizable(False, False)

# Left: the drawing area and the Clear button
left = tk.Frame(root, bg=BG)
left.grid(row=0, column=0, sticky="n")

canvas = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black",
                   highlightthickness=2, highlightbackground=NODE_OFF, cursor="crosshair")
canvas.pack()

# tk.Button ignores colours on macOS, so the button is a Label that acts like one
clear_button = tk.Label(left, text="Clear", bg=BUTTON, fg=TEXT, pady=8,
                        font=("Helvetica", 12, "bold"), cursor="hand2")
clear_button.bind("<Button-1>", clear)
clear_button.bind("<Enter>", lambda e: clear_button.config(bg=BUTTON_HOVER))
clear_button.bind("<Leave>", lambda e: clear_button.config(bg=BUTTON))
clear_button.pack(fill="x", pady=(12, 0))

# Right: the neurons, then what it thinks the digit is
panel = tk.Frame(root, bg=PANEL, padx=8, pady=8)
panel.grid(row=0, column=1, sticky="n", padx=(20, 0))

net = tk.Canvas(panel, width=NET_W, height=NET_H, bg=PANEL, highlightthickness=0)
net.pack(side="left")

label_font = ("Helvetica", 10, "bold")
net.create_text(THUMB_X, 22, text="INPUT", anchor="w", fill=MUTED, font=label_font)
net.create_text(HID_X - 6, 22, text="128 NEURONS", anchor="w", fill=MUTED, font=label_font)
net.create_text(OUT_X - 10, 22, text="OUTPUT", anchor="w", fill=MUTED, font=label_font)
net.create_text(THUMB_X, NET_H - 12, anchor="w", fill=MUTED, font=("Helvetica", 10),
                text="Brighter = firing harder.  Blue lines = voting for the guess.")

blank_thumb = ImageTk.PhotoImage(Image.new("L", (THUMB, THUMB), 0))
net_input = net.create_image(THUMB_X, THUMB_Y, image=blank_thumb, anchor="nw")
hidden_dots = []
for i in range(128):
    x, y = hidden_xy(i)
    hidden_dots.append(net.create_oval(x - 4.5, y - 4.5, x + 4.5, y + 4.5, fill=NODE_OFF, width=0))
out_dots, out_texts, out_probs = [], [], []
for d in range(10):
    x, y = output_xy(d)
    out_dots.append(net.create_oval(x - 9, y - 9, x + 9, y + 9, fill=NODE_OFF, outline=NODE_OFF, width=1.5))
    out_texts.append(net.create_text(x, y, text=str(d), fill=MUTED, font=("Helvetica", 10, "bold")))
    out_probs.append(net.create_text(x + 18, y, text="", anchor="w", fill=MUTED, font=("Menlo", 10)))

answer = tk.Frame(panel, bg=PANEL, width=130)
answer.pack(side="left", fill="y", padx=(8, 8))
answer.pack_propagate(False)
tk.Label(answer, text="IT THINKS", bg=PANEL, fg=MUTED, font=label_font).pack(pady=(90, 0))
digit_label = tk.Label(answer, text="?", bg=PANEL, fg=MUTED, font=("Helvetica", 80, "bold"))
digit_label.pack()
confidence_label = tk.Label(answer, text="Draw a digit", bg=PANEL, fg=MUTED, font=("Helvetica", 12))
confidence_label.pack()

status_label = tk.Label(root, text="Loading model…", bg=BG, fg=MUTED, font=("Helvetica", 11))
status_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(12, 0))

# 9. CONNECT THE MOUSE AND KEYBOARD
canvas.bind("<ButtonPress-1>", start_stroke)
canvas.bind("<B1-Motion>", paint)
canvas.bind("<ButtonRelease-1>", end_stroke)
root.bind("<Escape>", clear)

# 10. START THE APP
reset_results()
threading.Thread(target=load_model, daemon=True).start()
check_model_loaded()
root.mainloop()
