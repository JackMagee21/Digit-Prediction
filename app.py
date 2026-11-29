import tkinter as tk
from PIL import Image, ImageDraw

CANVAS_SIZE = 280
BRUSH_RADIUS = 9

# "L" makes the canvas grayscale: one number per pixel, 0 to 255, just like MNIST
image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
draw = ImageDraw.Draw(image)

def paint(event): 
    x = event.x
    y = event.y
    canvas.create_oval(x - BRUSH_RADIUS, y - BRUSH_RADIUS, x + BRUSH_RADIUS, y + BRUSH_RADIUS, fill="white", outline="white")
    
    draw.ellipse([x - BRUSH_RADIUS, y - BRUSH_RADIUS, x + BRUSH_RADIUS, y + BRUSH_RADIUS], fill=255)

def clear():
    canvas.delete("all")
    draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=0)

def predict():
    image.show()

# 5. WINDOW AND WIDGETS
root = tk.Tk()
root.title("Digit Recognizer")

canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black")
canvas.pack()

clear_button = tk.Button(root, text="Clear", command=clear)
clear_button.pack()

predict_button = tk.Button(root, text="Predict", command=predict)
predict_button.pack()

result_label = tk.Label(root, text="Draw a digit")
result_label.pack()

# 6. CONNECT THE MOUSE
canvas.bind("<B1-Motion>", paint)

# 7. START THE APP
root.mainloop()