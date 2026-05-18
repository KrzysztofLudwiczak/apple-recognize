import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

IMG_SIZE = (128, 128)

DL_MODEL_PATH = "saved_model/best_dl_model.keras"
CLASS_NAMES_PATH = "dataset/classname.txt"


dl_model = tf.keras.models.load_model(DL_MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines()]


def predict_dl(image_path):
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = dl_model.predict(img_array)[0]

    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]

    print("Predicted fruit:", predicted_class)
    return predicted_class, prediction

def update_chart(prediction):
    global chart_canvas

    top_indexes = np.argsort(prediction)[-5:][::-1]
    top_classes = [class_names[i] for i in top_indexes]
    top_values = [prediction[i] * 100 for i in top_indexes]

    fig = Figure(figsize=(10, 8), dpi=120)
    ax = fig.add_subplot(111)

    ax.bar(top_classes, top_values)
    ax.set_ylabel("Confidence (%)")
    ax.set_title("Top 5 predictions")
    ax.set_ylim(0, 100)

    ax.tick_params(axis='x', rotation=30)

    if chart_canvas is not None:
        chart_canvas.get_tk_widget().destroy()

    chart_canvas = FigureCanvasTkAgg(fig, master=root)
    chart_canvas.draw()
    chart_canvas.get_tk_widget().pack(pady=10)

def choose_image():
    file_path = filedialog.askopenfilename(
        title="Choose image",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png"),
            ("All files", "*.*")
        ]
    )

    if not file_path:
        return

    image = Image.open(file_path)
    image = image.resize((250, 250))
    image_tk = ImageTk.PhotoImage(image)

    image_label.config(image=image_tk)
    image_label.image = image_tk

    dl_result, prediction = predict_dl(file_path)

    dl_result_label.config(text=f"DL model: {dl_result}")
    update_chart(prediction)


root = tk.Tk()
root.title("Fruit Recognition")
root.geometry("500x500")

title_label = tk.Label(root, text="Fruit Recognition App", font=("Arial", 18))
title_label.pack(pady=10)

choose_button = tk.Button(root, text="Choose image", command=choose_image)
choose_button.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

dl_result_label = tk.Label(root, text="DL model: -", font=("Arial", 14))
dl_result_label.pack(pady=10)
chart_canvas = None
root.mainloop()