import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk


import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import joblib
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern

IMG_SIZE = (128, 128)

DL_MODEL_PATH = "saved_model/best_dl_model.keras"
CLASS_NAMES_PATH = "dataset/classname.txt"


dl_model = tf.keras.models.load_model(DL_MODEL_PATH)
svm_data = joblib.load("saved_model/svm_model.joblib")

svm_model = svm_data["svm"]
svm_scaler = svm_data["scaler"]
svm_pca = svm_data["pca"]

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

def extract_features(image):
    image = image.astype(np.uint8)

    features = []

    hsv = rgb2hsv(image)

    for channel in range(3):
        hist, _ = np.histogram(
            hsv[:, :, channel],
            bins=16,
            range=(0, 1)
        )

        hist = hist.astype(np.float32)

        if hist.sum() > 0:
            hist /= hist.sum()

        features.extend(hist)

    gray = rgb2gray(image)
    gray = (gray * 255).astype(np.uint8)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    features.extend(hog_features)

    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    lbp_hist, _ = np.histogram(
        lbp,
        bins=np.arange(11),
        range=(0, 10)
    )

    lbp_hist = lbp_hist.astype(np.float32)

    if lbp_hist.sum() > 0:
        lbp_hist /= lbp_hist.sum()

    features.extend(lbp_hist)

    return np.array(features, dtype=np.float32)

def predict_svm(image_path):
    img = load_img(
        image_path,
        target_size=(64, 64)
    )

    img = img_to_array(img)

    features = extract_features(img)

    features = svm_scaler.transform(
        features.reshape(1, -1)
    )

    features = svm_pca.transform(features)

    probs = svm_model.predict_proba(features)[0]

    predicted_index = np.argmax(probs)
    predicted_class = class_names[predicted_index]

    return predicted_class, probs

def update_chart(prediction):
    global chart_canvas

    top_indexes = np.argsort(prediction)[-5:][::-1]
    top_classes = [class_names[i] for i in top_indexes]
    top_values = [prediction[i] * 100 for i in top_indexes]

    fig = Figure(figsize=(5, 3), dpi=100)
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
    chart_canvas.get_tk_widget().pack(side=tk.LEFT, padx=10)

def update_svm_chart(prediction):

    global svm_chart_canvas

    top_indexes = np.argsort(prediction)[-5:][::-1]

    top_classes = [class_names[i] for i in top_indexes]
    top_values = [prediction[i] * 100 for i in top_indexes]

    fig = Figure(figsize=(5, 3), dpi=100)
    ax = fig.add_subplot(111)

    ax.bar(top_classes, top_values)

    ax.set_ylabel("Confidence (%)")
    ax.set_title("Top 5 SVM predictions")
    ax.set_ylim(0, 100)

    ax.tick_params(axis='x', rotation=30)

    if svm_chart_canvas is not None:
        svm_chart_canvas.get_tk_widget().destroy()

    svm_chart_canvas = FigureCanvasTkAgg(
        fig,
        master=root
    )

    svm_chart_canvas.draw()
    svm_chart_canvas.get_tk_widget().pack(side=tk.LEFT, padx=10)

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

    dl_result, dl_prediction = predict_dl(file_path)

    svm_result, svm_prediction = predict_svm(file_path)

    dl_result_label.config(
        text=f"DL model: {dl_result}"
    )

    svm_result_label.config(
        text=f"SVM model: {svm_result}"
    )

    update_chart(dl_prediction)
    update_svm_chart(svm_prediction)


root = tk.Tk()
root.title("Fruit Recognition")
root.geometry("1200x900")

title_label = tk.Label(root, text="Fruit Recognition App", font=("Arial", 18))
title_label.pack(pady=10)

choose_button = tk.Button(root, text="Choose image", command=choose_image)
choose_button.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

dl_result_label = tk.Label(root, text="DL model: -", font=("Arial", 14))
dl_result_label.pack(pady=10)

svm_result_label = tk.Label(
    root,
    text="SVM model: -",
    font=("Arial", 14)
)

svm_result_label.pack(pady=10)
chart_canvas = None
svm_chart_canvas = None
root.mainloop()