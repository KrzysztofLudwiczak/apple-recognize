import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.models import load_model
from PIL import Image


IMG_SIZE = (64,64)
BATCH_SIZE = 64
EPOCHS = 5
MODEL_PATH = "apple_binary_model.keras"


"""def first_model(class_number : int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Rescaling(1.0 / 255, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(class_number, activation="softmax")

    ])"""

def first_model() -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Rescaling(1.0 / 255, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"]
    )
    return model

def convert_to_binary(dataset, apple_index):
    return dataset.map(
        lambda x, y: (x, tf.cast(tf.equal(y, apple_index), tf.float32))
    )


def load_data():
    train_ds = tf.keras.utils.image_dataset_from_directory("dataset/train",
    image_size = IMG_SIZE,
    batch_size = BATCH_SIZE
    )

    val_ds = tf.keras.utils.image_dataset_from_directory("dataset/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE)

    class_names = train_ds.class_names
    print("Classes:", class_names)

    apple_index = class_names.index("apple")
    print("Apple index:", apple_index)

    train_ds = convert_to_binary(train_ds, apple_index)
    val_ds = convert_to_binary(val_ds, apple_index)

    return train_ds, val_ds

def predict_single_image(model, image_path):
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    print(f"Raw prediction: {prediction:.4f}")

    if prediction >= 0.5:
        print("Is APPLE")
    else:
        print("IS NOT APPLE")


def main():
    train_ds, val_ds = load_data()

    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
    else:
        model = first_model()

    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
    model.save("model.keras")
    val_loss, val_acc = model.evaluate(val_ds)
    print("\nValidation accuracy:", val_acc)

    predict_single_image(model, "dataset/test/11/15.jpg")
    img = Image.open("dataset/test/11/15.jpg")
    img.show()

if __name__ == "__main__":
    main()