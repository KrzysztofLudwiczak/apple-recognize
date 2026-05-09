import tensorflow as tf
import numpy as np
import os
import shutil
import json
from tensorflow.keras.utils import load_img, img_to_array

IMG_SIZE = (128,128)
BATCH_SIZE = 64
EPOCHS = 40

MODEL_DIR = "saved_model"
MODEL_PATH = os.path.join(MODEL_DIR, "dl_model.keras")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.json")

def clear_saved_data():
    if os.path.exists(MODEL_DIR):
        shutil.rmtree(MODEL_DIR)
        print("Old saved model data removed.")
    else:
        print("No saved data to remove.")


def first_model(class_number: int) -> tf.keras.Model:
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.05),
    ])

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

        data_augmentation,
        tf.keras.layers.Rescaling(1.0 / 255),

        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(128, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.4),

        tf.keras.layers.Dense(class_number, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def load_data():
    train_ds = tf.keras.utils.image_dataset_from_directory("dataset/train",
    image_size = IMG_SIZE,
    batch_size = BATCH_SIZE
    )

    val_ds = tf.keras.utils.image_dataset_from_directory("dataset/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE)

    return train_ds, val_ds

def predict_single_image(model, class_names, image_path):
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]

    print("Predicted class:", predicted_class)

def save_training_history(history):
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history.history, f)

    print("History saved")


def main():
    # clear_saved_data()

    train_ds, val_ds = load_data()

    class_names = train_ds.class_names
    print(class_names)

    model = first_model(len(class_names))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    test_loss, test_acc = model.evaluate(val_ds)
    print("\nValidation accuracy:", test_acc)

    os.makedirs(MODEL_DIR, exist_ok=True)

    model.save(MODEL_PATH)
    print("Model saved:", MODEL_PATH)

    save_training_history(history)


if __name__ == "__main__":
    main()