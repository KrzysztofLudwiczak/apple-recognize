import tensorflow as tf
import numpy as np
import os
import shutil
import json
from tensorflow.keras.utils import load_img, img_to_array

IMG_SIZE = (128,128)
BATCH_SIZE = 64
EPOCHS = 20

MODEL_DIR = "saved_model"
MODEL_PATH = os.path.join(MODEL_DIR, "dl_model.keras")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.json")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_dl_model.keras")

def clear_saved_data():
    if os.path.exists(MODEL_DIR):
        shutil.rmtree(MODEL_DIR)
        print("Old saved model data removed.")
    else:
        print("No saved data to remove.")

# zapytaś czy możemy uzywać .MobileNetV2def
def first_model(class_number: int) -> tf.keras.Model:
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.05),
    ])

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        data_augmentation,
        tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1),
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.3),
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

    with open("dataset/classname.txt", "w", encoding="utf-8") as f:
        for name in class_names:
            f.write(name + "\n")
    class_names = train_ds.class_names
    print(class_names)

    model = first_model(len(class_names))
    os.makedirs(MODEL_DIR, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=20,
            restore_best_weights=True,
            min_delta=0.001
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=8,
            min_lr=0.00001
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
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



    save_training_history(history)


if __name__ == "__main__":
    main()