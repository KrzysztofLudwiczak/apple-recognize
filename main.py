import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array


IMG_SIZE = (64,64)
BATCH_SIZE = 64
EPOCHS = 3

def first_model(class_number : int) -> tf.keras.Model:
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

    ])

    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy", metrics=["accuracy"]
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




def main():
        train_ds, val_ds = load_data()
        class_name = train_ds.class_names
        print(class_name)

        model = first_model(len(class_name))

        model.fit(train_ds,validation_data=val_ds, epochs=EPOCHS)


        test_loss, test_acc = model.evaluate(val_ds)
        print("\nTest accuracy:", test_acc)
