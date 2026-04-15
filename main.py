import tensorflow as tf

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

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model

def main():
    

