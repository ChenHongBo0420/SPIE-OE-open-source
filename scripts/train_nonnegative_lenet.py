import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras


def build_model():
    return keras.Sequential(
        [
            keras.layers.Conv2D(
                6,
                kernel_size=(5, 5),
                strides=(1, 1),
                activation="tanh",
                input_shape=(28, 28, 1),
                padding="same",
                kernel_constraint=keras.constraints.NonNeg(),
            ),
            keras.layers.AveragePooling2D(pool_size=(2, 2), strides=(1, 1), padding="valid"),
            keras.layers.Conv2D(
                16,
                kernel_size=(5, 5),
                strides=(1, 1),
                activation="tanh",
                padding="valid",
                kernel_constraint=keras.constraints.NonNeg(),
            ),
            keras.layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2), padding="valid"),
            keras.layers.Flatten(),
            keras.layers.Dense(120, activation="tanh"),
            keras.layers.Dense(84, activation="tanh"),
            keras.layers.Dense(10, activation="softmax"),
        ],
        name="nonnegative_lenet5",
    )


def main():
    parser = argparse.ArgumentParser(description="Train the non-negative LeNet-5 MNIST baseline.")
    parser.add_argument("--output", default="models/mnist.h5", help="Path for the saved Keras model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tf.random.set_seed(args.seed)
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.reshape((60000, 28, 28, 1)).astype("float32") / 255.0
    x_test = x_test.reshape((10000, 28, 28, 1)).astype("float32") / 255.0
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)

    model = build_model()
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=args.epochs, batch_size=args.batch_size)
    test_loss, test_acc = model.evaluate(x_test, y_test)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Test loss: {test_loss:.6f}")
    print(f"Test accuracy: {test_acc:.6f}")
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
