import argparse
import time
from pathlib import Path

import numpy as np
from tensorflow import keras

from photonic_utils import ensure_parent, load_mnist_for_keras, minmax01, read_numeric_csv, set_first_conv_kernel


def main():
    parser = argparse.ArgumentParser(description="Brute-force sliding-window search over the spectral library.")
    parser.add_argument("--weights", default="data/weight.csv", help="Candidate spectral library CSV.")
    parser.add_argument("--model", default="models/mnist.h5", help="Trained Keras model.")
    parser.add_argument("--output", default="results/search/best_P_brute.csv")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--lambda-power", type=float, default=0.01)
    args = parser.parse_args()

    candidates = read_numeric_csv(args.weights)
    model = keras.models.load_model(args.model)
    (_, _), (x_test, y_test) = load_mnist_for_keras()

    best_reward = -np.inf
    best_acc = 0.0
    best_power = 0.0
    best_vector = None
    calls = 0
    windows = 0
    start = time.time()

    print("Starting brute-force search...")
    for row_idx, row in enumerate(candidates):
        for pos in range(row.shape[0] - args.window + 1):
            windows += 1
            vector = minmax01(np.abs(row[pos : pos + args.window]))
            set_first_conv_kernel(model, vector, output_channel=None, normalize=False)
            _, acc = model.evaluate(x_test, y_test, verbose=0)
            calls += 1
            power = float(vector.sum())
            reward = float(acc - args.lambda_power * power)

            if reward > best_reward:
                best_reward = reward
                best_acc = float(acc)
                best_power = power
                best_vector = vector.copy()
                print(
                    f"[New best] row={row_idx}, pos={pos}, "
                    f"acc={best_acc:.4f}, power={best_power:.3f}, reward={best_reward:.4f}"
                )

        if (row_idx + 1) % 10 == 0:
            print(f"[Progress] processed {row_idx + 1}/{len(candidates)} rows; windows={windows}")

    ensure_parent(args.output)
    np.savetxt(args.output, best_vector.reshape(1, -1), delimiter=",")
    print("Brute-force search completed.")
    print(f"Windows tested: {windows}")
    print(f"Model calls: {calls}")
    print(f"Elapsed: {time.time() - start:.1f} s")
    print(f"Best accuracy: {best_acc:.4f}")
    print(f"Best power: {best_power:.3f}")
    print(f"Best reward: {best_reward:.4f}")
    print(f"Saved best vector to {Path(args.output)}")


if __name__ == "__main__":
    main()
