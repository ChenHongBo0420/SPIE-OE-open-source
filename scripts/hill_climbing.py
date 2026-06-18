import argparse
import time

import numpy as np
from tensorflow import keras

from photonic_utils import ensure_parent, load_mnist_for_keras, minmax01, set_first_conv_kernel


class SimplePhotonicEnv:
    def __init__(self, model_path, length=28, window=5, lambda_power=0.01):
        self.length = length
        self.window = window
        self.lambda_power = lambda_power
        self.model = keras.models.load_model(model_path)
        (_, _), (self.x_test, self.y_test) = load_mnist_for_keras()

    def reward(self, vector):
        best_acc = 0.0
        for pos in range(self.length - self.window + 1):
            kernel = minmax01(np.abs(vector[pos : pos + self.window]))
            set_first_conv_kernel(self.model, kernel, output_channel=None, normalize=False)
            _, acc = self.model.evaluate(self.x_test, self.y_test, verbose=0)
            best_acc = max(best_acc, float(acc))
        total_power = float(np.sum(vector))
        return best_acc - self.lambda_power * total_power, best_acc, total_power


def main():
    parser = argparse.ArgumentParser(description="Hill-climbing search for a photonic convolution vector.")
    parser.add_argument("--model", default="models/mnist.h5")
    parser.add_argument("--output", default="results/search/best_P_hill.csv")
    parser.add_argument("--rewards-output", default="results/search/hill_rewards.csv")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--length", type=int, default=28)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--lambda-power", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    env = SimplePhotonicEnv(args.model, args.length, args.window, args.lambda_power)
    best_vector = rng.random(args.length)
    best_reward, best_acc, best_power = env.reward(best_vector)
    rewards = [best_reward]
    start = time.time()

    print(f"Initial acc={best_acc:.4f}, power={best_power:.3f}, reward={best_reward:.4f}")
    for iteration in range(1, args.iterations + 1):
        candidate = np.clip(best_vector + (rng.random(args.length) * 2 - 1) * args.step_size, 0, 1)
        reward, acc, power = env.reward(candidate)
        rewards.append(reward)

        if reward > best_reward:
            best_reward = reward
            best_acc = acc
            best_power = power
            best_vector = candidate.copy()
            print(
                f"[New best] iter={iteration}, acc={best_acc:.4f}, "
                f"power={best_power:.3f}, reward={best_reward:.4f}"
            )
        elif iteration % 200 == 0:
            print(f"[Progress] iter={iteration}/{args.iterations}, reward={reward:.4f}")

    ensure_parent(args.output)
    ensure_parent(args.rewards_output)
    np.savetxt(args.output, best_vector.reshape(1, -1), delimiter=",")
    np.savetxt(args.rewards_output, np.asarray(rewards), delimiter=",")
    print("Hill-climbing completed.")
    print(f"Elapsed: {time.time() - start:.1f} s")
    print(f"Best accuracy: {best_acc:.4f}")
    print(f"Best reward: {best_reward:.4f}")


if __name__ == "__main__":
    main()
