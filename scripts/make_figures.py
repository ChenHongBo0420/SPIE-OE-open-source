import argparse
import glob
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from photonic_utils import (
    affine_align,
    cosine_similarity,
    dbm_to_linear,
    gaussian_5x5,
    minmax01,
    read_numeric_csv,
    set_first_conv_kernel,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate paper-style figures from the spectral library.")
    parser.add_argument("--weights", default="data/weight.csv")
    parser.add_argument("--outputs", default="data/output.csv")
    parser.add_argument("--model", default="models/mnist.h5")
    parser.add_argument("--out-dir", default="results/figures")
    parser.add_argument("--topk", type=int, default=800)
    parser.add_argument("--eval-n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.8, 1.0, 1.2])
    parser.add_argument("--gain-grid", type=float, nargs="+", default=list(np.linspace(0.7, 1.3, 7)))
    parser.add_argument("--finetune", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--finetune-epochs", type=int, default=1)
    parser.add_argument("--finetune-frac", type=float, default=0.25)
    parser.add_argument("--proxy-only", action="store_true", help="Skip TensorFlow evaluation.")
    return parser.parse_args()


def imsave(matrix, title, filename, out_dir, vmin=None, vmax=None):
    plt.figure()
    image = plt.imshow(matrix, vmin=vmin, vmax=vmax)
    plt.colorbar(image, fraction=0.046)
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(out_dir / filename)
    plt.close()


def best_window_multi_sigma(dbm_row, sigmas):
    best = (1e9, None, None, None)
    for sigma in sigmas:
        target = gaussian_5x5(sigma)
        for window in range(4):
            segment = minmax01(dbm_to_linear(dbm_row[window : window + 25]))
            aligned, _, _ = affine_align(segment, target)
            error = 1.0 - cosine_similarity(aligned, target)
            if error < best[0]:
                best = (error, window, aligned, sigma)
    return best


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = read_numeric_csv(args.weights)
    outputs = read_numeric_csv(args.outputs)
    if outputs.shape[0] > 1 and (outputs[0] == np.arange(outputs.shape[1])).sum() >= outputs.shape[1] // 2:
        outputs = outputs[1:]

    n = min(len(weights), len(outputs))
    spectra = weights[:n, :28]
    pump_bits = (
        (outputs[:n, 29:47] > 0.5).astype(int)
        if outputs.shape[1] >= 47
        else (outputs[:n, 29:] > 0.5).astype(int)
    )
    pump_count = pump_bits.sum(axis=1)
    print(f"[data] candidates={n}, pump_bits_cols={pump_bits.shape[1]}")

    errors = np.zeros(n)
    windows = np.zeros(n, dtype=int)
    matched = np.zeros((n, 25))
    sigma_best = np.zeros(n)
    start = time.time()
    for i in range(n):
        error, window, aligned, sigma = best_window_multi_sigma(spectra[i], args.sigmas)
        errors[i] = error
        windows[i] = window
        matched[i] = aligned
        sigma_best[i] = sigma
    print(f"[match] done in {time.time() - start:.2f} s")

    use_tf = not args.proxy_only
    scores = None
    flat_acc = None
    digital_acc = None

    if use_tf:
        try:
            from tensorflow import keras
        except Exception as exc:
            print(f"[warn] TensorFlow unavailable; using proxy scores. {exc}")
            use_tf = False

    if use_tf:
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        x_train = (x_train.astype("float32") / 255.0)[..., None]
        x_test = (x_test.astype("float32") / 255.0)[..., None]
        y_train = keras.utils.to_categorical(y_train, 10)
        y_test = keras.utils.to_categorical(y_test, 10)
        perm = rng.permutation(len(x_test))
        x_eval = x_test[perm][: args.eval_n]
        y_eval = y_test[perm][: args.eval_n]

        model = keras.models.load_model(args.model, compile=False)
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy")
        logits = model(x_eval, training=False).numpy()
        digital_acc = float((logits.argmax(1) == y_eval.argmax(1)).mean())

        def acc_with_kernel_best_channel(vector25):
            layer = next(layer for layer in model.layers if "conv" in layer.name.lower())
            original_weights = layer.get_weights()
            best = (0.0, 0, 1.0)
            for channel in range(original_weights[0].shape[3]):
                for gain in args.gain_grid:
                    set_first_conv_kernel(
                        model, vector25, output_channel=channel, gain=gain, normalize=True
                    )
                    logits = model(x_eval, training=False).numpy()
                    acc = float((logits.argmax(1) == y_eval.argmax(1)).mean())
                    if acc > best[0]:
                        best = (acc, channel, gain)
            layer.set_weights(original_weights)
            return best

        flat_acc, flat_channel, flat_gain = acc_with_kernel_best_channel(np.ones(25))
        order = np.argsort(errors)
        eval_indices = order[: min(args.topk, n)]
        scores = np.full(n, np.nan, dtype=float)
        meta = {}
        for rank, idx in enumerate(eval_indices, 1):
            acc, channel, gain = acc_with_kernel_best_channel(matched[idx])
            scores[idx] = acc
            meta[idx] = (channel, gain)
            if rank % max(1, len(eval_indices) // 10) == 0:
                print(f"[eval] {rank}/{len(eval_indices)}")

        best_idx = int(np.nanargmax(scores))
        best_channel, best_gain = meta.get(best_idx, (0, 1.0))

        if args.finetune:
            count = int(len(x_train) * args.finetune_frac)
            ft_idx = rng.permutation(len(x_train))[:count]
            for layer in model.layers:
                layer.trainable = "dense" in layer.__class__.__name__.lower()
            model.compile(optimizer=keras.optimizers.Adam(5e-4), loss="categorical_crossentropy")

            set_first_conv_kernel(model, np.ones(25), output_channel=flat_channel, gain=flat_gain, normalize=True)
            model.fit(x_train[ft_idx], y_train[ft_idx], batch_size=256, epochs=args.finetune_epochs, verbose=0)
            logits = model(x_eval, training=False).numpy()
            flat_acc = float((logits.argmax(1) == y_eval.argmax(1)).mean())

            set_first_conv_kernel(model, matched[best_idx], output_channel=best_channel, gain=best_gain, normalize=True)
            model.fit(x_train[ft_idx], y_train[ft_idx], batch_size=256, epochs=args.finetune_epochs, verbose=0)
            logits = model(x_eval, training=False).numpy()
            scores[best_idx] = float((logits.argmax(1) == y_eval.argmax(1)).mean())

    if not use_tf:
        scores = 1.0 - errors
        flat_acc = cosine_similarity(np.ones(25), gaussian_5x5(1.0))

    if use_tf:
        best_idx = int(np.nanargmax(scores))
        values = [digital_acc * 100.0, flat_acc * 100.0, scores[best_idx] * 100.0]
        labels = ["Digital", "Flat-comb", "Opt-comb"]
        ylabel = "Accuracy (%)"
    else:
        best_idx = int(np.argmax(scores))
        values = [flat_acc * 100.0, scores[best_idx] * 100.0]
        labels = ["Flat score", "Best score"]
        ylabel = "Shape score (x100)"

    plt.figure()
    x = np.arange(len(labels))
    plt.bar(x, values)
    for xi, value in zip(x, values):
        plt.text(xi, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    plt.ylabel(ylabel)
    plt.xticks(x, labels)
    plt.tight_layout()
    plt.savefig(out_dir / "acc_bar_opt_plug.pdf")
    plt.close()

    target = gaussian_5x5(sigma_best[best_idx]).reshape(5, 5)
    match = matched[best_idx].reshape(5, 5)
    residual = match - target
    vmin = min(target.min(), match.min())
    vmax = max(target.max(), match.max())
    imsave(target, f"Target (sigma={sigma_best[best_idx]:.2f})", "kernel_target_heat_opt_plug.pdf", out_dir, vmin, vmax)
    imsave(match, "Matched kernel", "kernel_matched_heat.pdf", out_dir, vmin, vmax)
    rmax = float(np.max(np.abs(residual)))
    imsave(residual, "Residual", "kernel_residual_heat_opt_plug.pdf", out_dir, -rmax, rmax)

    top_indices = np.argsort(errors)[: min(50, n)]
    residual_rmse = [
        np.sqrt(np.mean((matched[i] - gaussian_5x5(sigma_best[i])) ** 2)) for i in top_indices
    ]
    plt.figure()
    plt.hist(residual_rmse, bins=15)
    plt.xlabel("Residual RMSE")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "residual_hist_opt_plug.pdf")
    plt.close()

    shape_score = 1.0 - errors
    plt.figure()
    plt.scatter(pump_count + rng.normal(0, 0.03, size=len(pump_count)), errors, s=10, alpha=0.6)
    plt.xlabel("Number of active pumps")
    plt.ylabel("Shape error 1-cosine")
    plt.tight_layout()
    plt.savefig(out_dir / "pareto_all_scatter_opt_plug.pdf")
    plt.close()

    envelope = pd.DataFrame({"pump_count": pump_count, "error": errors}).groupby("pump_count")["error"].min()
    plt.figure()
    plt.plot(envelope.index, envelope.values, linewidth=2)
    plt.xlabel("Number of active pumps")
    plt.ylabel("Minimum shape error")
    plt.tight_layout()
    plt.savefig(out_dir / "pareto_bucket_envelope_opt_plug.pdf")
    plt.close()

    k = int(min(1000, n))
    trials = 64
    best_so_far = np.zeros((trials, k))
    for trial in range(trials):
        values_trial = shape_score[rng.permutation(n)][:k]
        best_so_far[trial] = np.maximum.accumulate(values_trial)
    median = np.median(best_so_far, axis=0)
    q25 = np.quantile(best_so_far, 0.25, axis=0)
    q75 = np.quantile(best_so_far, 0.75, axis=0)
    x_axis = np.arange(1, k + 1)
    plt.figure()
    plt.plot(x_axis, median, linewidth=1.5, label="Random search median")
    plt.fill_between(x_axis, q25, q75, alpha=0.25, label="IQR")
    plt.xlabel("Evaluations")
    plt.ylabel("Best-so-far shape score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "search_random_baseline_opt_plug.pdf")
    plt.close()

    reward_files = sorted(glob.glob("results/search/RL.csv")) or sorted(glob.glob("results/search/bayes_rewards*.csv"))
    if reward_files:
        plt.figure()
        for file_name in reward_files:
            rewards = pd.read_csv(file_name, header=None).apply(pd.to_numeric, errors="coerce").to_numpy().ravel()
            plt.plot(np.arange(len(rewards)), rewards, linewidth=1.0)
        plt.xlabel("Iteration")
        plt.ylabel("Reward")
        plt.tight_layout()
        plt.savefig(out_dir / "search_bayes_curves_opt_plug.pdf")
        plt.close()

    if use_tf:
        summary = pd.DataFrame(
            {
                "Metric": [
                    "Digital Acc (subset, %)",
                    "Flat-comb Acc (subset, %)",
                    "Opt-comb Acc (subset, %)",
                    "Opt-Flat (pp)",
                    "Digital-Opt (pp)",
                ],
                "Value": [
                    digital_acc * 100.0,
                    flat_acc * 100.0,
                    scores[best_idx] * 100.0,
                    scores[best_idx] * 100.0 - flat_acc * 100.0,
                    digital_acc * 100.0 - scores[best_idx] * 100.0,
                ],
            }
        )
    else:
        summary = pd.DataFrame(
            {
                "Metric": ["Flat Score", "Best Score", "Best-Flat"],
                "Value": [flat_acc, float(shape_score.max()), float(shape_score.max() - flat_acc)],
            }
        )
    summary.to_csv(out_dir / "summary_numbers_opt_plug.csv", index=False)
    pd.DataFrame(
        {
            "index": np.arange(n),
            "pump_count": pump_count,
            "shape_error": errors,
            "score": scores,
            "window": windows,
            "sigma_best": sigma_best,
        }
    ).to_csv(out_dir / "per_candidate_eval_opt_plug.csv", index=False)
    print(f"[done] figures -> {out_dir}")


if __name__ == "__main__":
    main()
