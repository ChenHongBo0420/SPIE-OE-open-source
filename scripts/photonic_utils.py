from pathlib import Path

import numpy as np
import pandas as pd


def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def read_numeric_csv(path):
    return pd.read_csv(path, header=None).apply(pd.to_numeric, errors="coerce").to_numpy()


def dbm_to_linear(dbm):
    return 10 ** ((np.asarray(dbm, dtype=float) - 30.0) / 10.0)


def minmax01(values):
    values = np.asarray(values, dtype=float)
    vmin = np.nanmin(values)
    vmax = np.nanmax(values)
    if vmax > vmin:
        return (values - vmin) / (vmax - vmin)
    return np.zeros_like(values, dtype=float)


def cosine_similarity(a, b, eps=1e-12):
    a = np.ravel(np.asarray(a, dtype=float))
    b = np.ravel(np.asarray(b, dtype=float))
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if an <= eps or bn <= eps:
        return 0.0
    return float((a @ b) / (an * bn))


def affine_align(x, target):
    x = np.asarray(x, dtype=float)
    target = np.asarray(target, dtype=float)
    xm = x.mean()
    tm = target.mean()
    xv = np.var(x)
    if xv <= 1e-12:
        alpha = 0.0
        beta = tm
    else:
        alpha = ((x - xm) * (target - tm)).sum() / (len(x) * xv)
        alpha = max(alpha, 0.0)
        beta = tm - alpha * xm
    return alpha * x + beta, alpha, beta


def gaussian_5x5(sigma=1.0):
    axis = np.arange(-2, 3)
    x, y = np.meshgrid(axis, axis, indexing="xy")
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return minmax01(kernel).reshape(-1)


def first_conv2d_layer(model):
    for layer in model.layers:
        name = layer.__class__.__name__.lower()
        if "conv2d" in name or "conv" in layer.name.lower():
            return layer
    raise RuntimeError("No convolutional layer was found in the model.")


def vector_to_kernel(vector, kernel_shape):
    vector = np.asarray(vector, dtype=float)
    kh, kw = kernel_shape
    if vector.size == kh * kw:
        return vector.reshape(kh, kw)
    if vector.size == kw:
        return np.tile(vector.reshape(1, kw), (kh, 1))
    if vector.size == kh:
        return np.tile(vector.reshape(kh, 1), (1, kw))
    raise ValueError(f"Cannot map vector of length {vector.size} to kernel {kh}x{kw}.")


def set_first_conv_kernel(model, vector, output_channel=None, gain=1.0, normalize=False):
    layer = first_conv2d_layer(model)
    weights, bias = layer.get_weights()
    kernel = vector_to_kernel(vector, weights.shape[:2])
    kernel = np.maximum(kernel * gain, 0.0)
    if normalize:
        kernel = kernel / (kernel.max() + 1e-12)

    channels = range(weights.shape[3]) if output_channel is None else [output_channel]
    for out_ch in channels:
        for in_ch in range(weights.shape[2]):
            weights[:, :, in_ch, out_ch] = kernel
    layer.set_weights([weights, bias])


def load_mnist_for_keras():
    from tensorflow import keras

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32") / 255.0)[..., None]
    x_test = (x_test.astype("float32") / 255.0)[..., None]
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)
    return (x_train, y_train), (x_test, y_test)
