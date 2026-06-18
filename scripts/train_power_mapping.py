import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch import nn


def main():
    parser = argparse.ArgumentParser(description="Train an MLP that maps pump settings to spectral powers.")
    parser.add_argument("--input", default="data/output.csv")
    parser.add_argument("--model-output", default="models/pump_to_spectrum.pt")
    parser.add_argument("--scaler-output", default="models/pump_to_spectrum_scaler.npz")
    parser.add_argument("--input-start", type=int, default=29)
    parser.add_argument("--input-stop", type=int, default=46)
    parser.add_argument("--output-start", type=int, default=0)
    parser.add_argument("--output-stop", type=int, default=28)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    data = pd.read_csv(args.input)
    inputs = data.iloc[:, args.input_start : args.input_stop].values.astype("float32")
    outputs = data.iloc[:, args.output_start : args.output_stop].values.astype("float32")

    scaler = MinMaxScaler()
    outputs = scaler.fit_transform(outputs).astype("float32")
    x_train, x_test, y_train, y_test = train_test_split(
        inputs, outputs, test_size=0.2, random_state=args.seed
    )

    model = nn.Sequential(
        nn.Linear(x_train.shape[1], 50),
        nn.ReLU(),
        nn.Linear(50, y_train.shape[1]),
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x_train_t = torch.tensor(x_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    x_test_t = torch.tensor(x_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    for epoch in range(args.epochs):
        optimizer.zero_grad()
        pred = model(x_train_t)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"Epoch {epoch}: train_loss={loss.item():.6f}")

    with torch.no_grad():
        test_loss = criterion(model(x_test_t), y_test_t).item()
    Path(args.model_output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.model_output)
    np.savez(args.scaler_output, min=scaler.data_min_, max=scaler.data_max_, scale=scaler.scale_)
    print(f"Test loss: {test_loss:.6f}")
    print(f"Saved model to {args.model_output}")


if __name__ == "__main__":
    main()
