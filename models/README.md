# Models

This folder preserves small Keras checkpoints from the cleaned experiment release.

- `mnist.h5`: default non-negative LeNet-5 checkpoint used by search and figure scripts.
- `mnist_lenet.h5`: additional LeNet checkpoint preserved from the original experiment folder.

Regenerate the default checkpoint with:

```bash
python scripts/train_nonnegative_lenet.py --output models/mnist.h5
```
