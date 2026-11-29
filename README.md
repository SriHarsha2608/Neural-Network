# Neural Network From Scratch, With Proof of Correctness

Pure-NumPy 3-layer MLP (`784 -> 256 -> 128 -> 10`) trained on Fashion-MNIST without autograd or deep-learning frameworks, paired with an analytical backpropagation derivation, central finite-difference gradient verification, SGD vs. Adam comparison, controlled hyperparameter ablations, and held-out test error analysis.

## Repository Structure

```text
Neural-Network/
├── nn.ipynb                     # Full implementation, checks, experiments, plots, and error analysis
├── report.pdf                   # 4-page project report
├── explanation.txt              # 5-minute written explanation of the project
├── requirements.txt             # Python package versions used for all notebook runs
├── README.md                    # Setup and reproduction instructions
├── .gitignore                   # Excludes local data/ and .venv/
└── images/
    ├── derivation_page_1.jpeg   # Handwritten proof p.1: Softmax & cross-entropy loss
    ├── derivation_page_2.jpeg   # Handwritten proof p.2: Softmax Jacobian cases
    ├── derivation_page_3.jpeg   # Handwritten proof p.3: Output gradient dZ = (P - Y)/N
    ├── derivation_page_4.jpeg   # Handwritten proof p.4: ReLU backward mask & dW index proof
    ├── derivation_page_5.jpeg   # Handwritten proof p.5: Index proofs for db, dA, and dZ
    ├── sgd_vs_adam.png          # Task 4: SGD vs. Adam loss and accuracy curves
    ├── experiments.png          # Task 5: 2x2 validation curves across controlled sweeps
    ├── confusion_matrix.png     # Task 6: 10x10 test confusion matrix
    ├── misclassifications.png   # Task 6: Top 10 highest-confidence test errors
    └── sigmoid_gradients.png    # Stretch: Deep sigmoid vanishing/exploding gradient plots
```

## Setup

1. **Create and activate a Python virtual environment** (tested with Python 3.14.10):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Download the Fashion-MNIST CSV files** from Kaggle ([zalando-research/fashionmnist](https://www.kaggle.com/datasets/zalando-research/fashionmnist)) **and place them under `data/`** (`data/` is git-ignored):
   - `data/fashion-mnist_train.csv` (`60000 x 785`)
   - `data/fashion-mnist_test.csv` (`10000 x 785`)

3. **Run the notebook**:
   Open `nn.ipynb` in Jupyter / VS Code using the `.venv` kernel and run all cells sequentially from top to bottom. A full run takes roughly 20-30 minutes on a laptop CPU (the hyperparameter sweeps dominate); wall-clock times reported in the notebook will vary between machines and runs.

## Reproducibility & Fixed Random Seeds

Every stochastic stage uses a fixed random seed of **`42`** (`seed=42`):
- Stratified train/validation split (`1,000` samples per class into validation -> `50,000` train / `10,000` val / `10,000` test).
- `NeuralNetwork` He/Xavier weight initialization via `np.random.default_rng(seed)`.
- Mini-batch shuffling inside `train(...)`.
- Synthetic input/label generation in `gradient_check(...)`.

## Key Results Summary

| Task | Check / Configuration | Metric / Outcome |
| :--- | :--- | :--- |
| Sanity Check | 1-batch (64 samples) overfit | Step 0 Loss `2.3785` (Acc `0.0469`) -> Step 150 Loss `0.0204` (Acc `1.0000`) |
| Task 1 Baseline | `SGD(lr=0.1)`, 20 epochs, `bs=64` | Best Val Acc: `0.8864` (Epoch 18) |
| Task 3 Grad Check | `(8, 6, 4, 3)`, `N=5`, `epsilon=1e-5` | Max Relative Error: `2.094e-10` (**PASS**) |
| Task 4 Optimizer | `Adam(lr=1e-3)`, 20 epochs, `bs=64` | Best Val Acc: `0.9008` (Epoch 15) |
| Task 5 Sweeps | 15 epochs, Adam, 1 variable at a time | Best: `lr=0.001, bs=64, 256-128, he` -> Val Acc `0.9008` |
| Task 6 Test Eval | Best Adam model on `10,000` test images | Test Loss: `0.3043` \| Test Acc: `0.9000` (`9000/10000`) |
| Stretch (Optional) | Deep sigmoid (`8` hidden layers) vs. ReLU | Sigmoid grad check `3.659e-09` (**PASS**); `std=0.05` (`1.32e-08`) & `Xavier` (`2.31e-05`) vanish, `std=8.0` (`4.98e+02`) explodes -> saturates (all `0.1000` Val Acc vs. ReLU He `0.8531`) |