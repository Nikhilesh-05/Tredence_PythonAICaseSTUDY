# Self-Pruning Neural Network — Short Report

## Why L1 on the sigmoid gates encourages sparsity

Each connection’s effective weight is \(W \odot \sigma(g)\), with gates in \((0,1)\). The sparsity term is \(\sum_i \sigma(g_i)\), which is the **L1 norm of the gate vector** because the gates are non-negative.

Minimizing an L1 penalty is a convex relaxation of counting nonzeros: it adds a constant marginal cost for every gate that stays “on,” instead of only caring about classification error. Under joint minimization with cross-entropy, many coordinates are driven toward **\(\sigma(g)\approx 0\)** (large negative \(g\)) so their contribution to both the penalty and the forward pass vanishes. That frees the optimizer to keep a smaller subset of gates near **\(\sigma(g)\approx 1\)** for accuracy-critical connections. Because \(\sigma\) saturates, solutions often show a **mass near 0** and a **separate cluster near 1**, which matches the intended “pruned vs active” picture.

**Implementation note:** `gate_scores` must **not** be initialized all equal; a symmetric L1 sum pushes every gate identically if all scores start the same. Small random `gate_scores` break symmetry so individual gates can diverge toward 0 or 1.

## Results (CIFAR-10, `PrunableMLP` 3072→256→128→10, Adam `lr=1e-3`, batch 128, 22 epochs, seed 42)

Sparsity level = percentage of weights with \(\sigma(\texttt{gate\_scores}) < 10^{-2}\).

| Lambda (λ) | Test accuracy (%) | Sparsity level (%) |
|-------------:|------------------:|-------------------:|
| 0.02 | 42.90 | 99.92 |
| 0.08 | 32.54 | 99.99 |
| 0.28 | 30.07 | 100.00 |

**Trade-off:** Larger λ penalizes active gates more strongly, so the optimizer suppresses more connections earlier in training. In this setup, by epoch 22 almost all gates have fallen below the \(10^{-2}\) threshold for every λ shown, so **reported sparsity is near 100% for all three**; the main visible difference is **test accuracy**, which drops as λ increases (aggressive regularization hurts generalization on this shallow MLP).

At **epoch 19** (before the last sharp drop where nearly every gate crosses the threshold), all three runs sit near **~36% sparsity**, while test accuracy already separates (≈43.8% vs 35.5% vs 34.4% for λ = 0.02, 0.08, 0.28), showing that higher λ stresses the model harder even when the binary “below threshold” count is similar.

## Gate distribution (best model by test accuracy)

Best run: **λ = 0.02** (highest accuracy in the table). Histogram of final gate values:

![Gate distribution](artifacts/gate_distribution_best.png)

You should see a **large mass near 0** (pruned) and a smaller **tail toward 1** (still-active connections), consistent with the discussion above.

## How to reproduce

```bash
py -3.12 -m pip install -r requirements.txt
py -3.12 self_pruning_cifar10.py
```

If `torchvision` is available, CIFAR-10 is loaded through `torchvision.datasets`; otherwise the script downloads the same official archive and loads it with pure PyTorch. Metrics and this table are also written to `artifacts/results.json`.
