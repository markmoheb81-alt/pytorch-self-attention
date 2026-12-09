# pytorch-self-attention

Self-attention and a simplified Transformer block in PyTorch. IEEE Student Branch, Task 2, Part 2.

Everything is in one notebook, `self_attention.ipynb`. It runs on CPU, uses only free open-source libraries (`torch`, `numpy`, `matplotlib`) and calls no external APIs. No datasets are downloaded.

## What the notebook does
1. Builds sample token embeddings and adds sinusoidal positional encodings.
2. Implements `SelfAttention(nn.Module)` with `nn.Linear` Q/K/V projections and scaled dot-product attention (`softmax(QK^T / sqrt(d_k)) V`) with an optional causal mask.
3. Prints tensor shapes at every stage (input, Q/K/V, scores, attention weights, output) and asserts them.
4. Plots attention heatmaps with and without the causal mask.
5. Extends to multi-head attention and a Transformer block (residual + LayerNorm + feed-forward network).
6. Runs a forward pass and plots a heatmap for every head, with and without the mask.
7. Explains the roles of Q, K, V and why dividing by `sqrt(d_k)` keeps softmax stable, with a small numerical demo.

## Run it
```bash
python -m venv venv && source venv/bin/activate
pip install torch numpy matplotlib jupyter
jupyter notebook self_attention.ipynb
```
The saved notebook already contains outputs from a full run. Weights are random and untrained, so the heatmaps show the mechanics, not learned language patterns. Seeds are fixed for reproducibility.

## License
MIT
