# Colab GPU check: autoencoder, CPU vs GPU

Source: [`notebooks/colab_ae_gpu.ipynb`](../notebooks/colab_ae_gpu.ipynb), run once on
Google Colab, 2026-12-17. Screenshots of the outputs: `figures/colab/01-04_*.png`.
Numbers copied from the notebook output (AUC rounded to 3 decimals).

- Environment: torch 2.14.1+cu130, GPU: Tesla T4.

| run | CPU | GPU | speed-up | CPU AUC | GPU AUC |
|---|---|---|---|---|---|
| synthetic n = 1000, d = 500, independent, strength 10 (50 epochs, batch 64) | 4.6 s | 3.0 s | 1.53x | 0.869 | 0.875 |
| synthetic n = 20,000, d = 500, independent, strength 10 (10 epochs, batch 512) | 2.2 s | 1.0 s | 2.26x | 0.973 | 0.973 |
| optdigits (5216 x 62), GPU only | | | | | 0.398 (p@m 0.007) |

- CPU-GPU score correlation on the n = 1000 run: 0.9987.
- The optdigits GPU result matches the CPU run in `results/real_data.csv` (AUC 0.397, p@m 0.007): the autoencoder inverts there on either device.
- One run each, so the timings are rough. GPU times exclude a warm-up call.
