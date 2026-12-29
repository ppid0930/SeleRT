<div align="center">

# SeleRT

### Selective Retrieval of LLM Representations for Long-term Time Series Forecasting

[Hyunwook Jeong](https://ppid0930.github.io), Youngwan Jo, Minwoo Hong, and Sanghyun Park<sup>†</sup>

[Data Engineering Lab](https://delab.yonsei.ac.kr/), Yonsei University

[![CIKM 2026](https://img.shields.io/badge/CIKM-2026-0b5688)](https://doi.org/10.1145/3799682.3840720)
[![Paper](https://img.shields.io/badge/Paper-ACM_Digital_Library-0b5688)](https://doi.org/10.1145/3799682.3840720)

[Overview](#overview) · [Installation](#installation) · [Datasets](#datasets) · [Training](#training) · [Citation](#citation)

<sub>† Corresponding author</sub>

</div>

Official PyTorch implementation of **[SeleRT: Selective Retrieval of LLM Representations for Long-term Time Series Forecasting](https://doi.org/10.1145/3799682.3840720)** (CIKM 2026).

## Overview

<p align="center">
  <img src="assets/framework.png" alt="Overview of the SeleRT framework: a text branch with Statistics-Aware Dynamic Layer Fusion, a time series branch, and Patch-wise Learnable Query Retrieval" width="100%">
</p>

SeleRT uses time-series statistics to decide which layers of a frozen GPT-2 to draw from. Each temporal patch then retrieves information from the resulting token representations through a learned query.

- **Statistics-Aware Dynamic Layer Fusion (SADLF)** computes a distribution over layers for each input series and applies LayerNorm to the weighted sum of hidden states.
- **Patch-Wise Learnable Query Retrieval (PLQR)** pairs each query with its corresponding patch using block-masked attention. The queries attend to the fused text features and then exchange information across patches.

## Repository structure

```text
SeleRT/
├── models/SeleRT.py        # SeleRT model, including SADLF and PLQR
├── layers/                 # Patch embedding and normalization
├── tests/test_selert.py    # Unit tests
├── data.py                 # Dataset loading and splits
├── presets.json            # 21 training presets
├── train.py                # Training and evaluation
└── requirements.txt
```

## Installation

Use Python 3.11 and install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

The first run downloads [GPT-2](https://huggingface.co/openai-community/gpt2) unless the weights and tokenizer are already cached.

## Datasets

Place the CSV for your dataset under `dataset/` or pass a different directory with `--root`. Each file should contain a `date` column in chronological order and one numeric column per series.

The [21 training presets](presets.json) cover seven datasets. Each preset name combines a dataset and a forecast horizon, for example `ETTh2-96`.

| Dataset | CSV path under the data directory | Forecast horizons | Default training fraction |
|---|---|---|---|
| ETTh1 | `ETT-large/ETTh1.csv` | 96, 192, 336, 720 | 100% |
| ETTh2 | `ETT-large/ETTh2.csv` | 96, 192, 336, 720 | 10% |
| ETTm1 | `ETT-small/ETTm1.csv` | 96, 192, 336, 720 | 10% |
| ETTm2 | `ETT-small/ETTm2.csv` | 96, 192, 336, 720 | 10% |
| ECL | `electricity/electricity.csv` | 720 | 10% |
| Weather | `weather/weather.csv` | 720 | 10% |
| Exchange | `exchange_rate/exchange_rate.csv` | 96, 192, 336 | 10% |

## Training

To check your installation, run one training step and one validation batch on ETTh2.

```bash
python train.py ETTh2-96 --root dataset --batch-size 2 --smoke
```

To train a model, choose a preset and set the training fraction with `--percent`. Use `--amp` for mixed precision on CUDA.

```bash
# Full-shot forecasting
python train.py ETTh1-96 --root dataset --percent 100 --seed 2026

# Few-shot forecasting
python train.py ETTh2-96 --root dataset --percent 10 --seed 2026
```

Each run saves its configuration, validation history, best checkpoint, and final test metrics in `runs/`. The training script selects the checkpoint with the lowest validation MSE and reports test MSE and MAE.

### Experiment settings

- The input length is 96, the patch length is 16, and the stride is 8.
- The loss combines forecast MSE and a consistency term. The consistency term averages squared differences over all elements of the query and detached patch tensors. Set its weight with `--reg-weight`.
- The scaler uses the full training split for both training fractions. Few-shot training uses the first portion of the training timeline.
- Keep the evaluation batch size and ordering fixed across runs. Cross-attention includes padded prompt positions, so batch composition can affect predictions.
- For checkpoints trained with the earlier timestamp format, use `--legacy-prompts`.

Run `python train.py --help` to see all options. The unit tests run offline with `python -m unittest discover -s tests -v`.

## Citation

```bibtex
@inproceedings{jeong2026selert,
  title = {{SeleRT}: Selective Retrieval of {LLM} Representations for Long-term Time Series Forecasting},
  author = {Jeong, Hyunwook and Jo, Youngwan and Hong, Minwoo and Park, Sanghyun},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  year = {2026},
  doi = {10.1145/3799682.3840720}
}
```

## Acknowledgments

Our implementation builds on [BALM-TSF](https://github.com/ShiqiaoZhou/BALM-TSF). We thank the authors for sharing their code.
