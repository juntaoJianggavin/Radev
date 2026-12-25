<p align="center">
  <img src="assets/radev_title.png" alt="Radev: Decision-Native Multimodal Clinical Modeling via Anatomical Grounding and Confidence Calibration" width="720">
</p>

<p align="center">
    <a href="https://arxiv.org/abs/2611.32993"><img src='https://img.shields.io/badge/arXiv-PDF-red?style=flat&logo=arXiv&logoColor=red' alt='arXiv PDF'></a>
    <a href="https://huggingface.co/datasets/Gavinnnnnnnn/CT-Verdict"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Hugging%20Face&message=Dataset&color=yellow" alt='HF Dataset'></a>
    <a href="https://huggingface.co/Gavinnnnnnnn/Radev-0.8B"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Hugging%20Face&message=Radev-0.8B&color=yellow" alt='HF Radev-0.8B'></a>
    <a href="https://huggingface.co/Gavinnnnnnnn/Radev-2B"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Hugging%20Face&message=Radev-2B&color=yellow" alt='HF Radev-2B'></a>
    <a href="https://huggingface.co/Gavinnnnnnnn/Radev-4B"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Hugging%20Face&message=Radev-4B&color=yellow" alt='HF Radev-4B'></a>
    <a href="https://juntaojianggavin.github.io/projects/Radev"><img src='https://img.shields.io/badge/Radev-Website-green?style=flat&logo=googlechrome&logoColor=green' alt='Radev Website'></a>
</p>

<p align="center">
  Juntao Jiang<sup>*1,2</sup> ·
  Wenqi Zhong<sup>*2,3,1</sup> ·
  <a href="https://gyguo.github.io/">Guangyu Guo</a><sup>*2,3,1</sup> ·
  Dexia Chen<sup>2</sup> ·
  Yilong Hu<sup>2</sup> ·
  <a href="https://scholar.google.com/citations?user=5kJ22ZMAAAAJ">Yunhao Bai</a><sup>2,4</sup><br>
  <a href="https://scholar.google.com/citations?user=yoY2un8AAAAJ">Zhenyu Yi</a><sup>2,5</sup> ·
  <a href="https://scholar.google.com/citations?user=qirP1UIAAAAJ">Jianwei Xu</a><sup>2,3,1</sup> ·
  <a href="https://cwmok.github.io/">Tony C. W. MOK</a><sup>2</sup> ·
  Muxuan Gao<sup>1</sup> ·
  <a href="https://fabiozhang0722.github.io/">Ling Zhang</a><sup>2</sup> ·
  <a href="https://april.zju.edu.cn/team/dr-yong-liu/">Yong Liu</a><sup>1</sup><br>
  <a href="https://zhangzjn.github.io/">Jiangning Zhang</a><sup>†1</sup> ·
  <a href="https://ericzw.github.io/">Zhongwei Qiu</a><sup>†2,3,1</sup>
</p>

<p align="center">
  <sup>1</sup>Zhejiang University ·
  <sup>2</sup>DAMO Academy, Alibaba Group ·
  <sup>3</sup>Hupan Lab ·
  <sup>4</sup>East China Normal University ·
  <sup>5</sup>Shanghai Jiao Tong University
</p>

<p align="center"><sub><sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author</sub></p>

Radev is a decision-native multimodal model for 3D abdominal CT interpretation. It reads a
whole CT volume together with a clinical question and a small candidate set, and emits a
**calibrated probability distribution over the candidates in a single forward pass**, without
autoregressive decoding or free-text generation. Anatomical grounding tells the model where to
look, and counterfactual-calibrated training tells it how sure to be. We evaluate Radev on
**CT-Verdict**, a benchmark of single-token verdicts (binary finding presence, multiple choice,
and ordinal severity) with an IID cohort and a prediction-only OOD cohort.

This repository provides the published model checkpoints, the three-stage training pipeline, and the
evaluation and calibration code for CT-Verdict (IID + OOD).

## Updates

- **[2026-12-21]** Leaderboards refreshed to paper Tables 1–2 (Radev-4B and six new baselines added); OOD test size corrected to 2,055; Radev-0.8B/2B/4B checkpoints released on Hugging Face.
- **[2026-11-24]** The CT-Verdict benchmark and the training and evaluation code are released.
- **[2026-11-24]** Radev-0.8B and Radev-2B checkpoints are announced.

## Framework

![Radev framework](assets/framework.png)
*Framework of Radev (paper Fig. 2). (a) Organ-grounded 3D encoder and query-conditioned 2D
evidence fusion feed a single-pass candidate scoring head. (b) Three-stage training
curriculum: alignment, verdict fine-tuning, counterfactual-calibrated training (CCT).
(c) CCT ablates target vs. control organ evidence: confidence must drop only when removing
the target organ breaks the verdict.*

## Highlights

- **Decision-native readout.** Restricted softmax over single-token candidates; one forward
  pass yields the full answer distribution (probabilities, not just an argmax).
- **Anatomical grounding.** A frozen 3D encoder pools per-organ features into an evidence
  ledger; each question binds to its target organs and their 2D evidence slices.
- **Confidence calibration.** Counterfactual-calibrated training (CCT) ablates the bound
  evidence and penalizes overconfidence when the answer should not change.
- **CT-Verdict benchmark.** 223,286 training questions and 56,825 IID test questions
  (binary findings, multiple choice, ordinal severity), plus 2,055 OOD questions on external
  volumes (prediction-only).

## Results

Paper Tables 1–2. Acc is per-question exact-match accuracy; mBAcc/mAUC are macro means over
finding diseases; Score MAE/KRPS/QWK are over the 0-based level index (the published
symbols `1`–`5` map to `0`–`4`). **Bold** = best in column, <u>underline</u> = runner-up.

### CT-Verdict-IID: binary findings (Noul)

| Model | Acc↑ | mBAcc↑ | mAUC↑ | ECE↓ | Brier↓ |
|---|---|---|---|---|---|
| LLaVA-Med-7B | 39.94 | 50.61 | 61.31 | 0.35 | 0.71 |
| RadFM | 58.88 | 50.03 | 51.72 | 0.11 | 0.47 |
| CT-Chat | 41.92 | 50.09 | 52.07 | 0.34 | 0.71 |
| M3D-Phi3-4B | 47.48 | 54.55 | 57.85 | 0.50 | 1.01 |
| M3D-Llama2-7B | 52.31 | 50.45 | 52.27 | 0.18 | 0.61 |
| Merlin | 66.56 | 56.06 | 79.70 | 0.16 | 0.43 |
| HealthGPT-M3 | 43.14 | 49.79 | 55.40 | 0.32 | 0.71 |
| Med3DVLM | 63.13 | 50.44 | 54.94 | 0.28 | 0.65 |
| Lingshu-7B | 47.08 | 53.12 | 63.56 | 0.19 | 0.57 |
| InternVL3.5-8B | 43.94 | 53.67 | 72.44 | 0.24 | 0.57 |
| Hulu-med-4B | 50.71 | 57.72 | 74.71 | 0.13 | 0.47 |
| Hulu-med-7B | 64.67 | 61.73 | 78.71 | 0.07 | 0.41 |
| MedGemma-1.5-4B | 40.26 | 50.00 | 67.52 | 0.57 | 1.12 |
| MedGemma-2-E4B | 54.60 | 51.90 | 64.24 | 0.21 | 0.58 |
| Qwen3.5-4B | 53.16 | 58.44 | 75.02 | 0.15 | 0.51 |
| Qwen3.5-9B | 57.90 | 63.08 | 76.58 | 0.09 | 0.44 |
| OmniCT-3B | 44.79 | 52.28 | 56.73 | 0.16 | 0.54 |
| OmniCT-7B | 44.86 | 51.86 | 53.20 | 0.18 | 0.56 |
| HealthGPT-Pro-4B | 70.96 | 65.90 | 76.68 | 0.10 | 0.41 |
| HealthGPT-Pro-8B | 62.03 | 68.04 | 77.31 | 0.02 | 0.45 |
| ClinFusion-8B | 65.66 | 56.58 | 64.68 | 0.08 | 0.44 |
| GPT-5.4 | 70.23 | 69.24 | – | – | – |
| LingSante-3.1-air-VL | 74.69 | 70.92 | 80.94 | 0.16 | 0.40 |
| Sage-Med-Preview | 64.14 | 57.57 | 74.91 | 0.16 | 0.48 |
| OmniMed-Jev | 59.68 | 50.55 | 50.66 | 0.39 | 0.78 |
| Intern-Decision-2B | 56.81 | 60.04 | 70.13 | 0.02 | 0.49 |
| Intern-Decision-4B | 64.57 | 60.42 | 72.04 | 0.03 | 0.43 |
| Jev-1.14 | 71.39 | 65.14 | 79.31 | 0.04 | 0.37 |
| GPT-6 Luna Decision | 74.62 | 67.53 | 78.45 | 0.21 | 0.45 |
| **Radev-0.8B (ours)** | 90.17 | 72.01 | 87.28 | **0.01** | 0.14 |
| **Radev-2B (ours)** | <u>90.35</u> | <u>73.51</u> | **88.33** | <u>0.01</u> | <u>0.14</u> |
| **Radev-4B (ours)** | **90.62** | **75.39** | <u>88.06</u> | 0.01 | **0.14** |

### CT-Verdict-IID: multiple choice (Choice)

| Model | Acc↑ | mBAcc↑ | mAUC↑ | ECE↓ | Brier↓ |
|---|---|---|---|---|---|
| LLaVA-Med-7B | 19.69 | 49.82 | 50.15 | 0.42 | 1.05 |
| RadFM | 39.36 | 49.92 | 50.42 | 0.25 | 0.89 |
| CT-Chat | 22.30 | 50.21 | 52.22 | 0.41 | 1.11 |
| M3D-Phi3-4B | 9.71 | 50.01 | 50.95 | 0.85 | 1.72 |
| M3D-Llama2-7B | 8.72 | 50.01 | 50.39 | 0.81 | 1.67 |
| Merlin | 38.22 | 50.56 | 61.49 | 0.14 | 0.77 |
| HealthGPT-M3 | 23.12 | 50.19 | 52.93 | 0.25 | 0.89 |
| Med3DVLM | 28.74 | 50.89 | 52.75 | 0.52 | 1.21 |
| Lingshu-7B | 20.79 | 52.34 | 58.33 | 0.27 | 0.93 |
| InternVL3.5-8B | 20.23 | 49.34 | 49.62 | 0.48 | 1.16 |
| Hulu-med-4B | 30.31 | 52.86 | 64.08 | 0.27 | 0.94 |
| Hulu-med-7B | 29.00 | 56.00 | 67.44 | 0.17 | 0.83 |
| MedGemma-1.5-4B | 38.70 | 50.51 | 55.07 | 0.35 | 0.93 |
| MedGemma-2-E4B | 24.46 | 50.42 | 53.70 | 0.46 | 1.08 |
| Qwen3.5-4B | 29.69 | 52.54 | 64.87 | 0.29 | 0.92 |
| Qwen3.5-9B | 36.64 | 54.52 | 67.60 | 0.24 | 0.79 |
| OmniCT-3B | 23.79 | 50.25 | 55.46 | 0.37 | 1.00 |
| OmniCT-7B | 19.44 | 50.57 | 54.89 | 0.33 | 0.97 |
| HealthGPT-Pro-4B | 37.50 | 55.73 | 69.57 | 0.07 | 0.74 |
| HealthGPT-Pro-8B | 35.93 | 55.89 | 67.80 | 0.08 | 0.76 |
| ClinFusion-8B | 37.65 | 51.26 | 56.51 | 0.11 | 0.72 |
| GPT-5.4 | 45.92 | 64.31 | – | – | – |
| LingSante-3.1-air-VL | 41.62 | 62.03 | 73.52 | 0.41 | 0.96 |
| Sage-Med-Preview | 38.35 | 57.93 | 70.40 | 0.18 | 0.78 |
| OmniMed-Jev | 36.06 | 51.39 | 57.91 | 0.37 | 0.93 |
| Intern-Decision-2B | 38.05 | 58.92 | 68.82 | 0.03 | 0.72 |
| Intern-Decision-4B | 45.49 | 57.37 | 65.17 | <u>0.02</u> | 0.68 |
| Jev-1.14 | 50.99 | 58.52 | 71.78 | 0.02 | 0.63 |
| GPT-6 Luna Decision | 53.36 | **67.08** | 78.95 | 0.20 | 0.68 |
| **Radev-0.8B (ours)** | 71.63 | 62.80 | 82.14 | 0.02 | 0.40 |
| **Radev-2B (ours)** | <u>72.13</u> | 63.63 | <u>83.61</u> | 0.02 | <u>0.40</u> |
| **Radev-4B (ours)** | **72.24** | <u>65.04</u> | **83.77** | **0.01** | **0.39** |

### CT-Verdict-IID: ordinal severity (Score)

| Model | MAE↓ | KRPS↓ | QWK↑ | ECE↓ | Brier↓ |
|---|---|---|---|---|---|
| LLaVA-Med-7B | 0.75 | 0.14 | 0.15 | 0.19 | 0.93 |
| RadFM | 0.93 | 0.21 | 0.07 | 0.54 | 1.19 |
| CT-Chat | 0.96 | 0.18 | -0.08 | 0.46 | 1.03 |
| M3D-Phi3-4B | 0.99 | 0.21 | 0.11 | 0.51 | 1.13 |
| M3D-Llama2-7B | 1.00 | 0.22 | -0.01 | 0.60 | 1.32 |
| Merlin | 0.70 | 0.14 | 0.13 | 0.24 | 0.89 |
| HealthGPT-M3 | 1.04 | 0.18 | 0.06 | 0.12 | 0.83 |
| Med3DVLM | 0.80 | 0.17 | 0.29 | 0.44 | 1.04 |
| Lingshu-7B | 1.33 | 0.22 | 0.19 | 0.19 | 0.89 |
| InternVL3.5-8B | 1.05 | 0.17 | -0.02 | 0.09 | 0.78 |
| Hulu-med-4B | 1.06 | 0.17 | 0.24 | 0.11 | 0.80 |
| Hulu-med-7B | 1.39 | 0.24 | 0.22 | 0.25 | 0.95 |
| MedGemma-1.5-4B | 1.07 | 0.19 | 0.19 | 0.27 | 0.94 |
| MedGemma-2-E4B | 0.60 | 0.12 | 0.02 | 0.28 | 0.84 |
| Qwen3.5-4B | 1.12 | 0.19 | 0.23 | 0.14 | 0.85 |
| Qwen3.5-9B | 1.27 | 0.22 | 0.19 | 0.16 | 0.88 |
| OmniCT-3B | 1.17 | 0.21 | 0.07 | 0.30 | 0.93 |
| OmniCT-7B | 0.88 | 0.15 | 0.02 | 0.19 | 0.81 |
| HealthGPT-Pro-4B | 1.05 | 0.17 | 0.30 | 0.13 | 0.80 |
| HealthGPT-Pro-8B | 0.93 | 0.15 | 0.34 | 0.09 | 0.77 |
| ClinFusion-8B | 1.02 | 0.17 | 0.22 | 0.09 | 0.81 |
| GPT-5.4 | 0.75 | – | 0.46 | – | – |
| LingSante-3.1-air-VL | 0.75 | 0.16 | 0.45 | 0.44 | 1.00 |
| Sage-Med-Preview | 0.77 | 0.14 | 0.39 | 0.14 | 0.77 |
| OmniMed-Jev | 0.79 | 0.17 | 0.11 | 0.31 | 0.93 |
| Intern-Decision-2B | 0.57 | 0.10 | 0.40 | 0.07 | 0.68 |
| Intern-Decision-4B | 0.52 | 0.10 | 0.35 | 0.13 | 0.73 |
| Jev-1.14 | 0.60 | 0.12 | 0.36 | 0.21 | 0.79 |
| GPT-6 Luna Decision | 0.68 | 0.14 | 0.46 | 0.41 | 0.96 |
| **Radev-0.8B (ours)** | 0.40 | 0.06 | **0.60** | **0.01** | 0.41 |
| **Radev-2B (ours)** | **0.38** | <u>0.06</u> | 0.57 | <u>0.03</u> | <u>0.40</u> |
| **Radev-4B (ours)** | <u>0.39</u> | **0.06** | <u>0.60</u> | 0.03 | **0.40** |

### CT-Verdict-OOD (external volumes, prediction-only)

| Model | Noul Acc↑ | Noul mAUC↑ | Choice Acc↑ | Choice mAUC↑ | Score MAE↓ | Score KRPS↓ |
|---|---|---|---|---|---|---|
| LLaVA-Med-7B | 35.80 | 55.80 | 17.60 | 58.50 | 0.65 | 0.15 |
| RadFM | 55.70 | 43.50 | 55.40 | 46.00 | 0.58 | 0.13 |
| CT-Chat | 40.00 | 39.70 | 8.90 | 51.30 | 1.44 | 0.23 |
| M3D-Llama2-7B | 41.80 | 53.10 | 15.70 | 51.40 | 0.99 | 0.22 |
| Merlin | 61.30 | 69.90 | 11.20 | 62.70 | 0.50 | 0.14 |
| HealthGPT-M3 | 42.30 | 47.90 | 22.60 | 50.60 | 1.13 | 0.19 |
| Med3DVLM | 56.40 | 60.30 | 9.10 | 53.90 | 0.91 | 0.20 |
| Lingshu-7B | 41.54 | 62.30 | 15.86 | 58.22 | 1.61 | 0.27 |
| InternVL3.5-8B | 42.00 | 64.70 | 18.10 | 56.70 | 0.95 | 0.16 |
| Hulu-med-7B | 64.90 | 66.20 | 19.60 | 71.40 | 1.42 | 0.24 |
| Qwen3.5-9B | 54.31 | 65.60 | 25.34 | 61.76 | 1.19 | 0.19 |
| OmniCT-7B | 41.80 | 45.40 | 14.00 | 57.00 | 0.94 | 0.15 |
| HealthGPT-Pro-8B | 56.70 | 71.60 | 35.00 | 70.20 | 0.99 | 0.16 |
| ClinFusion-8B | 55.73 | 47.40 | 58.18 | 57.17 | 1.14 | 0.18 |
| MedGemma-1.5-4B | 39.95 | 56.73 | 44.94 | 56.99 | 0.84 | 0.15 |
| MedGemma-2-E4B | 58.24 | 56.20 | 26.34 | 51.21 | 0.37 | 0.11 |
| LingSante-3.1-air-VL | <u>73.19</u> | <u>79.78</u> | 52.81 | 69.65 | 0.88 | 0.13 |
| Sage-Med-Preview | 63.40 | 70.11 | 27.59 | 63.95 | 0.62 | 0.12 |
| GPT-5.4 | 63.93 | – | 36.70 | – | 0.76 | – |
| OmniMed-Jev | 59.90 | 43.80 | 54.20 | 61.80 | 0.56 | 0.12 |
| Intern-Decision-4B | 63.30 | 64.60 | 53.70 | 58.60 | 0.32 | 0.11 |
| Jev-1.14 | 62.90 | 71.70 | 53.30 | 67.90 | 0.50 | 0.12 |
| GPT-6 Luna Decision | 67.30 | 74.60 | 53.60 | <u>79.00</u> | 0.75 | 0.17 |
| **Radev-0.8B (ours)** | 70.60 | 76.70 | 69.16 | 76.03 | **0.30** | **0.03** |
| **Radev-2B (ours)** | **73.37** | 78.64 | <u>70.16</u> | 77.15 | <u>0.31</u> | 0.04 |
| **Radev-4B (ours)** | 72.61 | **79.81** | **70.29** | **82.40** | 0.32 | <u>0.04</u> |

## Resources

| Asset | Location |
|---|---|
| Benchmark splits (IID train/test, OOD test) | HF dataset [`Gavinnnnnnnn/CT-Verdict`](https://huggingface.co/datasets/Gavinnnnnnnn/CT-Verdict) |
| Published checkpoints (0.8B / 2B / 4B) | HF models [`Radev-0.8B`](https://huggingface.co/Gavinnnnnnnn/Radev-0.8B), [`Radev-2B`](https://huggingface.co/Gavinnnnnnnn/Radev-2B), [`Radev-4B`](https://huggingface.co/Gavinnnnnnnn/Radev-4B) |
| Benchmark documentation & statistics | [`doc/`](doc/) |
| Question -> organ binding | [`organ_map.tsv`](organ_map.tsv) |

## Installation

```bash
git clone https://github.com/juntaoJianggavin/Radev.git && cd Radev
pip install torch numpy monai transformers pillow dynamic-network-architectures
```

Python ≥ 3.10 and a CUDA GPU are required for training and inference. The package is used
in-place (`python -m radev ...`); no build step.

## Data preparation

1. Download the benchmark splits from HF into `data/iid/{train,test}.jsonl.gz` and
   `data/ood/test.jsonl.gz` (not stored in git due to size):

   ```bash
   huggingface-cli download Gavinnnnnnnn/CT-Verdict --repo-type dataset --include "data/*" --local-dir .
   ```

   The engine reads these exports directly (gzip JSONL) and forces the paths from the
   checkpoint's `run_info.json`; `--prompt-no-count` strips the slice count from each
   prompt. `verdict_metrics.py` reads the same files (`question_id/qtype` schema), so no
   separate materialization step is needed.
2. Place CT volumes where the relative `image` paths resolve, under `RADEV_IMAGE_ROOT`
   (default: repository root): `<root>/iid/<sid>.nii.gz` and `<root>/ood/ood_<n>.nii.gz`.
   Source cohorts and the identifier/image remap are documented in
   [`doc/identifier_remap.md`](doc/identifier_remap.md) and
   [`doc/ood_volume_map.tsv`](doc/ood_volume_map.tsv).
3. Build the frozen-encoder organ-feature cache: `GO=1 bash build_features.sh`.

## Evaluation

### 1. Assemble the run directory

The engine loads `<run>/ckpt_last.pt` and takes the architecture, data/cache paths and
organ/evidence flags from `<run>/run_info.json`. The published file is named
`radev_<size>.pt`, so rename it while assembling the directory:

```bash
huggingface-cli download Gavinnnnnnnn/Radev-2B --local-dir Radev-2B
mkdir -p run
cp Radev-2B/radev_2b.pt   run/ckpt_last.pt
cp Radev-2B/run_info.json run/run_info.json
```

Use `Radev-0.8B` / `radev_0.8b.pt` or `Radev-4B` / `radev_4b.pt` for the other scales.
The paths inside `run_info.json` are release-relative, so run the commands below from the
repository root with `data/`, `feature_cache`, `slice_cache` and `organ_map.tsv` in place;
`RUN` itself may be an absolute path anywhere.

### 2. Run inference

```bash
RUN=$PWD/run bash evaluate.sh                                    # IID test
# OOD: set "eval_json" to data/ood/test.jsonl.gz in run/run_info.json (the engine forces
# eval_json from run_info; the EVAL_JSON env is ignored), then run the same command.
python analysis/verdict_metrics.py $PWD/run data/iid/test.jsonl.gz  # ECE / Brier / KRPS
```

`evaluate.sh` writes per-question verdicts (`verdicts_*.jsonl`) and `report_test.md`
(Acc / mBAcc / mAUC / MAE / QWK). Multi-GPU: `--num-shards N --shard i`, then `--merge-shards`.

## Training (three stages)

Every launcher is env-overridable and defaults to a **dry run** (`GO=0` prints the resolved
command; `GO=1` executes). Checkpoints land under `checkpoints/` (`OUT_ROOT`).

```bash
GO=1 bash build_features.sh                          # organ-feature cache (frozen encoder)
GO=1 bash run_alignment.sh                           # 1: projector + evidence attention
GO=1 bash run_vft.sh                                 # 2: verdict fine-tuning (full params)
GO=1 SRC=<vft_run_dir> bash run_cct.sh               # 3: counterfactual-calibrated training
```

Stage 3 initializes from the VFT checkpoint (`SRC`). Knob semantics (`--racd-*`, freezing,
loss weights) are documented in the launchers and `python -m radev train --help`.

## External assets (not distributed here)

| Asset | Env override | Notes |
|---|---|---|
| Language hosts (Qwen3.5 family) | `LLM_ROOT` | `pretrained/Qwen3.5-{0.8B,2B,4B}` |
| Frozen 3D encoder + text embedding | `RADAR_CKPT_ROOT` | `checkpoint_radar_plus_finetuned.pth`, `infer_text_embedding.pt` |
| Organ-feature / slice caches | `VISUAL_ROOT`, `SLICE_ROOT` | rebuild with `build_features.sh` |
| CT volumes | `RADEV_IMAGE_ROOT` | see Data preparation |

The encoder identity is `radar_ft`; caches built under older identities must be rebuilt.

### Weight download & preparation

**The code never downloads weights automatically.** Every stage loads from local paths
(`from_pretrained` on a local directory / `.pth` file), and the CCT launcher forces
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. Prepare all external weights on disk first;
if a local path is missing, `transformers` may treat the name as a Hub repo id and try to
fetch it, which is not the intended workflow.

Expected layout (defaults shown; override with the env vars above):

```
<repo>/
├── pretrained/                      # LLM_ROOT
│   ├── Qwen3.5-0.8B/                # HF-format model dir (config.json, weights, tokenizer)
│   ├── Qwen3.5-2B/
│   └── Qwen3.5-4B/
└── radar_ckpt/                      # RADAR_CKPT_ROOT
    ├── checkpoint_radar_plus_finetuned.pth   # frozen 3D encoder, identity radar_ft
    └── infer_text_embedding.pt               # organ text embedding
```

**1. Language hosts (Qwen3.5 family).** Obtain the official base checkpoints
[`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B),
[`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) and
[`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) from the Qwen organization on
Hugging Face and place each as a standard HF model directory under `LLM_ROOT` (default
`pretrained/`). Download with the matching official repo id, e.g.:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download Qwen/Qwen3.5-2B --local-dir pretrained/Qwen3.5-2B
huggingface-cli download Qwen/Qwen3.5-0.8B --local-dir pretrained/Qwen3.5-0.8B
huggingface-cli download Qwen/Qwen3.5-4B --local-dir pretrained/Qwen3.5-4B
# or set LLM_ROOT to an existing model directory
```

Only the sizes you actually run are required (the published checkpoints use 0.8B, 2B and 4B).

**2. Frozen 3D encoder + text embedding (`radar_ft`).** These are external assets, not
bundled in the model repos and not auto-downloaded. Place them under `RADAR_CKPT_ROOT`
(default `radar_ckpt/`):

- `checkpoint_radar_plus_finetuned.pth`: the RADAR+ encoder (identity `radar_ft`) from
  the third-party [DAMO RADAR](https://github.com/alibaba-damo-academy/damo-radar) project
  (Alibaba DAMO Academy); it is not produced by this work. The upstream RADAR architecture
  is Apache-2.0; the ported vendor code is under `radev/train/vendor/`.
- `infer_text_embedding.pt`: the organ text embedding consumed by the encoder.

Verify the encoder file integrity (the engine checks basename + sha256 + tensor count):

```bash
sha256sum radar_ckpt/checkpoint_radar_plus_finetuned.pth
# expected: cd5aae5635de3712312c067dd82114cd4c215e7dcfc11eb3619dab73fcceaebc
```

Paths can also be overridden per-run with `--visual-ckpt` / `--ckpt` / `--text-emb`.
After the weights are in place, build the organ-feature cache with `GO=1 bash build_features.sh`.

## Repository layout

```
radev/                  model, training loop, losses, evaluation engine
analysis/               verdict_metrics.py (ECE / Brier / KRPS)
data/                   benchmark splits, gzip JSONL (from HF; git-ignored)
doc/                    dataset documentation, statistics, remap tables
assets/                 figures
run_*.sh, evaluate.sh   stage launchers and inference
build_features.sh       frozen-encoder feature-cache builder
organ_map.tsv           question -> organ binding
question_keep.tsv       per-question split + rule families (IID)
newq_keep.tsv           per-question split + families (extended)
geometry_scan.json      per-study organ geometry for the cache planner
```

## Citation

```bibtex
@misc{jiang2026decisionnativemultimodalclinicalmodeling,
      title={Decision-Native Multimodal Clinical Modeling via Anatomical Grounding and Confidence Calibration},
      author={Juntao Jiang and Wenqi Zhong and Guangyu Guo and Dexia Chen and Yilong Hu and Yunhao Bai and Zhenyu Yi and Jianwei Xu and Tony C. W. Mok and Muxuan Gao and Ling Zhang and Yong Liu and Jiangning Zhang and Zhongwei Qiu},
      year={2026},
      eprint={2611.32993},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.32993},
}
```