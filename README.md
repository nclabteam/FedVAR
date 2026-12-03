# FedVAR: Prototype-Aligned Federated Framework for Video Anomaly Recognition

[![Paper](https://img.shields.io/badge/Paper-FGCS%202027-blue)](https://www.sciencedirect.com/science/article/pii/S0167739X26003791)
[![arXiv](https://img.shields.io/badge/arXiv-2608.06876-b31b1b)](https://arxiv.org/abs/2608.06876)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.future.2026.108745-informational)](https://doi.org/10.1016/j.future.2026.108745)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

In the era of Industrial Internet of Things (IIoT) and Cyber-Physical Systems (CPS), Federated Learning (FL) offers a promising decentralized intelligence paradigm for Video Anomaly Recognition (VAR). This task is vital for maintaining high-fidelity Digital Twins and ensuring safety in mission-critical environments. However, the inherent data heterogeneity across distributed edge clients leads to a fundamental challenge known as semantic misalignment, where clients learn divergent feature representations of "normal" and "abnormal" events. The problem becomes particularly pronounced in VAR, where the presence of diverse and fine-grained anomaly categories leads each client to develop distinct semantic interpretations of abnormality. Existing federated methods primarily focus on binary anomaly detection and fail to address this misalignment, preventing effective fine-grained recognition. In this paper, we introduce FedVAR, a weakly-supervised FL framework explicitly designed for VAR. Leveraging the rich representations of Vision-Language Models (VLMs), FedVAR employs a prototype-based alignment mechanism that creates a shared semantic anchor for all clients to re-center and align their visual and textual feature spaces. This process enforces a consistent representation of "normality" across the decentralized network, directly mitigating semantic misalignment and enabling robust prompt-learning of anomaly direction vectors with minimal communication overhead. We conduct extensive experiments on challenging benchmarks under various non-IID data partitioning schemes, unseen domains, and novel anomaly classes. The results demonstrate that FedVAR consistently outperforms state-of-the-art federated baselines, establishing a robust framework for distributed intelligence in video-based CPS.

![FedVAR overview](assets/fedvar_overview.png)

## Repository structure

```
fedvar/
  server_app.py        Flower ServerApp: computes the global prototype, aggregates, evaluates every round
  client_app.py        Flower ClientApp: local training on one client's partition
  prototype.py         local prototypes m_i and the global prototype m_g (paper Eq. 6-7)
  strategy.py          FedAvg, FedAvgM, FedYogi, FedMedian
  task.py              model / data builders, exchanged weights, run folder
  paths.py             data root and partition paths, data checks
  configs/             per-dataset model and data settings (YAML)
  model/               base model (network, CLIP, losses, data loading, label lists)
partitions/            client splits used in the paper (annotation lists only)
scripts/
  summarize_results.py averages results over seeds
pyproject.toml         dependencies, run options and Flower federations
```

## Installation

FedVAR needs Python 3.10–3.12 and a CUDA GPU (it was tested with PyTorch 2.5.1 / CUDA 12.4, Flower 1.17,
PyTorch Lightning 2.5).

1. Create an environment (venv or conda, any name):
   ```bash
   python3.10 -m venv .venv && source .venv/bin/activate
   ```
2. Install the PyTorch build that matches your CUDA version by following the selector at
   <https://pytorch.org/get-started/locally/>. For example, for CUDA 12.4:
   ```bash
   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
   ```
   If you skip this step, `pip` installs the default PyTorch wheel from PyPI.
3. Install FedVAR:
   ```bash
   pip install -e .
   ```

The CLIP ViT-B/16 weights are downloaded automatically to `~/.cache/clip` the first time a model is
built.

## Data preparation

FedVAR trains on pre-extracted CLIP ViT-B/16 frame features (one `.npy` file per video, shape
`[num_frames, 512]`) of three datasets:

| Dataset | Videos | Source |
|---|---|---|
| UCF-Crime | ~1,900, 13 anomaly classes | [project page](https://www.crcv.ucf.edu/projects/real-world/) |
| XD-Violence | 4,754, 6 anomaly classes | [project page](https://roc-ng.github.io/XD-Violence/) |
| ShanghaiTech Campus | 437, weakly supervised split of Zhong et al. | [project page](https://svip-lab.github.io/dataset/campus_dataset.html) |

**Features.** We use the ViT-B/16 CLIP features released by AnomalyCLIP. Download them from the
[AnomalyCLIP repository](https://github.com/lucazanella/AnomalyCLIP#pre-extracted-features)
(Google Drive links for ShanghaiTech, UCF-Crime and XD-Violence).

**Data root.** Put the features in one folder, the *data root*, with this layout:

```
<data root>/
  UCFCrime/Image-Features/<Class>/<video>.npy          e.g. UCFCrime/Image-Features/Abuse/Abuse001_x264.npy
  XD-Violence/Image-Features/<Class>/<video>.npy
  shanghaitech/Image-Features/<class>/<video>.npy      e.g. shanghaitech/Image-Features/normal/01_001.npy
```

The data root is, in order of precedence: the `data-root` run option, the `FEDVAR_DATA_ROOT` environment
variable, or `./data` in the repository. Each file is found as `<data root>/<dataset>/Image-Features/<path>.npy`,
where `<path>` is the first column of the annotation lists below.

**Partitions** (included in the repository, under `partitions/`):

```
partitions/<dataset>/
  test/                                   test split shared by all schemes of the dataset
    Anomaly_Test.txt
    Temporal_Anomaly_Annotation_for_Testing_Videos.txt
  <scheme>/
    client_<i>/
      Anomaly_Train_Normal.txt            the client's normal training videos
      Anomaly_Train_Abnormal.txt          the client's anomalous training videos
    test/                                 (unseen_class only) test split with the unseen classes
```

Each list has one video per line: `<Class>/<video> <start_frame> <end_frame> <label_id>`.
The partition schemes are:

| Scheme | Datasets | Description |
|---|---|---|
| `random_split` | all | videos spread uniformly over 10 clients |
| `event_split` | UCF-Crime, XD-Violence | one anomaly class per client |
| `scene_split` | UCF-Crime, XD-Violence | one recording scene per client |
| `unseen_class` | all | event split on half of the classes; tested on the other half |
| `random_split_noisy_<ρ>_<φ>` | UCF-Crime | random split where ρ% of the clients have φ% of their normal and abnormal videos swapped (`noise_config.json` lists the noisy clients) |

The event and scene splits follow the protocols of [CLAP](https://github.com/AnasEmad11/CLAP).

Before a run starts, FedVAR checks that every partition list and every feature file it needs exists.
If one is missing, the run stops with an error naming the path.

## Configuration

Run options live in `[tool.flwr.app.config]` in `pyproject.toml`. The defaults are the paper's main
setting. Override any of them for a single run with `--run-config`:

| Option | Default | Meaning |
|---|---|---|
| `dataset` | `"UCFCrime"` | `UCFCrime`, `XD-Violence` or `shanghaitech` |
| `partition-scheme` | `"random_split"` | folder under `partitions/<dataset>/` |
| `strategy` | `"fedavg"` | `fedavg`, `fedavgm`, `fedyogi` or `fedmedian` (Flower defaults) |
| `num-server-rounds` | `20` | federated rounds |
| `local-epochs` | `10` | local epochs per client per round |
| `fraction-fit` | `1.0` | client participation ratio per round |
| `seed` | `14` | random seed |
| `prototype` | `"global"` | `global`: the shared prototype m_g (FedVAR). `local`: each client uses its own m_i (ablation, Table 9) |
| `shared-context` | `false` | `true`: one prompt context shared by all classes instead of one per class |
| `test-dataset` | `""` | cross-domain evaluation on another dataset (`""` = same as `dataset`); needs `shared-context=true` |
| `data-root` | `""` | folder holding `<dataset>/Image-Features/` (`""` = `$FEDVAR_DATA_ROOT`, else `./data`) |
| `partitions-root` | `"partitions"` | folder holding the partitions |
| `output-dir` | `"out"` | where results are written |

Model and data settings (learning rate, segments, prompt length, batch size, ...) are in
`fedvar/configs/<dataset>.yaml`. Relative paths are resolved against the repository root.

**Number of clients.** A Flower simulation needs `num-supernodes` equal to the number of `client_<i>`
folders of the partition. `pyproject.toml` defines one federation per dataset and scheme; pass its name
to `flwr run`:

| Federation | Dataset | Scheme | Clients |
|---|---|---|---|
| `ucf-random` (default) | UCFCrime | `random_split`, `random_split_noisy_*` | 10 |
| `ucf-event` | UCFCrime | `event_split` | 13 |
| `ucf-scene` | UCFCrime | `scene_split` | 9 |
| `ucf-unseen` | UCFCrime | `unseen_class` | 7 |
| `xd-random` | XD-Violence | `random_split` | 10 |
| `xd-event` | XD-Violence | `event_split` | 6 |
| `xd-scene` | XD-Violence | `scene_split` | 13 |
| `xd-unseen` | XD-Violence | `unseen_class` | 3 |
| `sht-random` | shanghaitech | `random_split` | 10 |
| `sht-unseen` | shanghaitech | `unseen_class` | 7 |

You can also set the count directly with `--federation-config "options.num-supernodes=<N>"`. If the
count does not match the partition, every client stops with an error that gives the expected number.
Each client is given 2 CPUs and a quarter of a GPU (`options.backend.client-resources`); change these in
`pyproject.toml` to fit your machine.

## Running

Run all commands from the repository root.

Smoke test (one round, one local epoch, ShanghaiTech):
```bash
export FEDVAR_DATA_ROOT=/path/to/data
flwr run . sht-random --run-config 'dataset="shanghaitech" num-server-rounds=1 local-epochs=1'
```

Main setting (UCF-Crime, random split, FedAvg, 20 rounds × 10 local epochs):
```bash
flwr run .
```

One example per dataset and scheme:
```bash
flwr run . xd-random  --run-config 'dataset="XD-Violence"'
flwr run . sht-random --run-config 'dataset="shanghaitech"'
flwr run . ucf-event  --run-config 'partition-scheme="event_split"'
flwr run . ucf-scene  --run-config 'partition-scheme="scene_split"'
flwr run . xd-event   --run-config 'dataset="XD-Violence" partition-scheme="event_split"'
flwr run . xd-scene   --run-config 'dataset="XD-Violence" partition-scheme="scene_split"'
flwr run . ucf-unseen --run-config 'partition-scheme="unseen_class" shared-context=true'
flwr run . xd-random  --run-config 'dataset="XD-Violence" shared-context=true test-dataset="UCFCrime"'
flwr run . ucf-random --run-config 'partition-scheme="random_split_noisy_40_20"'
flwr run . ucf-random --run-config 'prototype="local"'
flwr run . ucf-random --run-config 'strategy="fedavgm"'
flwr run . ucf-random --run-config 'fraction-fit=0.4'
```

## Outputs

Each run writes to `out/<date>/<strategy>/<partition-scheme>/<dataset>/run_<n>/`. For cross-domain runs
the last folder is `<dataset>_to_<test-dataset>`. The run folder holds:

| File | Content |
|---|---|
| `config.json` | the run options, the number of clients and the normal-frame count of each client |
| `ncentroid.pt` | the global normality prototype m_g (512-d tensor) |
| `local_prototypes/client_<i>.pt` | each client's local prototype m_i |
| `prototype_stats.json` | normal-frame count per client used for m_g |
| `metrics_round_<r>.json` | server-side test metrics after round `r` (`r = 0` is the initial model): `auc_roc`, `auc_pr`, `mean_mc_auroc`, `mean_mc_aupr`, per-class `mc_auroc` / `mc_aupr`, top-1 / top-5 accuracy, `optimal_threshold` |
| `experiment_final_results/` | ROC, PR and F1 curves and the confusion matrix of the final round |

The paper reports AUC (`auc_roc`) and mAUC (`mean_mc_auroc`) on UCF-Crime and ShanghaiTech, and AP
(`auc_pr`) and mAP (`mean_mc_aupr`) on XD-Violence.

To average the final-round metrics of several runs over seeds:
```bash
python scripts/summarize_results.py out/
```

**Troubleshooting.** Flower 1.17's `flwr run` can return exit code 0 even when the run failed, so read
the log. Ray writes to `/tmp/ray` by default; if `/tmp` is small, set `RAY_TMPDIR` to another folder.

## Citation

Paper: [Future Generation Computer Systems](https://doi.org/10.1016/j.future.2026.108745) · [arXiv:2608.06876](https://arxiv.org/abs/2608.06876)

```bibtex
@article{HAIDER2027108745,
  title   = {FedVAR: Prototype-aligned federated framework for Video Anomaly Recognition},
  author  = {Ghani Haider and Majid Kundroo and Boyun Eom and Dong-Hwan Park and Chen Chen and Taehong Kim},
  journal = {Future Generation Computer Systems},
  volume  = {186},
  pages   = {108745},
  year    = {2027},
  issn    = {0167-739X},
  doi     = {10.1016/j.future.2026.108745},
  url     = {https://www.sciencedirect.com/science/article/pii/S0167739X26003791}
}
```

## Acknowledgments

- FedVAR builds on **AnomalyCLIP** (Zanella et al., *Delving into CLIP latent space for video anomaly
  recognition*, CVIU 2024). The model code in `fedvar/model/` is adapted from
  <https://github.com/lucazanella/AnomalyCLIP>; we thank the authors for releasing their code and features.
- The CLIP code in `fedvar/model/models/components/clip/` is from
  [OpenAI CLIP](https://github.com/openai/CLIP) (MIT License, see the `LICENSE` file in that folder).
- The event and scene partitions follow the protocols of **CLAP** (Al-lahham et al., CVPR 2024),
  <https://github.com/AnasEmad11/CLAP>.
- Federated simulation uses **Flower**, <https://github.com/flwrlabs/flower>.

## Acknowledgment / 사사

**English:** 
This work is supported by the Korea Agency for Infrastructure Technology Advancement (KAIA) grant funded by the Ministry of Land, Infrastructure and Transport (Grant: RS-2022-00155803).

**한국어:** 
본 연구는 국토교통부가 지원하는 국토교통과학기술진흥원(KAIA) 과제(과제번호: RS-2022-00155803)의 지원을 받아 수행되었습니다.


## Project Provenance / 과제 및 결과물 출처

**English:** 
The software in this repository was developed as a deliverable under the ETRI contract project entitled "Adaptive Hyperparameter Optimization for Federated Learning-Based VAR (Video Anomaly Recognition)."

**한국어:** 
본 저장소의 소프트웨어는 한국전자통신연구원(ETRI) 용역과제 「연합학습 기반 VAR(Video Anomaly Recognition)을 위한 적응적 하이퍼파라미터 최적화」의 결과물입니다.

## License

The FedVAR code is released under the [MIT License](LICENSE). The bundled CLIP code keeps its own MIT
license (`fedvar/model/models/components/clip/LICENSE`). Code adapted from the works listed under
[Acknowledgments](#acknowledgments) remains subject to its authors' terms.
