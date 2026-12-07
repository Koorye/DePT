<h1 align="center">DePT: Decoupled Prompt Tuning</h1>
<p align="center"><strong>CVPR 2024</strong> · Breaking the base-new tradeoff</p>

<p align="center">
  <a href="https://koorye.github.io/DePT/">Project page</a> ·
  <a href="https://arxiv.org/abs/2309.07439">arXiv</a> ·
  <a href="https://arxiv.org/pdf/2309.07439">PDF</a> ·
  <a href="https://github.com/Koorye/DePT">Code</a>
</p>

<p align="center"><strong>Co-first author &amp; lead developer:</strong> <a href="https://koorye.github.io/home/">Shihan Wu</a> · <a href="mailto:shihan.wu.koorye@outlook.com">shihan.wu.koorye@outlook.com</a></p>

**TL;DR:** DePT decouples base-specific knowledge from feature channels, improving six prompt-tuning baselines — **+2.11 H** on CoOp — with no base-new tradeoff and about **2 MB** extra memory.

## News

- **Feb 27, 2024** — DePT is accepted to **CVPR 2024**.
- **Nov 5, 2023** — Training and evaluation code released.
- **Sep 14, 2023** — Paper available on arXiv.

## Overview

Prompt tuning faces a **base-new tradeoff (BNT)**: the better a model fits the base task, the worse it generalizes to new tasks, and vice versa. DePT traces this to a **channel bias issue**: base-specific knowledge occupies most feature channels, causing task-shared knowledge to collapse.

**DePT** decouples base-specific knowledge into an isolated feature space while keeping task-shared knowledge in the original space. It is orthogonal to existing prompt-tuning methods, so it can be added to any of them; at inference on new tasks, only the ITM head is used.

<p align="center">
  <img src="examples/framework.png" alt="Overview of DePT" width="92%" />
</p>

### How it works

1. **Decouple.** A channel-wise transform `f′ = γ ⊙ f + β` and a linear classifier form the CAT head, which isolates base-specific knowledge.
2. **Preserve.** The standard ITM head keeps image-text alignment and task-shared knowledge in the original feature space.
3. **Fuse.** Train with `L = λL_CAT + (1−λ)L_ITM`; on the base task, fuse `p = λp_CAT + (1−λ)p_ITM` with `λ = 0.7`; new tasks use the ITM head alone.

## Results

DePT improves all six prompt-tuning baselines on base and new tasks, with no performance tradeoff.

### Base-to-new

<p align="center">
  <img src="examples/base_to_new_performance.png" alt="Base-to-new results with and without DePT" width="92%" />
</p>

On CoOp, DePT improves Base / New / H from **81.50 / 69.77 / 75.18** to **83.66 / 71.82 / 77.29** — **+2.16 / +2.05 / +2.11**. It also improves CoCoOp, KgCoOp, MaPLe, VPT and PromptSRC.

### Cross-dataset

<p align="center">
  <img src="examples/cross_dataset_performance.png" alt="Cross-dataset results" width="92%" />
</p>

With ImageNet as the source, CoOp improves from **71.80 → 72.63** on the source and from **64.40 → 65.02** averaged over ten target datasets.

### Domain and few-shot

<p align="center">
  <img src="examples/domain_generalization_performance.png" alt="Domain generalization results" width="49%" />
  <img src="examples/few_shot_performance.png" alt="Few-shot results" width="49%" />
</p>

The gains persist under domain shift and at 4, 8 and 16 shots. The extra cost is only `(2 + N/2)K` parameters and about **2 MB** of memory; training and inference time are unchanged at the reported precision.

## Quick start

```bash
git clone https://github.com/Koorye/DePT.git
cd DePT

conda create -y -n dept python=3.8
conda activate dept

pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 \
  -f https://download.pytorch.org/whl/torch_stable.html

git clone https://github.com/KaiyangZhou/Dassl.pytorch.git
cd Dassl.pytorch
pip install -r requirements.txt
python setup.py develop
cd ..

pip install -r requirements.txt
pip install setuptools==59.5.0
```

Prepare the datasets with [DATASETS.md](datasets/DATASETS.md), set `DATA` and the paths in `configs.py`, then run:

```bash
python parallel_runner.py --cfg coop
python parallel_runner.py --cfg coop_dept

python parallel_runner.py --cfg cocoop
python parallel_runner.py --cfg cocoop_dept

python parallel_runner.py --cfg kgcoop
python parallel_runner.py --cfg kgcoop_dept

python parallel_runner.py --cfg maple
python parallel_runner.py --cfg maple_dept
```

## Citation

```bibtex
@inproceedings{zhang2024dept,
  title     = {DePT: Decoupled Prompt Tuning},
  author    = {Zhang, Ji and Wu, Shihan and Gao, Lianli and Shen, Heng Tao and Song, Jingkuan},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {12924--12933},
  year      = {2024}
}
```

Project by [Shihan Wu](https://koorye.github.io/home/), a co-first author of this work. He led the motivation, method, experiments, and all figures.

## Acknowledgements

Our code is based on [CoOp, CoCoOp](https://github.com/KaiyangZhou/CoOp), [KgCoOp](https://github.com/htyao89/KgCoOp), and [MaPLe](https://github.com/muzairkhattak/multimodal-prompt-learning). We thank the authors for releasing their code.
