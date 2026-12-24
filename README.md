# Model Privacy: a unified framework for anti-distillation

[中文说明](README_zh.md) · [Paper (JRSS-B 2026)](https://doi.org/10.1093/jrsssb/qkag059) · [arXiv](https://arxiv.org/abs/2502.15567) · [Overview page](https://jding.org/research/model-privacy) · [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Anyone who can query a model can collect its answers and train a copy. This is known as model stealing, model extraction or unauthorized distillation. **Model Privacy** is a statistical framework that says what it means to protect a model, measures how well a defense works, and guides the design of stronger ones. This repository is the official code for the paper, with implementations of common attacks and defenses.

![Accuracy of the stolen copy under each defense](assets/hate_speech_accuracy.png)

*Stealing a BERT-based hate-speech detector. Lower is better for the model owner. With 1,000 queries from the original data and a utility loss of 0.15, Misleading Shift takes the copy from about 83% accuracy to about 52%, close to a coin toss.*

## What the framework gives you

| Question | Answer in Model Privacy |
|---|---|
| How well is my model protected? | **Privacy level**: the error of the best copy the attacker can build |
| What does protection cost ordinary users? | **Utility loss**: how far the returned answers move from the true ones |
| Does random noise help? | Rarely. Independent noise often hurts users more than the attacker |
| What does help? | Perturbations that depend on the queries and are designed around the attack |

New defenses in the paper:

- **Order Disguise**, for polynomial regression
- **Kernel Confusion**, for kernel ridge regression
- **Misleading Variable Projection**, for high-dimensional penalized regression
- **Misleading Shift**, for classification, including classifiers built on language models

## Quick start

```bash
git clone https://github.com/KeyWgh/ModelPrivacy.git
cd ModelPrivacy
pip install numpy scipy scikit-learn matplotlib torch torchvision colorednoise
PYTHONPATH=. python examples/quickstart.py
```

The script steals a small model with 100 queries, 1,000 times over, and prints:

```
Defense                   Utility loss   Privacy level
No Defense                       0.000           0.000
IID Noising                      0.249           0.013
Constant Noising                 0.250           0.250
Order Disguise (ours)            0.250           0.665
```

At the same cost to users, random noise leaves the attacker with a nearly perfect copy. Order Disguise is the only defense here whose protection exceeds its cost.

The quick start was tested with Python 3.11, NumPy 2.4, scikit-learn 1.9 and PyTorch 2.16. `requirements.txt` lists the versions used for the paper.

## Reproducing the paper

| Experiment | Run | Plot | Figures |
|---|---|---|---|
| Polynomial regression | `poly_exp.py` | `plot_result.ipynb` | Main 1; Supp. 2, 3 |
| Kernel ridge regression | `krr_exp.py` | `plot_result.ipynb` | Supp. 4 |
| High-dimensional regression | `high_dim_exp.py` | `plot_result.ipynb` | Main 3, 4; Supp. 5–10 |
| Hate-speech detection | `pretrain.py`, `steal_bert.py` | `sentence_classify.ipynb` | Main 5, 6 |
| Image classification (MNIST) | `mnist.py` | `mnist.ipynb` | Supp. 11, 12 |

The hate-speech scripts import a helper module, `util.py`, that is not in the repository yet. The saved results are in `sentence_classify.ipynb`.

## Where this fits

Work on anti-distillation answers two kinds of question. A *framework* asks what counts as protection, how to measure it and what the best defense looks like. A *method* protects one kind of model in one setting. A framework gives methods a common standard for comparison.

| Date | Work | Kind |
|---|---|---|
| 2016 | [Tramèr et al.](https://arxiv.org/abs/1609.02943): stealing models through prediction APIs | Attack |
| 2018-11 | [Chandrasekaran et al.](https://arxiv.org/abs/1811.02054): model extraction and active learning | Formalization of attacks |
| 2018–2019 | [Lee et al.](https://arxiv.org/abs/1806.00054), [Orekondy et al.](https://arxiv.org/abs/1906.10908): perturbing the answers | Defense methods |
| 2020-09 | [**Information Laundering**](https://arxiv.org/abs/2009.06112) (ICLR 2021 Spotlight): information-theoretic framework and optimal design | **Defense framework (ours)** |
| 2025-02 | [**Model Privacy**](https://arxiv.org/abs/2502.15567) (JRSS-B 2026): unified statistical theory of attacks and defenses | **Unified framework (ours)** |
| 2025-04 | [Savani et al.](https://arxiv.org/abs/2504.13146): antidistillation sampling for the reasoning text of language models | Defense method |

Dates are first arXiv versions, except 2016 (USENIX Security).

## Citation

```bibtex
@article{wang2026model,
  title   = {Model Privacy: A Unified Framework for Understanding Model Stealing Attacks and Defences},
  author  = {Wang, Ganghua and Yang, Yuhong and Ding, Jie},
  journal = {Journal of the Royal Statistical Society Series B: Statistical Methodology},
  volume  = {88},
  number  = {5},
  pages   = {1515--1534},
  year    = {2026},
  doi     = {10.1093/jrsssb/qkag059}
}

@inproceedings{wang2021information,
  title     = {Information Laundering for Model Privacy},
  author    = {Wang, Xinran and Xiang, Yu and Gao, Jun and Ding, Jie},
  booktitle = {International Conference on Learning Representations},
  year      = {2021}
}
```

## Authors

Code by Ganghua Wang. Paper by [Ganghua Wang](https://keywgh.github.io), Yuhong Yang and [Jie Ding](https://jding.org) (corresponding author).

## License

MIT. See [LICENSE](LICENSE).
