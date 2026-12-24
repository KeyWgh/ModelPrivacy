# Model Privacy: a unified framework for anti-distillation

[![JRSS-B 2026](https://img.shields.io/badge/JRSS--B-2026-1f4e79)](https://doi.org/10.1093/jrsssb/qkag059)
[![ICLR 2021 Spotlight](https://img.shields.io/badge/ICLR%202021-Spotlight-8b1a1a)](https://openreview.net/forum?id=dyaIRud1zXg)
[![arXiv](https://img.shields.io/badge/arXiv-2502.15567-b31b1b)](https://arxiv.org/abs/2502.15567)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**English** · [中文](README_zh.md) · [Overview page](https://jding.org/research/model-privacy)

Anyone who can query a model can collect its answers and train a copy. This is known as model stealing, model extraction or unauthorized distillation. **Model Privacy** is a statistical framework that says what it means to protect a model, measures how well a defense works, and guides the design of stronger ones. This repository is the official code for the paper, with implementations of common attacks and defenses.

## See it work

![Animation: an attacker queries a model and trains a copy, with and without a defense](assets/demo.gif)

*Someone queries your model through its API and trains a copy on the answers. Undefended, the copy matches your model. With a defense designed by the framework, the same number of queries produces a wrong copy. The curves come from an actual run with 100 queries; the bars show results from the paper.*

## The two papers

**1. Information Laundering for Model Privacy** · ICLR 2021 Spotlight · [arXiv, September 2020](https://arxiv.org/abs/2009.06112)<br>
Xinran Wang, Yu Xiang, Jun Gao, Jie Ding<br>
Treats model protection as an information-theoretic problem: adjust both the query and the answer, measure usefulness against leakage, and derive the optimal design. In the authors' words, "to the best of the authors' knowledge, we present the first framework to study model privacy in a principled manner."

**2. Model Privacy: A Unified Framework for Understanding Model Stealing Attacks and Defences** · JRSS-B 2026 · [Paper](https://doi.org/10.1093/jrsssb/qkag059) · [arXiv, February 2025](https://arxiv.org/abs/2502.15567)<br>
Ganghua Wang, Yuhong Yang, Jie Ding<br>
Develops the idea into a statistical theory of attack and defense: how fast an attacker learns, what makes a defense strong, and how to compare defenses fairly. This repository contains its code.

## Results at a glance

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

## Common questions

**What is anti-distillation?** Anti-distillation means preventing others from training a copy of a model on its answers without permission. The same problem is studied under the names *model stealing*, *model extraction* and, for large language models, *distillation attacks*.

**How is model privacy different from data privacy?** Data privacy, including differential privacy, protects the records a model was trained on. Model privacy protects the trained model itself.

**Can a model behind an API be copied?** Yes, and cheaply. In the paper's hate-speech experiment, a model that cost over $1,000 to train is copied to 90% of its performance for about $10, assuming one cent per query and one cent per human label.

**Does adding random noise stop distillation?** Usually not. Independent noise averages out as the attacker asks more questions. Effective defenses add perturbations that depend on the queries and on how the attacker learns.

**How do I compare two anti-distillation defenses?** Fix the utility loss, then compare the privacy level. The better defense gives more protection at the same cost to users.

## Distillation attacks on large language models

Frontier models that show extended reasoning traces give away rich token sequences, and those sequences make distillation easier. A defense can act at several points, and Model Privacy describes all of them with the same three quantities: the perturbation, the utility loss and the privacy level.

| Defense | What it changes | Utility loss measures | Privacy level measures |
|---|---|---|---|
| Output perturbation (this repository) | The returned prediction or class probabilities | Distance from the true answer | Error of the stolen copy |
| Input and output design (Information Laundering) | Both the query the model sees and the answer it returns | Loss of information for the user | Information leaked about the model |
| Antidistillation sampling ([Savani et al., NeurIPS 2025](https://arxiv.org/abs/2504.13146)) | The next-token probability distribution, to poison reasoning traces | Drop in the teacher's task performance | Weakness of the distilled student |

The first two rows are our work. The last row is our reading of a later method in the framework's terms. The framework's main lesson applies to each: random changes are rarely enough, and strong defenses are designed around how the student learns.

## Where this fits

Work on anti-distillation answers two kinds of question. A *framework* asks what counts as protection, how to measure it and what the best defense looks like. A *method* protects one kind of model in one setting. A framework gives methods a common standard for comparison.

| Date | Work | Kind |
|---|---|---|
| 2016 | [Tramèr et al.](https://arxiv.org/abs/1609.02943): stealing models through prediction APIs | Attack |
| 2018-11 | [Chandrasekaran et al.](https://arxiv.org/abs/1811.02054): model extraction and active learning | Formalization of attacks |
| 2018–2019 | [Lee et al.](https://arxiv.org/abs/1806.00054), [Orekondy et al.](https://arxiv.org/abs/1906.10908): perturbing the answers | Defense methods |
| 2020-09 | [**Information Laundering**](https://arxiv.org/abs/2009.06112) (ICLR 2021 Spotlight): information-theoretic framework and optimal design | **Defense framework (ours)** |
| 2025-02 | [**Model Privacy**](https://arxiv.org/abs/2502.15567) (JRSS-B 2026): unified statistical theory of attacks and defenses | **Unified framework (ours)** |
| 2025-04 | [Savani et al.](https://arxiv.org/abs/2504.13146): antidistillation sampling for reasoning traces of language models (NeurIPS 2025) | Defense method |

Dates are first arXiv versions, except 2016 (USENIX Security).

**Key terms:** anti-distillation (antidistillation), model privacy, information laundering, model stealing, model extraction, unauthorized knowledge distillation, LLM distillation attack and defense, reasoning traces, privacy–utility tradeoff, trustworthy AI.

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
