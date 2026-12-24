# Model Privacy: a unified framework for distillation and anti-distillation

[![JRSS-B 2026](https://img.shields.io/badge/JRSS--B-2026-1f4e79)](https://doi.org/10.1093/jrsssb/qkag059)
[![arXiv](https://img.shields.io/badge/arXiv-2502.15567-b31b1b)](https://arxiv.org/abs/2502.15567)
[![Project page](https://img.shields.io/badge/Project-page-2f8f57)](https://jding.org/research/model-privacy)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](#quick-start)
[![GitHub stars](https://img.shields.io/github/stars/KeyWgh/ModelPrivacy?style=flat&logo=github)](https://github.com/KeyWgh/ModelPrivacy/stargazers)

![anti-distillation](https://img.shields.io/badge/anti--distillation-eef2f6)
![model distillation](https://img.shields.io/badge/model_distillation-eef2f6)
![teacher-student learning](https://img.shields.io/badge/teacher--student_learning-eef2f6)
![model privacy](https://img.shields.io/badge/model_privacy-eef2f6)
![large language models](https://img.shields.io/badge/large_language_models-eef2f6)
![trustworthy AI](https://img.shields.io/badge/trustworthy_AI-eef2f6)
![statistical theory](https://img.shields.io/badge/statistical_theory-eef2f6)

**English** · [中文](README_zh.md) · [Overview page](https://jding.org/research/model-privacy)

In model distillation, a student model learns from the answers of a teacher model. **Model Privacy** is a statistical framework for a basic question behind it: how do the teacher's answers determine what the student can learn, and how much can that change when the answers are slightly adjusted? The second half of the question is known as anti-distillation. This repository is the official code for the paper.

## See it work

![Animation: a student model learns from a teacher's answers, with and without adjusted answers](assets/demo.gif)

*A student learns from 100 answers of a teacher. With the original answers, it matches the teacher. With answers adjusted by a method from the framework, it ends up somewhere else. The curves come from an actual run; the bars show results from the paper.*

## The paper

**Model Privacy: A Unified Framework for Understanding Model Stealing Attacks and Defences** · JRSS-B 2026 · [Paper](https://doi.org/10.1093/jrsssb/qkag059) · [arXiv, February 2025](https://arxiv.org/abs/2502.15567)<br>
Ganghua Wang, Yuhong Yang, Jie Ding<br>
A statistical theory of both sides: how fast a student learns, how much an adjustment of the answers can change the result, and how to compare methods fairly.

## What the framework gives you

| Question | Answer in Model Privacy |
|---|---|
| How much does the student learn? | **Privacy level**: the error of the student. Zero means a perfect copy |
| What do adjusted answers cost ordinary users? | **Utility loss**: how far the answers move from the original ones |
| What is the worst case for the student? | The largest privacy level within a given utility loss |
| Does random noise matter much? | Rarely. The student averages independent noise out |
| What does matter? | Structured changes that depend on the questions and on how the student learns |

New methods in the paper:

- **Order Disguise**, for polynomial regression
- **Kernel Confusion**, for kernel ridge regression
- **Misleading Variable Projection**, for high-dimensional penalized regression
- **Misleading Shift**, for classification, including classifiers built on language models

With a BERT-based hate-speech detector as the teacher and 1,000 questions, Misleading Shift takes the student's accuracy from about 83% to about 52%, close to a coin toss, at a utility loss of 0.15. See the [full results for six settings](assets/hate_speech_accuracy.png).

## Quick start

```bash
git clone https://github.com/KeyWgh/ModelPrivacy.git
cd ModelPrivacy
pip install numpy scipy scikit-learn matplotlib torch torchvision colorednoise
PYTHONPATH=. python examples/quickstart.py
```

The script trains a student on 100 answers from a small teacher model, 1,000 times over, and prints:

```
Answers                   Utility loss   Privacy level
Original                         0.000           0.000
Independent noise                0.249           0.013
Constant shift                   0.250           0.250
Order Disguise (ours)            0.250           0.665
```

At the same utility loss, random noise barely affects the student, while Order Disguise moves it far from the teacher. It is the only method here whose effect on the student exceeds its cost to users.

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

**What is model distillation?** Training a student model on the answers of a teacher model. It is widely used to build smaller and cheaper models.

**What is anti-distillation?** Adjusting a teacher's answers so that a student learns less from them, while ordinary users hardly notice. It is also written *antidistillation*, and the literature on *model extraction* studies a closely related problem.

**How is model privacy different from data privacy?** Data privacy, including differential privacy, concerns the records a model was trained on. Model privacy concerns the trained model itself.

**How efficient is distillation?** In the paper's hate-speech experiment, a student reaches 90% of the performance of a teacher that cost over $1,000 to train, for about $10, counting one cent per question and one cent per human label.

**How do I compare two anti-distillation methods?** Fix the utility loss, then compare the privacy level.

## Large language models and reasoning traces

Frontier models that show extended reasoning traces give a student rich token sequences to learn from. A teacher can adjust its answers at several points, and the framework describes each with the same quantities.

| Approach | What is adjusted | Utility loss | Privacy level |
|---|---|---|---|
| Model Privacy (2025-02) | The returned prediction or class probabilities | Distance from the original answer | Error of the student |
| Antidistillation sampling ([Savani et al.](https://arxiv.org/abs/2504.13146), 2025-04, NeurIPS 2025) | The next-token probability distribution, to poison reasoning traces | Drop in the teacher's task performance | Weakness of the distilled student |

The last row is our reading of a later method in the framework's terms.

## A general framework and specific methods

Most papers on anti-distillation propose a method for a particular setting. A general framework addresses the questions that come first: what to measure, what the best design is, and what holds for general teachers and students. Model Privacy is of this kind, and specific methods can be analyzed and compared within it.

| Date | Work | Contribution |
|---|---|---|
| 2015 | [Hinton et al.](https://arxiv.org/abs/1503.02531) | Knowledge distillation |
| 2016 | [Tramèr et al.](https://arxiv.org/abs/1609.02943) | Reproducing a model from its prediction service |
| 2018-11 | [Chandrasekaran et al.](https://arxiv.org/abs/1811.02054) | Connection with active learning |
| 2018–2019 | [Lee et al.](https://arxiv.org/abs/1806.00054), [Orekondy et al.](https://arxiv.org/abs/1906.10908) | Methods that adjust a classifier's probabilities |
| 2020-09 | [**Information Laundering**](https://arxiv.org/abs/2009.06112) (ICLR 2021 Spotlight) | **General framework**: information theory, optimal design |
| 2025-02 | [**Model Privacy**](https://arxiv.org/abs/2502.15567) (JRSS-B 2026) | **Unified framework**: statistical theory for teacher and student |
| 2025-04 | [Savani et al.](https://arxiv.org/abs/2504.13146) (NeurIPS 2025) | Sampling method for reasoning traces of language models |
| 2026-02 | [Anthropic](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks) | Report on large-scale distillation of its models, bringing the topic to wide attention |

Dates are first arXiv versions, except 2016 (USENIX Security) and 2026-02 (company report).

**Key terms:** anti-distillation (antidistillation), model distillation, knowledge distillation, teacher–student learning, model privacy, information laundering, model extraction, LLM distillation, reasoning traces, privacy–utility tradeoff, trustworthy AI.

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
```

## Authors

Code by Ganghua Wang. Paper by [Ganghua Wang](https://keywgh.github.io), Yuhong Yang and [Jie Ding](https://jding.org) (corresponding author).

## License

MIT. See [LICENSE](LICENSE).
