# 模型隐私（Model Privacy）：模型蒸馏与反蒸馏的统一理论框架

[![JRSS-B 2026](https://img.shields.io/badge/JRSS--B-2026-1f4e79)](https://doi.org/10.1093/jrsssb/qkag059)
[![arXiv](https://img.shields.io/badge/arXiv-2502.15567-b31b1b)](https://arxiv.org/abs/2502.15567)
[![Project page](https://img.shields.io/badge/Project-page-2f8f57)](https://jding.org/zh/model-privacy)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)](#快速上手)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](#快速上手)
[![GitHub stars](https://img.shields.io/github/stars/KeyWgh/ModelPrivacy?style=flat&logo=github)](https://github.com/KeyWgh/ModelPrivacy/stargazers)

![模型反蒸馏](https://img.shields.io/badge/模型反蒸馏-eef2f6)
![模型蒸馏](https://img.shields.io/badge/模型蒸馏-eef2f6)
![老师学生模型](https://img.shields.io/badge/老师学生模型-eef2f6)
![模型隐私](https://img.shields.io/badge/模型隐私-eef2f6)
![大语言模型](https://img.shields.io/badge/大语言模型-eef2f6)
![可信 AI](https://img.shields.io/badge/可信_AI-eef2f6)
![统计理论](https://img.shields.io/badge/统计理论-eef2f6)

[English](README.md) · **中文** · [中文介绍页](https://jding.org/zh/model-privacy)

模型蒸馏，就是让学生模型向老师模型的回答学习。**模型隐私**是一套统计理论框架，研究它背后的基本问题：老师的回答怎样决定学生能学到什么？如果稍微调整这些回答，结果又会差多少？后半个问题就是反蒸馏。本仓库是论文的官方代码。

## 动画演示

![动画：学生模型向老师模型的回答学习，对比回答调整前后](assets/demo_zh.gif)

*学生向老师的 100 个回答学习。回答不调整时，学生和老师一致；用框架里的方法调整回答后，学生会学到别处去。曲线来自一次真实运行，柱状图是论文里的结果。*

## 论文

**模型隐私（Model Privacy）** · JRSS-B 2026 · [论文](https://doi.org/10.1093/jrsssb/qkag059) · [arXiv，2025 年 2 月](https://arxiv.org/abs/2502.15567)<br>
Ganghua Wang、Yuhong Yang、丁杰（Jie Ding）<br>
同时刻画老师和学生两方的统计理论：学生学得有多快、调整回答能带来多大变化、不同方法怎样公平比较。

## 这个框架回答什么问题

| 问题 | 模型隐私的回答 |
|---|---|
| 学生学到了多少？ | **隐私水平**：学生模型的误差，零表示学得和老师一样 |
| 调整回答，普通用户付出多少代价？ | **效用损失**：回答偏离原回答多少 |
| 对学生来说，最坏情况是什么？ | 在给定的效用损失内，隐私水平最高能到多少 |
| 随机噪声影响大吗？ | 通常不大，学生会把独立噪声平均掉 |
| 什么影响大？ | 有结构的改动，随问题内容和学生的学习方式而变 |

论文提出的新方法：Order Disguise（多项式回归）、Kernel Confusion（核岭回归）、Misleading Variable Projection（高维回归）、Misleading Shift（分类，包括基于语言模型的分类器）。

老师是基于 BERT 的仇恨言论识别模型、提问 1000 次、效用损失为 0.15 时，Misleading Shift 让学生的准确率从约 83% 降到约 52%，接近抛硬币。见[六种设置的完整结果](assets/hate_speech_accuracy.png)。

## 快速上手

```bash
git clone https://github.com/KeyWgh/ModelPrivacy.git
cd ModelPrivacy
pip install numpy scipy scikit-learn matplotlib torch torchvision colorednoise
PYTHONPATH=. python examples/quickstart.py
```

脚本让学生向一个小的老师模型的 100 个回答学习，重复 1000 次，结果如下：

| 回答 | 效用损失 | 隐私水平 |
|---|---|---|
| 不调整 | 0.000 | 0.000 |
| 独立随机噪声 | 0.249 | 0.013 |
| 常数平移 | 0.250 | 0.250 |
| Order Disguise（本文） | 0.250 | 0.665 |

效用损失相同时，随机噪声几乎不影响学生，Order Disguise 则让学生明显偏离老师。这几种方法里，只有它对学生的影响超过了用户的代价。

## 常见问题

**什么是模型蒸馏？** 用老师模型的回答来训练学生模型，常用来得到更小、更便宜的模型。

**什么是模型反蒸馏？** 调整老师模型的回答，让学生从中学到的更少，同时普通用户几乎感觉不到。

**模型隐私和数据隐私有什么区别？** 数据隐私（包括差分隐私）关注训练数据里的记录，模型隐私关注训练好的模型本身。

**蒸馏的效率有多高？** 论文的仇恨言论实验里，按提问一次和人工标注一句都是一美分算，老师模型的训练成本超过 1000 美元，学生花约 10 美元就能达到它 90% 的性能。

**怎样比较两种反蒸馏方法？** 固定效用损失，再比隐私水平。

## 大语言模型与推理过程

前沿大模型展示的推理过程（reasoning traces）给学生提供了丰富的学习材料。老师可以在不同环节调整回答，框架用同样的量来描述它们。

| 做法 | 调整什么 | 效用损失 | 隐私水平 |
|---|---|---|---|
| 模型隐私（2025-02） | 返回的预测值或类别概率 | 与原回答的差距 | 学生的误差 |
| 反蒸馏采样（[Savani 等](https://arxiv.org/abs/2504.13146)，2025-04，NeurIPS 2025） | 生成推理过程时，下一个词的概率分布 | 老师任务表现的下降 | 学生模型有多弱 |

最后一行是我们用这套框架对一种较晚方法的解读。

## 通用理论框架与具体方法

多数反蒸馏论文针对某一种场景提出具体方法。通用框架回答更基础的问题：应该衡量什么，最优的设计是什么，哪些结论对一般的老师和学生都成立。模型隐私属于这一类，各种具体方法可以放进来分析和比较。

| 时间 | 工作 | 贡献 |
|---|---|---|
| 2015 | [Hinton 等](https://arxiv.org/abs/1503.02531) | 知识蒸馏 |
| 2016 | [Tramèr 等](https://arxiv.org/abs/1609.02943) | 从预测接口的回答中复现模型 |
| 2018-11 | [Chandrasekaran 等](https://arxiv.org/abs/1811.02054) | 与主动学习的联系 |
| 2018–2019 | [Lee 等](https://arxiv.org/abs/1806.00054)、[Orekondy 等](https://arxiv.org/abs/1906.10908) | 调整分类器概率的具体方法 |
| 2020-09 | [**信息洗涤 Information Laundering**](https://arxiv.org/abs/2009.06112)（ICLR 2021 Spotlight） | **通用理论框架**：信息论，最优设计 |
| 2025-02 | [**模型隐私 Model Privacy**](https://arxiv.org/abs/2502.15567)（JRSS-B 2026） | **统一理论框架**：老师和学生两方的统计理论 |
| 2025-04 | [Savani 等](https://arxiv.org/abs/2504.13146)（NeurIPS 2025） | 针对语言模型推理过程的采样方法 |
| 2026-02 | [Anthropic](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks) | 发布报告，披露其模型被大规模蒸馏，这个问题受到广泛关注 |

时间为 arXiv 首版日期，2016 年一项为 USENIX Security 发表年份，2026 年一项为公司报告。

**关键词：** 模型反蒸馏、大模型反蒸馏、模型蒸馏、知识蒸馏、老师学生模型、模型复制、模型隐私、信息洗涤、推理过程、可信 AI。

## 作者

代码：Ganghua Wang。论文：Ganghua Wang、Yuhong Yang、[丁杰（Jie Ding，通讯作者）](https://jding.org/zh)。论文复现步骤和引用格式见[英文说明](README.md)。
