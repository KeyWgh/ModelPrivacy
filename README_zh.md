# 模型隐私（Model Privacy）：模型反蒸馏的统一理论框架

[![JRSS-B 2026](https://img.shields.io/badge/JRSS--B-2026-1f4e79)](https://doi.org/10.1093/jrsssb/qkag059)
[![arXiv](https://img.shields.io/badge/arXiv-2502.15567-b31b1b)](https://arxiv.org/abs/2502.15567)

[English](README.md) · **中文** · [中文介绍页](https://jding.org/zh/model-privacy)

只要能向一个模型提问，就能收集它的回答，训练出一个复制品。这叫模型窃取，也就是未经许可的蒸馏。**模型隐私**是一套统计理论框架：它定义什么叫保护一个模型，衡量一种防御有多大用，并指导怎样设计更强的防御。本仓库是论文的官方代码，包含常见的攻击和防御方法。

## 动画演示

![动画：攻击者向模型提问并训练复制品，对比有无防御](assets/demo_zh.gif)

*有人通过接口向你的模型提问，再用回答训练复制品。不设防时，复制品和原模型一样；用框架设计的防御后，同样的提问次数只能得到一个学偏的复制品。曲线来自一次真实运行（提问 100 次），柱状图是论文里的结果。*

## 论文

**模型隐私（Model Privacy: A Unified Framework for Understanding Model Stealing Attacks and Defences）** · JRSS-B 2026 · [论文](https://doi.org/10.1093/jrsssb/qkag059) · [arXiv，2025 年 2 月](https://arxiv.org/abs/2502.15567)<br>
Ganghua Wang、Yuhong Yang、丁杰（Jie Ding）<br>
攻防的统计理论：攻击者学得有多快、什么样的防御算强、不同防御怎样公平比较。本仓库是这篇论文的代码。

**前期工作：** [信息洗涤（Information Laundering for Model Privacy）](https://arxiv.org/abs/2009.06112)，作者 Xinran Wang、Yu Xiang、Jun Gao、丁杰（arXiv 2020 年 9 月，ICLR 2021 Spotlight）。它用信息论研究怎样保护模型，并推导出最优设计。论文中写明，据作者所知，这是第一个系统研究模型隐私的理论框架。

## 主要结果

<p align="center"><a href="assets/hate_speech_accuracy.png"><img src="assets/hate_speech_accuracy.png" width="480" alt="六种设置下，不同防御方法对应的复制品准确率"></a></p>

*窃取一个基于 BERT 的仇恨言论识别模型，准确率越低，说明防得越好。用原始数据提问 1000 次、效用损失为 0.15 时，Misleading Shift 把复制品的准确率从约 83% 压到约 52%，接近抛硬币。*

## 这个框架回答什么问题

| 问题 | 模型隐私的回答 |
|---|---|
| 我的模型防得怎么样？ | **隐私水平**：攻击者做出的最好复制品，误差有多大 |
| 正常用户付出多少代价？ | **效用损失**：返回的回答偏离原回答多少 |
| 加随机噪声有用吗？ | 通常没什么用，对用户的伤害往往比对攻击者还大 |
| 什么有用？ | 针对攻击方式设计、随提问内容而变的扰动 |

论文提出的新防御方法：Order Disguise（多项式回归）、Kernel Confusion（核岭回归）、Misleading Variable Projection（高维回归）、Misleading Shift（分类，包括基于语言模型的分类器）。

## 快速上手

```bash
git clone https://github.com/KeyWgh/ModelPrivacy.git
cd ModelPrivacy
pip install numpy scipy scikit-learn matplotlib torch torchvision colorednoise
PYTHONPATH=. python examples/quickstart.py
```

脚本用 100 次提问窃取一个小模型，重复 1000 次，结果如下：

| 防御 | 效用损失 | 隐私水平 |
|---|---|---|
| 不设防 | 0.000 | 0.000 |
| 独立随机噪声 | 0.249 | 0.013 |
| 常数扰动 | 0.250 | 0.250 |
| Order Disguise（本文） | 0.250 | 0.665 |

用户代价相同时，加随机噪声几乎挡不住复制。这几种方法里，只有 Order Disguise 的保护超过了代价。

## 常见问题

**什么是模型反蒸馏？** 防止别人未经许可，用一个模型的回答训练出它的复制品。同一个问题也叫模型窃取（model stealing）、模型提取（model extraction）；对大模型来说，常叫蒸馏攻击。

**模型隐私和数据隐私有什么区别？** 数据隐私（包括差分隐私）保护训练数据里的记录，模型隐私保护训练好的模型本身。

**只开放接口的模型会被复制吗？** 会，而且很便宜。论文的仇恨言论实验里，按提问一次和人工标注一句都是一美分算，训练成本超过 1000 美元的模型，花约 10 美元就能复制出 90% 的性能。

**加随机噪声能防蒸馏吗？** 通常不能。攻击者多问几次，独立噪声就平均掉了。有效的扰动要随提问内容而变，并针对攻击者的学习方式来设计。

**怎样比较两种反蒸馏方法？** 固定效用损失，再比隐私水平。用户代价相同时，保护更强的方法更好。

## 大语言模型的蒸馏攻击

前沿大模型展示的推理过程（reasoning traces）信息量很大，也让蒸馏变得更容易。防御可以用在不同环节，模型隐私用同样三个量来描述它们：扰动、效用损失、隐私水平。

| 防御 | 改变什么 | 效用损失衡量 | 隐私水平衡量 |
|---|---|---|---|
| 输出扰动（本仓库） | 返回的预测值或类别概率 | 与原回答的差距 | 复制品的误差 |
| 输入和输出联合设计（信息洗涤） | 模型看到的问题和返回的回答 | 用户损失的信息 | 泄露的模型信息 |
| 反蒸馏采样（[Savani 等，NeurIPS 2025](https://arxiv.org/abs/2504.13146)） | 下一个词的概率分布，用来“污染”推理过程 | 原模型任务表现的下降 | 蒸馏出的学生模型有多弱 |

第一行是本仓库，第二行是丁杰与合作者的前期工作，最后一行是我们用这套框架对一种较晚方法的解读。框架的主要结论对它们都适用：随意改动通常不够，强的防御要针对学生模型的学习方式来设计。

## 发展脉络

反蒸馏研究有两类：理论框架回答怎样才算防住、怎么衡量、最好的防御是什么样；具体方法保护某一种场景下的模型。

| 时间 | 工作 | 类型 |
|---|---|---|
| 2016 | [Tramèr 等](https://arxiv.org/abs/1609.02943)：通过预测接口窃取模型 | 攻击 |
| 2018-11 | [Chandrasekaran 等](https://arxiv.org/abs/1811.02054)：模型窃取与主动学习 | 攻击的形式化 |
| 2018–2019 | [Lee 等](https://arxiv.org/abs/1806.00054)、[Orekondy 等](https://arxiv.org/abs/1906.10908)：扰动回答 | 防御方法 |
| 2020-09 | [**信息洗涤 Information Laundering**](https://arxiv.org/abs/2009.06112)（ICLR 2021 Spotlight）：信息论框架与最优设计 | **防御的理论框架**（丁杰与合作者） |
| 2025-02 | [**模型隐私 Model Privacy**](https://arxiv.org/abs/2502.15567)（JRSS-B 2026）：攻防统一统计理论 | **统一理论框架**（本仓库） |
| 2025-04 | [Savani 等](https://arxiv.org/abs/2504.13146)：针对语言模型推理过程的反蒸馏采样（NeurIPS 2025） | 防御方法 |

时间为 arXiv 首版日期，2016 年一项为 USENIX Security 发表年份。

**关键词：** 模型反蒸馏、大模型反蒸馏、模型隐私、信息洗涤、模型窃取、模型提取、知识蒸馏、蒸馏攻击与防御、推理过程保护、可信 AI。

## 作者

代码：Ganghua Wang。论文：Ganghua Wang、Yuhong Yang、[丁杰（Jie Ding，通讯作者）](https://jding.org/zh)。论文复现步骤和引用格式见 [英文说明](README.md)。
