# 模型隐私（Model Privacy）：模型反蒸馏的统一理论框架

[English](README.md) · [论文（JRSS-B 2026）](https://doi.org/10.1093/jrsssb/qkag059) · [arXiv](https://arxiv.org/abs/2502.15567) · [中文介绍](https://jding.org/zh/model-privacy)

只要能向一个模型提问，就能收集它的回答，训练出一个复制品。这叫模型窃取，也就是未经许可的蒸馏。**模型隐私**是一套统计理论框架：它定义什么叫保护一个模型，衡量一种防御有多大用，并指导怎样设计更强的防御。本仓库是论文的官方代码，包含常见的攻击和防御方法。

![不同防御下，复制品的准确率](assets/hate_speech_accuracy.png)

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

## 发展脉络

反蒸馏研究有两类：理论框架回答怎样才算防住、怎么衡量、最好的防御是什么样；具体方法保护某一种场景下的模型。

| 时间 | 工作 | 类型 |
|---|---|---|
| 2016 | [Tramèr 等](https://arxiv.org/abs/1609.02943)：通过预测接口窃取模型 | 攻击 |
| 2018-11 | [Chandrasekaran 等](https://arxiv.org/abs/1811.02054)：模型窃取与主动学习 | 攻击的形式化 |
| 2018–2019 | [Lee 等](https://arxiv.org/abs/1806.00054)、[Orekondy 等](https://arxiv.org/abs/1906.10908)：扰动回答 | 防御方法 |
| 2020-09 | [**信息洗涤 Information Laundering**](https://arxiv.org/abs/2009.06112)（ICLR 2021 Spotlight）：信息论框架与最优设计 | **防御的理论框架（本团队）** |
| 2025-02 | [**模型隐私 Model Privacy**](https://arxiv.org/abs/2502.15567)（JRSS-B 2026）：攻防统一统计理论 | **统一理论框架（本团队）** |
| 2025-04 | [Savani 等](https://arxiv.org/abs/2504.13146)：针对语言模型推理文本的反蒸馏采样 | 防御方法 |

时间为 arXiv 首版日期，2016 年一项为 USENIX Security 发表年份。

## 作者

代码：Ganghua Wang。论文：Ganghua Wang、Yuhong Yang、[丁杰（Jie Ding，通讯作者）](https://jding.org/zh)。论文复现步骤和引用格式见 [英文说明](README.md)。
