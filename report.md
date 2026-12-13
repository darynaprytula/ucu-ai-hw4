---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Daryna Prytula
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Introduction

У завданні потрібно було навчити Gemma-3-4B-it і MamayLM-Gemma-3-4B-IT розв'язувати українські текстові задачі з математики за 5 клас, метрикою для цього була точність після нормалізації відповіді. У трейні було 1 526 задач з відповідями, кроками розв'язання та типовими помилками учнів, у тесті – 3 561 задача, всі разом вони охоплюють 29 навичок.

## Method

Inline math works with single dollars: $f(x) = \sigma(Wx + b)$. Display math uses double dollars:

$$
\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} y_i \log \hat{y}_i
$$

Code blocks are highlighted:

```python
def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()
```

## Results

| Model    | Accuracy | F1   |
|----------|----------|------|
| Baseline | 0.71     | 0.68 |
| Ours     | 0.84     | 0.82 |

Images go into the `images/` folder:

<!-- ![Training loss](images/loss.png) -->

## Conclusion

> Summarize your findings here.
