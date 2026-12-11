# Grokking-mod-97.
Grokking: When Neural Networks Transition from Memorisation to True Generalisation in modular arithmetic.
```markdown
# Grokking & Double Descent Replication

This repository contains a PyTorch implementation replicating the core findings of the paper [**"Grokking: Generalization beyond overfitting on small algorithmic datasets"**](https://arxiv.org/abs/2201.02177) (Power et al., 2022). It demonstrates how neural networks can suddenly transition from memorization to perfect generalization long after training accuracy has saturated.

## 📊 Results Summary

Training a small, 2-layer decoder-only Transformer on modular division ($x / y \pmod{97}$) with a 50% training fraction yielded the following phases:

* **Step 354 — Memorization:** Training accuracy reached **99.5%**, while validation accuracy hovered near chance (**1.5%**).
* **Step 354 to ~1400 — The Plateau:** Training accuracy saturated at 100%, but validation accuracy remained low as the model struggled to generalize.
* **Step 1875 — Grokking:** Validation accuracy suddenly spiked to **99.8%** (generalizing **5x** later than initial memorization).
* **Double Descent:** Validation loss decreased early on, spiked up during the overfitting/memorization phase (peaking at **6.11** around step 815), and eventually collapsed down to **0.0166** as the model generalized.

### Metrics Log

| Metric | Value | Step |
| :--- | :---: | :---: |
| **99% Train Accuracy** | $99.5\%$ | 354 |
| **Peak Validation Loss** | 6.11 | 815 |
| **99% Val Accuracy** | $99.8\%$ | 1875 |
| **Final Validation Loss** | 0.0166 | 4875 |

---

## 🛠️ Usage

All necessary libraries (`torch`, `numpy`, `matplotlib`) are standard in most modern ML environments.

### Running the Code
```bash
python grokking-mod-97.py
```

Hyperparameter Customization
You can tweak parameters directly in the Config class to observe different optimization behaviors:

Lower the weight_decay (e.g., 0.1 or 0.0) to witness a much longer delay before generalization happens.
Lower train_frac (e.g., 0.3) to see how less training data increases the difficulty and timeline of the generalization leap.
Change the target operation to alternative algebra tasks such as addition, subtraction, or permutation groups.
