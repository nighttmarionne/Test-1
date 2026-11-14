# Pneumonia Triage

**Health Track | Team: Vova and Night — full names TBD**  
**Code:** [GitHub](https://github.com/night-marionette/Pneumonia-Triage) · **Demo video:** TBD

**Which chest X-ray should the doctor read first?**

## The problem and our contribution

When one doctor has many chest X-rays waiting, prioritizing suspected pneumonia may help those scans get read sooner. However, a pneumonia scan receiving a low AI score could wait longer than under first-come, first-served ordering.

We extended pneumonia classification into a workflow experiment: **How do model mistakes affect waiting times, and can prioritizing overdue scans reduce delays?** Our simulation is inspired by Baltruschat et al.’s research on AI worklist prioritization.

## What we built

| Component | Purpose |
|---|---|
| **`01_model` — Night** | Fine-tunes ResNet-18, exports test scores and measures classification errors. |
| **`02_queue` — Vova** | Compares four reading-order rules using identical simulated shifts. |
| **Grad-CAM** | Displays regions contributing to the pneumonia score for an example image. |
| **Gradio demo** | Accepts an X-ray and displays normal and pneumonia scores. |

A pneumonia score is **not a measure of clinical urgency or a calibrated clinical probability**.

## Data and model results

We used the public Kaggle **Chest X-Ray Images (Pneumonia)** dataset: pediatric images from children aged 1–5 at Guangzhou Women and Children’s Medical Center. We collected no new patient data.

The original training folder was split into **4,434 training and 782 validation images**. The separate test set contains **624 images: 390 pneumonia and 234 normal**. We fine-tuned an ImageNet-pretrained ResNet-18 using PyTorch.

The uploaded notebook’s saved results, at a **0.5 threshold**, are:

| Measure | Always predict pneumonia | ResNet-18 |
|---|---:|---:|
| Accuracy | 62.5% | **82.2%** |
| Pneumonia recall | 100% | **99.7%** |
| Missed pneumonia scans | 0 | **1 of 390** |
| False alarms | 234 | **110 of 234** |

The model reduces false alarms compared with the baseline, but misses one pneumonia scan. **The queue experiment must use the CSV from this exact model run.**

## Queue experiment

One doctor starts with **30 waiting scans**. Arrival gaps and reading times are exponentially distributed, averaging **5 minutes** and **4.5 minutes**, respectively. Arrivals stop after **480 minutes**, but reading continues until the queue is empty.

We sample test scores with replacement at a base pneumonia share of **25%**. Each of **500 runs** applies every rule to the **same scans, arrival times and reading times**.

| Rule | Next scan selected |
|---|---|
| **FIFO — baseline** | Oldest waiting scan |
| **SCORE** | Highest pneumonia score |
| **SCORE + CAP** | Oldest overdue scan; otherwise highest score |
| **PERFECT — reference** | True pneumonia first; oldest first within each class |

PERFECT uses labels unavailable in practice; it is not a guaranteed optimum for every metric. The cap raises priority rather than guaranteeing a maximum wait.

**Additional tests:** pneumonia shares of **10%, 25% and 60%**, and caps of **30, 60 and 120 minutes**. These are experimental assumptions, not hospital measurements.

Waiting time runs from **arrival to start of reading**. A “missed” scan is true pneumonia with a score below 0.5; it still gets read. The cutoff defines missed cases but does not affect raw-score ordering.

## Queue results — pending verification

Insert verified results below, reporting means and **5th–95th-percentile spreads across runs**.

| Waiting-time measure, minutes | FIFO | SCORE | CAP: 60 | PERFECT |
|---|---:|---:|---:|---:|
| Pneumonia: average | TBD | TBD | TBD | TBD |
| Pneumonia: within-shift 95th percentile | TBD | TBD | TBD | TBD |
| Missed pneumonia: average | TBD | TBD | TBD | TBD |
| Missed pneumonia: within-shift maximum | TBD | TBD | TBD | TBD |
| Normal: average | TBD | TBD | TBD | TBD |

**Shifts containing missed cases:** TBD / 500. Missed-case averages exclude shifts without missed cases. The average within-shift maximum differs from the single worst wait across all runs.

**Cap/share findings and main takeaway:** TBD after verifying the real-data outputs. We do not yet claim that AI ordering or the cap improved waiting times.

## Explainability, limitations and next steps

Grad-CAM uses ResNet-18’s final convolutional-stage block to illustrate regions contributing to the pneumonia score. It does **not** establish disease boundaries or prove the absence of shortcuts. The Gradio demo displays model scores, not a diagnosis.

Key limitations are:

- **Single pediatric hospital:** performance elsewhere, including in adults, is unknown.
- **One original missed scan:** repeated sampling cannot represent diverse model failures.
- **Validation weaknesses:** patient separation is unchecked, and the current validation transform includes random flips.
- **Simplified workflow:** changing reading order does not make the doctor faster or demonstrate better clinical outcomes.

Training uses seed **42**; simulation runs use seeds **0–499**. Because GPU training can vary, we will retain one fixed model and matching CSV.

Next, we will verify the queue results, save model weights and settings, correct validation preprocessing, check patient separation, inspect more Grad-CAM examples and evaluate external data.

## Sources and acknowledgments

- **Data:** [Kaggle dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia); [original Mendeley data](https://doi.org/10.17632/rscbjbr9sj.2), CC BY 4.0; Kermany et al. (2018), *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell.
- **Queue inspiration:** [Baltruschat et al.](https://doi.org/10.1007/s00330-020-07480-7), *Smart chest X-ray worklist prioritization using artificial intelligence: a clinical workflow simulation*, online 2020; journal volume 2021.
- **Model:** He et al., *Deep Residual Learning for Image Recognition*; [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- **Grad-CAM:** [Selvaraju et al. (2017)](https://arxiv.org/abs/1610.02391); [Jacob Gildenblat and contributors’ implementation](https://github.com/jacobgil/pytorch-grad-cam).
- **Software:** PyTorch, torchvision, NumPy, pandas, matplotlib, kagglehub, OpenCV, Pillow and Gradio.
- **AI assistance:** Claude and ChatGPT supported coding, explanations, simulation logic and writing.

**Research prototype—not for clinical use or medical advice.**
