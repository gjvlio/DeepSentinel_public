# DeepSentinel: A Multimodal Deepfake Detection Framework Leveraging Bilinear Pooling and Emotion Mismatch

> **Undergraduate Thesis — BS in Computer Science**  
> College of Computer and Information Sciences, Polytechnic University of the Philippines (May 2026)  
> **Authors:** Shikina Y. Cabral, John Christian B. Caparas, Matan John B. Exconde, and Geuel John D. Rivera

> **Intellectual Property Notice:** This is the **public showcase repository** containing the verified experimental results, 300 DPI publication figures, architecture diagrams, and evaluation summary CSVs from our thesis. The proprietary source code, training pipelines, web application, and trained model weights are kept private. See [LICENSE](LICENSE) (`All Rights Reserved`).

---

## Overview

Modern generative deepfakes increasingly smooth out low-level pixel blending artifacts, causing conventional spatial-only detectors to collapse on unseen media. **DeepSentinel** approaches deepfake detection at the **behavioral and affective level**: genuine human communication exhibits natural emotional synchrony across voice prosody, spoken words, and facial micro-expressions, whereas decoupled audio-visual deepfake pipelines (such as FaceSwap + Wav2Lip or FSGAN + Wav2Lip) introduce measurable cross-modal emotional discordance.

### Key Architectural Highlights
- **Tri-Modal Affective Encoders:** Wav2Vec 2.0 (acoustic prosody), Whisper + BERT (linguistic semantics), and ViT-Base + Temporal GRU (facial expressions across keyframes).
- **Compact Bilinear Pooling (CBP) & 299-D Hybrid Bottleneck:** Approximates 1.18M cross-modal interactions into an 8,192-D Tensor Sketch projected to 256-D, fused with the 36-D Emotion Co-Occurrence Matrix ($P_A \otimes P_B$), 6-D Cross-Modal Emotional Discrepancy Vector ($\Delta = |P_A - P_B|$), and 1-D Auxiliary Sarcasm Probability ($P_{\text{sarc}}$).
- **Auxiliary Sarcasm Safeguard:** Explicitly models intentional rhetorical incongruity (sarcasm/irony) trained on MUStARD to distinguish human sarcasm from synthetic emotional mismatch.
- **Speaker-Disjoint Micro-Rate Adaptation:** Calibrates to in-the-wild YouTube microphone and codec channel shifts using 300 speaker-disjoint clips (`Celebrity Set A`) with zero identity overlap against the 700-clip evaluation cohort (`Celebrity Set B`).
- **5-Tier Forensic Confidence Spectrum:** Replaces opaque binary cutoffs with calibrated risk tiers (`0%–30%`, `31%–49%`, `50%`, `51%–69%`, `70%–100%`).

![DeepSentinel System Architecture](assets/complete_system_architecture.svg)

---

## Verified Experimental Results

### RQ1 & RQ2 — Unimodal Emotion Recognition (Real CREMA-D, $N = 738$ Unseen Speakers)

| Emotion Branch | Accuracy | Correct / Total | Macro Precision | Macro Recall | Macro F1 | vs. CREMA-D Human Raters (Cao et al., 2014) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Emotion Head A (Audio-Text)** | **68.97%** | 509 / 738 | 71.55% | 69.07% | **0.6953** | **+28.07 pp** (vs. 40.90% human audio) |
| **Emotion Head B (Visual)** | **62.47%** | 461 / 738 | 66.95% | 61.62% | **0.6043** | **+4.27 pp** (vs. 58.20% human visual) |

Both heads score nearly 4× above the 16.67% 6-class random baseline and exhibit strong **cross-modal complementarity**: Audio Head A dominates on **Neutral (0.794)**, **Angry (0.783)**, and **Sad (0.589)**, while Visual Head B dominates on **Happy (0.866)** and **Disgust (0.821)**.

![Head A vs Head B Per-Class F1 Comparison](assets/figures/figure_table5_emotion_per_class_comparison.png)

![DeepSentinel vs CREMA-D Human Raters](assets/figures/figure_rq1_rq2_vs_human_baseline.png)

---

### RQ3 — Multimodal Deepfake Detection Benchmark (FakeAVCeleb v1.2, $N = 700$, $\tau = 0.50$)

| Framework / Architecture | Modality / Basis | AUC-ROC | Accuracy | Paired DeLong Test vs. DeepSentinel |
| :--- | :--- | :---: | :---: | :---: |
| **DeepSentinel (Ours)** | **Affect-Bilinear Cross-Attention (Audio + Video + Text)** | **0.8749** | **79.71%** | **Reference** |
| ACE-Net (Yu et al., 2025) | Cross-Attention Multimodal Baseline | 0.6417 | 60.29% | $z = 10.07,\ p < 0.0001^*$ |
| MesoNet-4 (Afchar et al., 2018) | Visual Spatial CNN | 0.5389 | 52.00% | $z = 13.21,\ p < 0.0001^*$ |
| LipForensics (Haliassos et al., 2021) | Spatiotemporal Viseme / Lip Sync | 0.5132 | 52.00% | $z = 14.46,\ p < 0.0001^*$ |
| XceptionNet (Chollet, 2017) | Visual Spatial Deep CNN | 0.5002 | 50.57% | $z = 14.96,\ p < 0.0001^*$ |
| Multimodal ResNet-AV | Audio-Visual Concatenation | 0.4629 | 46.14% | $z = 15.88,\ p < 0.0001^*$ |

- **Confusion Matrix ($N = 700$, $\tau = 0.50$):** `TP = 290`, `FP = 82`, `TN = 268`, `FN = 60` | Precision: **77.96%** | Recall: **82.86%** | Specificity: **76.57%** | F1-Score: **0.8033** | MCC: **+0.5955**
- **2,000-Iteration Paired Bootstrap 95% CI:** Point AUC **0.8749** | 95% CI **`[0.8478, 0.8992]`** | SE = **0.0133** | Win rate vs. ACE-Net: **100.00%** across all 2,000 resamples
- **Compound Attack Superiority:** **97.10%** on `FSGAN-Wav2Lip` (`67/69`) and **96.55%** on `Faceswap-Wav2Lip` (`56/58`)
- **5-Tier Forensic Confidence Spectrum:** **88.29%** of clips (`618/700`) fall into decisive High-Confidence bands (`0%–30%` and `70%–100%`) at **83.17%** decision purity, with only **0.57%** (`4/700`) at the exact `50%` midpoint tie

![Multi-Model ROC Curves on FakeAVCeleb](assets/figures/comparative_roc_curves.png)

![Per-Manipulation Attack Breakdown](assets/figures/comparative_method_breakdown.png)

![2,000-Iteration Bootstrap AUC Distribution](assets/figures/figure_table2_bootstrap_auc.png)

![5-Tier Forensic Confidence Stratification](assets/figures/figure_table8_forensic_confidence_tiers.png)

---

### RQ4 — Auxiliary Sarcasm Safeguard (MUStARD, $\tau = 0.50$)

| MUStARD Evaluation Cohort | TP | FP | TN | FN | Precision | Recall | Specificity | Accuracy | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unseen 10% Held-Out Split ($N = 51$)** | 21 | 11 | 8 | 11 | 65.62% | 65.62% | 42.11% | **56.86%** | **0.6562** | **0.7007** |
| **Full Corpus Diagnostic ($N = 690$)** | 304 | 50 | 295 | 41 | 85.88% | 88.12% | 85.51% | **86.81%** | **0.8698** | **0.9413** |

![Sarcasm Head Confusion Matrix](assets/figures/figure_rq4_sarcasm_confusion_matrix.png)

---

## Repository Contents

- `assets/` — System architecture diagrams (`*.svg`) and 300 DPI publication figures (`assets/figures/*.png`)
- `results/` — Verified summary & raw-score evaluation CSVs (`CREMA-D N=738`, `FakeAVCeleb N=700`, `Bootstrap B=2,000`, `MUStARD N=51`)
- `LICENSE` — All Rights Reserved copyright notice

## Citation

```bibtex
@thesis{cabral2026deepsentinel,
  title     = {A Multimodal Deepfake Detection Framework Leveraging Bilinear Pooling and Emotion Mismatch},
  author    = {Cabral, Shikina Y. and Caparas, John Christian B. and Exconde, Matan John B. and Rivera, Geuel John D.},
  year      = {2026},
  school    = {Polytechnic University of the Philippines, College of Computer and Information Sciences}
}
```
