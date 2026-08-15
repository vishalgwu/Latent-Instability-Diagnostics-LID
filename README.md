# Latent Instability Diagnostics (LID)
### Pre-Generation Hallucination Detection in Large Language Models

### Independent research project 

---

## Overview

Large language models hallucinate at rates of 15–52% on benchmark tasks. Every production-grade detection method today is **post-hoc**: the error is generated first, then caught.

**LID detects hallucinations 1–2 tokens *before* they are emitted**, by measuring the geometric sensitivity of the model's latent manifold to controlled Gaussian perturbation. 

lagged hallucinated tokens one decoding step pre-emission at 0.71 AUROC on TruthfulQA, beating DoLa, Semantic Entropy, and
Layer-Semantic Dynamics under a unified harness, by scoring latent-manifold sensitivity to Gaussian perturbation of hidden states.
• Held detection cost to 15–20% inference overhead on one consumer GPU against multi-pass baselines needing full re-generation, by
re-projecting perturbed states through a stateless lmheadandquantizingto8 − bit f ordenseper − tokentracing.
• Shipped an installable eval package over all 817 TruthfulQA prompts and 4 methods, every figure regenerable by one command, backed
by a 1,250-line pytest suite gated in GitHub Actions CI.

### Key Properties

| Property | LID | Semantic Entropy | DoLA |
|---|---|---|---|
| Detection timing | **Pre-generation** | Post-generation | Post-generation |
| Inference overhead | **~15–25%** | ~500–1000% | ~10% |
| Creative vs. error distinction | **Yes (I+q dual metric)** | No | No |
| Per-model fine-tuning required | **No** | No | No |

---

## Core Hypothesis

> Hallucinations are preceded by a detectable increase in hidden-state sensitivity to perturbation, characterized by a **simultaneous rise in magnitude divergence I(t)** and a **drop in directional alignment q(t)**. This tipping point is observable at least one token before the first hallucinated token is emitted.

---

## Core Formulas

```
σ_l = α · RMS(h_l)                              # Perturbation scale
I(l,t) = ||h_clean - h_pert||₂ / ||h_clean||₂  # Instability score
q(l,t) = cosine(h_clean, h_pert)                # Directional alignment
Z(l,t) = w_I·I + (1-w_I)·(1-q)                # Composite score
threshold = mean(Z) + 1.5·std(Z)               # Peak detection
```

---

## Repository Structure

```
lid-research/
├── lid/                    # Core LID algorithm
│   ├── perturb.py          # Gaussian noise injection
│   ├── metrics.py          # I, q, Z computation
│   ├── peak.py             # Adaptive peak detection
│   ├── pipeline.py         # End-to-end LID scoring
│   └── layers.py           # Layer selection (importance scoring)
├── baselines/              # 8 reproduced baselines (unified API)
│   ├── base.py             # Abstract BaseDetector class
│   ├── dola/               # DoLA (Chuang et al. ICLR 2024)
│   ├── lsd/                # LSD (arXiv:2510.04933) — most similar prior work
│   ├── ssp/                # SSP (Luo 2025) — closest competitor
│   ├── semantic_entropy/   # Semantic Entropy (Farquhar et al. Nature 2024)
│   ├── entropy/            # Standard entropy baseline
│   ├── inside/             # INSIDE (eigenvalue-based)
│   ├── sep/                # SEP (probe-based)
│   └── iti/                # ITI (Li et al. NeurIPS 2024)
├── data/                   # Data pipeline
│   ├── raw/                # Downloaded datasets (never modified)
│   ├── labeled/            # Human-annotated token labels
│   ├── splits/             # Train/val/test splits (frozen)
│   └── loaders/            # Dataset loader classes
├── evaluation/             # Evaluation harness
│   ├── metrics.py          # AUROC, AUPRC, lead time, FPR
│   ├── benchmark.py        # Full benchmark sweep
│   └── visualization.py    # Trajectory plots, ROC curves
├── intervention/           # Phase 3: temperature-adaptive mitigation
├── configs/                # Hydra configuration system
│   ├── model/              # Model configs (llama-7b, llama-70b, mistral-7b)
│   ├── dataset/            # Dataset configs
│   └── experiment/         # Experiment configs
├── notebooks/              # Jupyter analysis notebooks
├── docs/
│   ├── related-theory/     # 1-page synthesis per priority paper
│   ├── annotation/         # Annotation guidelines
│   ├── baseline-reproduction/ # Fidelity reports per baseline
│   └── weekly-reports/     # Friday advisor check-ins
├── tests/                  # pytest unit tests
├── outputs/                # Results (figures, tables, checkpoints)
├── requirements.txt
├── setup.py
└── INSTALL.md
```

---

## Installation

See [INSTALL.md](INSTALL.md) for full setup instructions.

**Quick start (dev node):**
```bash
git clone <repo>
cd lid-research
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,full]"
pytest tests/ -v   # should pass all unit tests before model load
```

-

