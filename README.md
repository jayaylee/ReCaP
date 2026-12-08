<p align="center">
  <h1 align="center">
    (ReCaP) How Far Should a VLM Rely on the Query?<br>
    Calibrating the Reliability of Query Relevance<br>
    for Visual Token Pruning
    <img src="https://img.shields.io/badge/AAAI-2027-1f6feb.svg" alt="AAAI 2027">
    <a href="https://arxiv.org/abs/2612.10361">
      <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="arXiv">
    </a>
  </h1>
</p>
<p align="center">
  <a href="https://scholar.google.com/citations?hl=ko&user=jrEMx68AAAAJ"><strong>Jaehoon Lee</strong></a> ·
  <a href="https://scholar.google.com/citations?hl=ko&user=hKLerF8AAAAJ"><strong>Mingi Jung</strong></a> ·
  <a href="https://scholar.google.com/citations?user=nShf6cgAAAAJ&hl=ko&oi=sra"><strong>Eunji Kim</strong></a> ·
  <a href="https://scholar.google.com/citations?user=Bphl_fIAAAAJ&hl=ko&oi=sra"><strong>Sungroh Yoon</strong></a>
</p>

<p align="center">
  <img src="assets/recap_teaser.jpg" alt="relevance failure when the target is absent" width="70%">
</p>

<p>
🔥 Visual token pruning speeds up VLMs by keeping only the tokens that matter, and a popular guide is relevance to the query. <strong>But should a model always trust the query?</strong> We find that query relevance is a <strong>double-edged signal</strong>. When the queried content is present, it finds the true evidence. When the content is absent, it <strong>latches onto look-alike cues</strong> and leads the model to hallucinate. Since this failure cannot be foreseen for an individual input, <strong>ReCaP</strong> asks a different question: <strong>how far should a given model rely on the query on average?</strong> ReCaP measures this reliability once per model, without any labels, and balances the query against what is visually salient in the image. On Qwen3-VL-8B, it retains up to <strong>92.0%</strong> of full-token performance while cutting prefill FLOPs by <strong>2.9×</strong>.
</p>

---

## News

- **[2026/12]** 📄 The paper is available on [arXiv](https://arxiv.org/abs/2612.10361).
- **[2026/12]** 🎉 ReCaP is accepted to **AAAI 2027**. Official code is released.

---

# Method

<p align="center">
  <img src="assets/recap_overview.png" alt="ReCaP overview" width="100%">
</p>

## 1. Query Relevance Reliability Calibration

Once per model, ReCaP measures how reliably query relevance points to the visual tokens the model actually uses for its answers. On a small unlabeled calibration set, it estimates each token's influence on the model's own answer with a single backward pass, and scores how well query relevance ranks the most influential tokens. The resulting reliability α needs no labels and no tuning.

## 2. Calibrated Conditional-DPP Token Pruning

At inference, ReCaP weighs query relevance against query-agnostic visual saliency by α, so the query counts only as much as it has proven reliable. A conditional DPP then keeps a diverse and informative subset of visual tokens within the budget.

---

# Results

**Qwen3-VL-8B**, relative performance (Rel.) to the full-token model, averaged over 10 benchmarks (MME, POPE, ScienceQA, MMBench, MMMU, GQA, AI2D, TextVQA, OCRBench, DocVQA):

| Method | 128 tokens | 64 tokens | 32 tokens |
|---|:---:|:---:|:---:|
| FastV | 83.8% | 75.3% | 67.6% |
| DivPrune | 89.4% | 83.7% | 76.7% |
| VisionZip | 90.8% | 83.1% | 76.3% |
| VisPruner | 91.7% | 85.1% | 77.8% |
| CDPruner | 89.5% | 84.8% | 79.8% |
| **ReCaP** | **92.0%** | **87.1%** | **81.9%** |

---

# Qualitative Visualization

![ReCaP Qualitative](assets/recap_qualitative.jpg)

Relying on a single signal fails in complementary ways. Query relevance alone misses implicit visual clues, while saliency alone is drawn to prominent distractors. By balancing the two, ReCaP keeps the tokens needed for the correct answer.

---

# Repository Structure

```
ReCaP/
├── recap/          # method (selection, relevance/saliency scoring, Qwen3-VL integration)
├── calibration/    # α calibration and the released per-model statistics
├── recap_lmms/     # lmms-eval plugin
├── scripts/        # evaluation and result aggregation
└── assets/
```

This release covers **Qwen3-VL-8B** and **Qwen3-VL-4B**.

---

# Installation

```bash
git clone https://github.com/jayaylee/ReCaP.git
cd ReCaP
conda create -n recap python=3.10 -y
conda activate recap
pip install -r requirements.txt
pip install -e .
```

---

# Calibration

```bash
python calibration/dump_utility.py --model qwen3vl-8b --out calib_8b.json
python calibration/compute_alpha.py calib_8b.json
```

The released values (Qwen3-VL-8B: 0.5633, Qwen3-VL-4B: 0.6394) come from the runs in `calibration/reference/`.

---

# Evaluation

```bash
bash scripts/eval.sh qwen3vl-8b pope        # full-token baseline
bash scripts/eval.sh qwen3vl-8b pope 64     # ReCaP, 64 visual tokens
```

To reproduce the full table:

```bash
for t in mme pope scienceqa_img mmbench_en_dev mmmu_val gqa ai2d textvqa_val_ocr ocrbench docvqa_val; do
  for b in full 128 64 32; do bash scripts/eval.sh qwen3vl-8b "$t" "$b"; done
done
python scripts/aggregate.py results/qwen3vl-8b
```

MMBench is scored by lmms-eval's GPT judge and requires `OPENAI_API_KEY`.

---

# Citation

```bibtex
@inproceedings{lee2027recap,
  title     = {How Far Should a VLM Rely on the Query? Calibrating the Reliability of Query Relevance for Visual Token Pruning},
  author    = {Lee, Jaehoon and Jung, Mingi and Kim, Eunji and Yoon, Sungroh},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

# Acknowledgements

This project builds upon [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), [CDPruner](https://github.com/Theia-4869/CDPruner), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), and [fast-map-dpp](https://github.com/laming-chen/fast-map-dpp). We thank the authors for their great work. Files adapted from lmms-eval remain under its MIT license (`recap_lmms/LICENSE-lmms-eval`).

---

# License

This project is licensed under the **Apache License 2.0**.

---

# Contact

For questions or collaboration, please open an [issue](https://github.com/jayaylee/ReCaP/issues).

---

⭐ **If you find this repository helpful, please consider giving it a star!**
