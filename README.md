# Better audio representations are more brain-like — Interactive Dashboard

Static, standalone interactive companion webpage for:

> **Better audio representations are more brain-like: linking model-brain alignment with performance in downstream auditory tasks**  
> Leonardo Pepino, Pablo Riera, Juan Kamienkowski, and Luciana Ferrer

- **Main Code Repository:** https://github.com/mrpep/braindnn
- **Precomputed Results (HuggingFace):** https://huggingface.co/datasets/mrpep/braindnn-results

## Features
- **Leaderboards (Figs. 2, 5, 6, S5):** Interactive ranking of all 36 audio models across NH2015, B2021, CNeuroMod (*Friends*), CV-RSA, 6 auditory components, and HEAREval, with family filtering, noise ceilings, and CSV export.
- **3D Brain Maps (Fig. 4):** Interactive rotatable `fsaverage5` cortical surface maps (mean across models, individual models, or Model A − Model B contrasts) paired with regional rankings and NH2015/B2021 spatial agreement.
- **Correlations & Robustness (Figs. 3, 5, 7, Table 1, Annexes B & G):** Interactive any-vs-any scatter explorer (including log-scale parameter scaling), interactive Table 1 heatmap, and exact One-Model-Per-Family (OMPF, *K* = 2,560) distributions.
- **Pretraining Dynamics (Fig. 8):** EnCodecMAE 0–100k step trajectories across all three datasets, HEAREval checkpoints, and Primary vs. Posterior cortical hierarchy.
- **Controlled Ablations (Annexes A, D, E):** Stimulus-domain stratified alignment, 36×36 spatial agreement & peak-vs-median specificity, and CNeuroMod context-window sweep.

## Deployment (GitHub Pages)
Push this repository to GitHub and enable **Settings → Pages → Deploy from a branch (`main`, `/ (root)`)**. No build step or backend server is required.

## Local Preview
```bash
python3 -m http.server 8000
# Open http://localhost:8000
```
