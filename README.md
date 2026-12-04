<div align="center">

# Why Reconstruction Hurts Driving: Minimal Sufficient World-Action Models via Action-Sensitive Bisimulation Flow Matching

**Jianxun Cui**<sup>1,2,&dagger;</sup>, **Ping Wu**<sup>3</sup>, **Tianhao Yang**<sup>4,2</sup>, **Xiaoji Zhou**<sup>5</sup>, **Shen Zhang**<sup>1,2</sup>, **Jiabao Zhang**<sup>4,2</sup>

<sup>1</sup>School of Transportation Science and Engineering, Harbin Institute of Technology &nbsp;&bull;&nbsp;
<sup>2</sup>Chongqing Research Institute of HIT<br>
<sup>3</sup>Chongqing Changan Automobile Co., Ltd. &nbsp;&bull;&nbsp;
<sup>4</sup>Faculty of Computing, Harbin Institute of Technology<br>
<sup>5</sup>China Automotive Engineering Research Institute Co., Ltd. (CAERI)<br>
<sup>&dagger;</sup>Corresponding Author: `cuijianxun@hit.edu.cn`

<p>
  <a href="https://arxiv.org/abs/2612.05187"><img src="https://img.shields.io/badge/arXiv-2612.05187-b31b1b.svg?style=flat-square" alt="arXiv"></a>
  <a href="https://cuijianxun.github.io/MinSu-WAM/"><img src="https://img.shields.io/badge/Project-Page-1f6feb.svg?style=flat-square" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/Inference-322%20Hz%20(3.11ms)-0ea5e9.svg?style=flat-square" alt="322 Hz">
  <img src="https://img.shields.io/badge/Params-1.56M%20(Decoder--Free)-6366f1.svg?style=flat-square" alt="1.56M Params">
</p>

</div>

---

## News
- **[2026-12]** Preprint released on arXiv ([arXiv:2612.05187](https://arxiv.org/abs/2612.05187)), academic [Project Page](https://cuijianxun.github.io/MinSu-WAM/) launched, and core training/evaluation code released under `src/`.

---

## TL;DR

**Why do driving world models with lower future reconstruction error often crash more in closed-loop driving?**

1. **Real-World 3D Audit (Occ3D-nuScenes, 850 scenes / 5,100 frames):** **73.80%** of frame-to-frame 3D temporal change energy and **63.37%** of non-free semantic entropy come from *exogenous background* (`vegetation`, `manmade`, `terrain`, etc.), whereas dynamic traffic agents occupy only **5.53%** of camera-visible voxels and **8.48%** of temporal transitions.
2. **Formal Theory (Exogenous-Endogenous Block MDP):**
   - **Theorem 1 (CFM Variance Inflation):** Generative observation reconstruction induces exogenous mutual information that *strictly inflates* Conditional Flow Matching (CFM) action velocity variance.
   - **Theorem 2 (Exogenous-Invariant Suboptimality):** Contracting the latent space via our **Action-Sensitive Bisimulation Metric (ASBM)** yields a closed-loop suboptimality bound independent of exogenous background dimension and entropy.
3. **MinSu-WAM (1.56M Params, 322 Hz, Zero Pixel Decoding):** Replaces pixel/voxel reconstruction with visual-ego decoupling, smooth-L1 ASBM contraction, deterministic information bottleneck regularization, **live 2-step decoupled residual rectified-flow latent dynamics**, and zero-initialized residual world guidance.

---

## Architecture Overview

<p align="center">
  <img src="docs/assets/fig1_architecture.png" width="96%" alt="MinSu-WAM Architecture">
</p>

**Key design principles of MinSu-WAM:**
- **Visual-Ego Decoupling:** Noiseless ego kinematics take a lossless endogenous bypass $e_t \in \mathbb{R}^{64}$, preserving steering sign, heading error, speed, and navigation intent.
- **ASBM + Deterministic IB Contraction (Visual Only):** Smooth-L1 bisimulation contraction weighted by safety cost and analytical action-value sensitivity $g_t = \nabla_a(\hat{r}_t - \alpha \hat{c}_t)$ annihilates exogenous visual clutter while sharpening collision boundaries—with zero stochastic sampling mismatch.
- **Live Decoupled Residual Latent Flow + Zero-Init World Guidance:** Residual rectified flow $v_\omega$ is trained cleanly on $\mathrm{sg}(z_t)$ and executed live via a 2-step Euler ODE at inference, feeding a zero-initialized projection $M_{\mathrm{world}}^{(0)} = \mathbf{0}$ into a 6-step Euler ODE action flow expert running at **3.11 ms/step (322 Hz)**.

---

## Key Experimental Results

### 1. Real-World 3D Capacity Audit & Closed-Loop Reconstruction Paradox

<p align="center">
  <img src="docs/assets/fig2_diagnostic.png" width="96%" alt="Occ3D-nuScenes Audit and MetaDrive Diagnostic Sweep">
</p>

- On **Occ3D-nuScenes (850 scenes)**, **73.80%** of temporal 3D voxel change energy is driving-irrelevant background.
- On **MetaDrive**, sweeping pixel reconstruction weight $\lambda_{\mathrm{rec}}$ reduces validation pixel MSE by **18.4&times;** while degrading closed-loop Route Completion by up to **11.3 percentage points**.

---

### 2. Fair 5-Seed Closed-Loop MetaDrive Benchmark under Exogenous Shifts (L0–L3)

Evaluated over **5 seeds &times; 25 unseen scenarios &times; 4 exogenous distractor levels = 3,000 episodes** (500 episodes/method), with strictly identical residual fusion $M_{\mathrm{world}}$ across all WAMs and paired scenario-level Wilcoxon tests.

| Method | Params (M) | Latency (ms) | Overall RC (%) &uarr; | Overall SR (%) &uarr; | L0 Clean (RC / SR / CR&darr;) | L1 Static (RC / SR) | L2 Dynamic (RC / SR) | L3 Chaos (RC / SR) | Paired &Delta;RC vs. MinSu (Wilcoxon $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BC-Flow (No WM, ref.) | 1.36 | 2.46 | 62.3 &plusmn; 4.5 | 31.4 &plusmn; 6.5 | 70.9 / 41.6 / 34.4 | 53.5 / 21.6 | 60.9 / 29.6 | 64.1 / 32.8 | -3.38% ($p=0.0012$) |
| Pixel-WAM | 2.14 | 2.59 | 52.2 &plusmn; 5.4 | 20.4 &plusmn; 5.5 | 65.0 / 32.0 / 48.8 | 42.9 / 9.6 | 45.6 / 13.6 | 55.1 / 26.4 | **+6.78%** ($p < 10^{-5}$) |
| L2-Latent-WAM | 1.45 | 2.51 | 53.3 &plusmn; 6.5 | 19.4 &plusmn; 10.5 | 66.7 / 32.8 / **40.0** | 46.9 / 12.0 | 47.6 / 16.8 | 52.1 / 16.0 | **+5.64%** ($p < 10^{-5}$) |
| VIB-WAM | 1.45 | 2.59 | 54.1 &plusmn; 1.4 | 19.2 &plusmn; 3.3 | 61.3 / 28.8 / 50.4 | 49.8 / 8.0 | 50.5 / 19.2 | 54.6 / 20.8 | **+4.87%** ($p = 0.0005$) |
| DBC-WAM | 1.45 | 2.57 | 49.5 &plusmn; 8.6 | 14.4 &plusmn; 9.7 | 56.5 / 21.6 / 52.8 | 47.5 / 12.0 | 44.2 / 8.8 | 49.8 / 15.2 | **+9.45%** ($p < 10^{-10}$) |
| **MinSu-WAM (Ours)** | **1.56** | **3.11** | **59.0 &plusmn; 5.1** | **25.6 &plusmn; 10.9** | **69.0** / **36.8** / **40.0** | **53.5** / **19.2** | **55.5** / **23.2** | **57.8** / **23.2** | **#1 WAM on every level** |

<p align="center">
  <img src="docs/assets/fig3_closed_loop_stress.png" width="96%" alt="Closed-Loop Stress Test">
</p>

---

### 3. Fair Real-World Occ3D-nuScenes Probing & Matched 5-Seed Ablations

| Method | FG mIoU (Clean) &uarr; | FG mIoU (OOD-BG) &uarr; | OOD Drop &darr; | BG Leak IoU &darr; | Latent Shift &darr; | FG Grad Share &uarr; |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full-Recon WM | **0.1803** &plusmn; 0.0012 | 0.1709 | 0.0095 | 0.2960 | 0.6183 | 51.30% |
| L2-Latent WM | 0.1700 &plusmn; 0.0005 | 0.1619 | 0.0082 | **0.0582** | 0.3398 | 53.00% |
| VIB-Latent WM | 0.1773 &plusmn; 0.0002 | **0.1725** | 0.0048 | 0.1811 | **0.1836** | 51.86% |
| **MinSu-WM (Ours)** | 0.1621 &plusmn; 0.0032 | 0.1604 | **0.0017** (**5.6&times; lower**) | 0.1502 | 0.1940 (**3.2&times; lower**) | **63.44%** |

<p align="center">
  <img src="docs/assets/fig4_probing_ablation.png" width="96%" alt="Occ3D-nuScenes Probing and Ablations">
</p>

---

### 4. Direct 5-Seed Empirical Verification of Theorem 1 & ODE Efficiency

<p align="center">
  <img src="docs/assets/fig5_theory_ode.png" width="96%" alt="Theorem 1 Empirical Verification and ODE Sweep">
</p>

- **2.29&times; lower CFM velocity variance** (`3.54e-3` vs `8.09e-3` for `Pixel-WAM`; **2.43&times; lower** under L2 dynamic shift).
- **1.55&times; lower 2D PCA latent shift** under L0 &rarr; L2 shift (`0.71` vs `1.10`) and **3.68&times; lower relative latent drift** vs. `L2-Latent-WAM`.
- **6-step Action ODE + 2-step Latent Flow ODE** runs at **3.11 ms/step (322 Hz)** on a single GPU.

---

## Repository Structure
- `src/models.py`: MinSu-WAM & all 5 baselines (Visual-Ego decoupling, Smooth-L1 ASBM, live 2-step rectified-flow latent dynamics, shared zero-init `M_world`, 6-step CFM action expert).
- `src/distractors.py`: Controlled L0–L3 exogenous background distractor suite (including structured 8&times;8 spatiotemporal L3 clutter).
- `src/train.py` & `src/eval_closed_loop.py`: Multi-seed MetaDrive training and closed-loop evaluation with per-scenario logging.
- `src/exp4_occ3d_probing.py`: Fair real-world Occ3D-nuScenes representation probing (equal 1.0&times; foreground supervision).
- `docs/`: Standalone GitHub Pages academic [Project Page](https://cuijianxun.github.io/MinSu-WAM/).

---

## Citation

```bibtex
@article{cui2026minsuwam,
  title={Why Reconstruction Hurts Driving: Minimal Sufficient World-Action Models via Action-Sensitive Bisimulation Flow Matching},
  author={Cui, Jianxun and Wu, Ping and Yang, Tianhao and Zhou, Xiaoji and Zhang, Shen and Zhang, Jiabao},
  journal={arXiv preprint arXiv:2612.05187},
  year={2026}
}
```
