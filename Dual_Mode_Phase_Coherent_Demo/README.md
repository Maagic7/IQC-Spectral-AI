# PbFw_Module_IQCML — Dual-Mode Complex Chirp-Gabor Neural Network in PureBasic (AVX2 / SoA)

A zero-dependency, **Structure-of-Arrays (SoA)** neural sequence architecture written in pure PureBasic with **32-byte aligned SIMD buffers** and **256-bit AVX2 C-Backend vector intrinsics**.

Instead of static matrix multiplications or quadratic attention caches, **IQCML (Interference Quantum-Inspired Chirp-Modulated Learning)** models sequences using damped, frequency-modulated **complex Chirp-Gabor resonators** trained via exact **Truncated Backpropagation Through Time (T-BPTT)** with **Wirtinger calculus** and **Adam**.

---

## Key Features

- **Zero External Dependencies:** Pure PureBasic (`6.10+` x64 C-Backend recommended) with automatic scalar fallback for ASM/x86 targets.
- **Dual-Mode Residual Stream:**
  - `#IQCML_Mode_PhaseCoherent` (`0` — Default): Propagates full complex vectors ($\text{Re} + i\,\text{Im}$) and complex cross-cell phase interference ($I_c = A_c \cdot A_{c+1}^*$) across all layers and into a phase-sensitive readout.
  - `#IQCML_Mode_Envelope` (`1`): Extracts phase-invariant unit-phasor demodulation (`mixVal`), real beat interference (`interRe`), and centered amplitude envelopes ($\tanh(\vert{}z\vert{}) - 0.5$) at layer boundaries.
- **Hierarchical Frequency Specialization:**
  - **Layer 0 (Syntax / Transient):** High carrier frequencies (`0.15 .. 1.95 rad/step`) and fast decay (`0.65 .. 0.92`) to capture local tokens, brackets, and rapid transitions.
  - **Layer 1+ (Context / Bridge):** Low carrier frequencies (`0.005 .. 0.355 rad/step`) and slow decay (`0.92 .. 0.994`) with cross-channel routing (`(c + l * 7) % dModel`) to retain long-range structure.
- **Live Cluster Surgery:** Branchless `activeMask` array enables muting individual frequency clusters in real time during inference for X-ray interpretability.
- **Compact Binary Persistence:** Built-in `SaveIQCMLModel()` / `LoadIQCMLModel()` serializes full network weights, oscillator parameters, and `streamMode` into a self-contained binary file (`442 KB`).


---

## Dual-Mode Benchmark & Showcase Results

Tested on the **PB-Forum Multi-Domain Showcase** (`dModel=48`, 2 layers × 128 cells, 4 clusters/layer, 440-byte mixed English prose + PureBasic code corpus + 4 sub-sections, `lr=0.0045` with `0.995` decay):

| Stream Mode | Epoch 50 | Epoch 100 | Epoch 150 | Generalization (`CalcAvg`) | Cluster Surgery (Layer 0 Muted) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`#IQCML_Mode_PhaseCoherent`** | `6,000 ms` (`Loss: 0.0232`) | **`10,286 ms` (`Loss: 0.0039`)** | **`14,421 ms` (`Loss: 0.0015`)** | **100% Exact** (`Protected res.f = (a + b) * 0.5`) | **Graceful fallback** to `Protected res.f = a + b` |
| **`#IQCML_Mode_Envelope`** | `10,227 ms` (`Loss: 1.3742`) | `17,937 ms` (`Loss: 0.3895`) | `24,962 ms` (`Loss: 0.2763`) | Near-exact (`Protectedrres..f ...`) | Syntax degradation under cluster ablation |
| *Legacy AoS ASM Baseline* | ~`12,600 ms` (`Loss: 0.1061`) | ~`21,000 ms` (`Loss: 0.0980`) | ~`31,600 ms` (`Loss: 0.1010`) | Exact (at 300 epochs / `63,308 ms`) | Syntax degradation |

*(Measured on x64 CPU with PureBasic C-Backend and `-O3 -march=native -mavx2` compiler flags.)*

---

## Scientific & Architectural Significance

The empirical comparison between `#IQCML_Mode_PhaseCoherent` and `#IQCML_Mode_Envelope` demonstrates three key findings for complex-valued sequence modeling:

1. **Phase Coherence Enhances — Rather Than Hurts — Symbolic & Code Generalization:**
   When combined with **complex cross-cell phase interference** ($I_c = A_c \cdot A_{c+1}^*$, which encodes *relative phase shift* $\Delta\varphi = \varphi_c - \varphi_{c+1}$ independent of absolute time drift) and **hierarchical multi-scale decay** across layers, preserving full complex phase across layers converges **~1.7× faster** and reaches **180× lower loss (`0.0015` vs `0.2763`)** than stripping phase into real envelopes.
2. **Graceful Functional Degradation Under Cluster Surgery:**
   In `#IQCML_Mode_PhaseCoherent`, muting the high-frequency cluster in Layer 0 does not collapse syntax into random tokens; instead, the model cleanly falls back from the specialized average expression `(a + b) * 0.5` to the simpler base addition `a + b` while keeping indentation and `ProcedureReturn` intact.
3. **CPU L1/L2 Cache vs. GPU Efficiency for Compact Recurrent Models:**
   Because recurrent oscillator states depend sequentially on $z[t-1]$ and the entire model (`442 KB`) resides permanently inside the CPU L2 cache, 32-byte aligned AVX2 vectorization executes 150 multi-section epochs in **14.4 seconds** without PCIe transfer or kernel-launch overhead.

---

## Quick Start

### Compiler Settings (PureBasic IDE)
1. Set **Compiler Options → Compiler Executable** to **PureBasic x64 (C Backend)**.
2. Enable optimizer flags (`-O3 -mavx2`) in your C-Backend configuration for full 8-wide SIMD throughput.

### Minimal Usage Example
```purebasic
XIncludeFile "PbFw_HeaderSection_C_IQCML.pbi"
XIncludeFile "PbfW_Module_IQCML.pb"

OpenConsole()

; Create a 2-layer Phase-Coherent network (dModel=48, 128 cells/layer, 4 clusters/layer)
Define *net.IQCML::TIQCMLNet = IQCML::CreateIQCMLNet(48, 2, 128, 4, 512, 0.0045, IQCML::#IQCML_Mode_PhaseCoherent)

Define corpus\$ = "Procedure.f MixVal(a.f, b.f)" + #LF\$ +
                 "  Protected res.f = (a + b) * 0.5" + #LF\$ +
                 "  ProcedureReturn res" + #LF\$ +
                 "EndProcedure"

Define ep.i, loss.f, lr.f = 0.0045
For ep = 1 To 150
  loss = IQCML::TrainTextIQCML(*net, corpus\$, lr)
  lr * 0.995
Next

; Generalize to an unseen procedure name
PrintN(IQCML::GenerateIQCML(*net, "Procedure.f CalcAvg(a.f, b.f)", 120, 0.0, "EndProcedure"))

; Save & free
IQCML::SaveIQCMLModel(*net, "iqcml_model.iqml")
IQCML::FreeIQCMLNet(*net)
```

### Direct Complex Signal & DSP Mode (No Byte Embeddings)
Feed continuous complex frames ($\text{Re} + i\,\text{Im} \in \mathbb{C}^{d_{\text{model}}}$, such as FFT bins, Hilbert analytic signals, or I/Q samples) directly into the resonators:

```purebasic
; Train frame-to-frame complex waveform prediction (MSE + Wirtinger T-BPTT)
loss = IQCML::TrainComplexSequenceIQCML(*net, *seqRe, *seqIm, numFrames, 0.004)

; Single-step real-time inference
IQCML::StepIQCMLComplex(*net, *frameInRe, *frameInIm, -1, *frameOutRe, *frameOutIm)
```


---

## Repository Files

- `PbFw_HeaderSection_C_IQCML.pbi` — 256-bit AVX2 SIMD kernels (`avx_iqc_step_oscillators`, `avx_iqc_modtanh`, `avx_iqc_interference`, `avx_iqc_cdot`, `avx_iqc_rdot`, `avx_iqc_cmac_conj_vec`, `avx_iqc_rmac_vec`, `avx_iqc_adam_step`).
- `PbfW_Module_IQCML.pb` — Core Dual-Mode SoA network lifecycle, T-BPTT Wirtinger backward pass, Adam optimizer, binary persistence, and `RunTest_ForumShowcase()`.
