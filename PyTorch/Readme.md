# PyTorch Reference Port: IQCML v2 (Phase-Coherent Chirp-Gabor Neural Network)

This directory contains **`PyTroch_IQCML_V2_port.py`**, a standalone PyTorch reference implementation of the **IQCML v2 (Interference Quantum-Inspired Chirp-Modulated Learning)** sequence architecture originally developed in PureBasic with 256-bit AVX2 SIMD intrinsics (`PbfW_Module_IQCML.pb`).

It is designed to make the **Spectral Phase Algebra**, **Cross-Cell Phase Interference**, and **Block-Diagonal Sub-Band Isolation** directly accessible for rapid experimentation on CPUs, CUDA GPUs, or Google Colab.

---

## Quick Start

### 1. Requirements
* Python 3.9+
* PyTorch 2.0+ (`torch.complex64` & Wirtinger `autograd` support)

```bash
pip install torch
```

### 2. Run the Built-In A/B Showcase Benchmark
Execute the script directly to run the comparative benchmark between **Dense Full Wiring (`sub_band_mode=False`)** and **Block-Diagonal Sub-Band Isolation (`sub_band_mode=True`)** on a multi-domain corpus (Natural Language + PureBasic Code) including zero-shot generalization onto the unseen function `CalcAvg`:

```bash
python PyTroch_IQCML_V2_port.py
```

---

## Architecture Highlights & Equivalence to PureBasic AVX2

Every component in `PyTroch_IQCML_V2_port.py` maps 1:1 to the signal-theoretic C/AVX2 engine:

| Feature | PureBasic AVX2 (`PbfW_Module_IQCML.pb`) | PyTorch Port (`PyTroch_IQCML_V2_port.py`) |
| :--- | :--- | :--- |
| **Complex State Representation** | Split SoA Float32 buffers (`*zRe`, `*zIm`) | Native `torch.complex64` tensors |
| **Phase-Preserving Activation** | `avx_iqc_modtanh` | `mod_tanh(z) = z * tanh(|z|) / |z|` |
| **Cross-Cell Phase Interference** | `I_c = Act[c] * conj(Act[next])` | Circular intra-cluster `torch.roll` + `torch.conj` |
| **Sub-Band Isolation (`-75%` wiring)** | Block-diagonal slice offsets in `StepLayerSoA` | Compact `[num_clusters, band_width, clu_size]` `einsum` |
| **Dual-Mode Switch** | `#IQCML_Mode_PhaseCoherent` / `#IQCML_Mode_Envelope` | `IQCML_MODE_PHASE_COHERENT` / `IQCML_MODE_ENVELOPE` |
| **Live Cluster Surgery** | `MuteClusterIQCML()` via `activeMask` | `model.mute_cluster(layer_idx, cluster_idx, True)` |
| **Continuous Signal Interface** | `StepIQCMLComplex()` | `model.forward_complex(seq_complex)` |

---

## Usage Examples

### Sequence Generation & Live Sub-Band Surgery
```python
import torch
from PyTroch_IQCML_V2_port import IQCMLNet, IQCML_MODE_PHASE_COHERENT

model = IQCMLNet(
    d_model=48,
    num_layers=2,
    cells_per_layer=128,
    clusters_per_layer=4,
    stream_mode=IQCML_MODE_PHASE_COHERENT,
    sub_band_mode=True,
)

# Autoregressive generation
output = model.generate("Procedure.f CalcAvg(a.f, b.f)", max_new_tokens=100, temperature=0.0)
print(output)

# Live interpretability surgery: mute Layer 0, Cluster 0 (High-Frequency syntax carrier)
model.mute_cluster(layer_idx=0, cluster_idx=0, mute_state=True)
print(model.generate("Procedure.f CalcAvg(a.f, b.f)", max_new_tokens=100, temperature=0.0))
```

### Direct Complex Signal Processing (FFT / Hilbert / I-Q Streams)
```python
# Feed continuous complex frames [batch, time_steps, d_model] directly without byte embeddings
iq_stream = torch.randn(4, 64, 48, dtype=torch.complex64)
out_stream, final_states = model.forward_complex(iq_stream)
```

---

## Performance Note: PureBasic AVX2 vs. PyTorch
* **Small Models / Single-Sequence Latency (`d_model=48`, `2x128` cells):** The zero-dependency PureBasic C/AVX2 engine keeps the entire ~442 KB network inside the CPU L2 cache and avoids Python per-step dispatch overhead, making it significantly faster on CPU for small batch sizes.
* **Large Batches / GPU Scaling (`batch_size >= 64`, `d_model >= 512`):** The PyTorch port unlocks parallel batch execution across CUDA GPUs and seamless integration into existing Python ML pipelines.
