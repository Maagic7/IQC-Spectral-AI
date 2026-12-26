"""
MODULE:      iqcml_pytorch.py
AUTHOR:      S.Maag
COAUTHOR:    AI Assistant Google Gemini
DATE:        2026/12/26
LICENSE:     MIT / Open Source

TITLE:       Dual-Mode Phase-Coherent Chirp-Gabor Neural Network v2 (PyTorch Port)
             with Block-Diagonal Sub-Band Isolation (Crosstalk Protection)

DESCRIPTION: Direct PyTorch reference implementation of PbfW_Module_IQCML.pb.
             Uses native torch.complex64 tensors and Wirtinger autograd to
             preserve phase coherence across layers, enforce block-diagonal
             sub-band isolation, and support live cluster surgery.
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

IQCML_MODE_PHASE_COHERENT = 0
IQCML_MODE_ENVELOPE = 1


def mod_tanh(z: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Phase-preserving radial saturation: act(z) = (tanh(|z|) / |z|) * z."""
    mag = z.abs()
    scale = torch.where(mag > eps, torch.tanh(mag) / (mag + eps), torch.ones_like(mag))
    return z * scale


class IQCMLLayer(nn.Module):
    """Single Phase-Coherent Chirp-Gabor Oscillator Layer with Sub-Band Isolation."""

    def __init__(
        self,
        layer_idx: int,
        d_model: int,
        num_cells: int,
        num_clusters: int,
        stream_mode: int = IQCML_MODE_PHASE_COHERENT,
        sub_band_mode: bool = True,
    ):
        super().__init__()
        assert d_model % num_clusters == 0, "d_model must be divisible by num_clusters"
        assert num_cells % num_clusters == 0, "num_cells must be divisible by num_clusters"

        self.layer_idx = layer_idx
        self.d_model = d_model
        self.num_cells = num_cells
        self.num_clusters = num_clusters
        self.clu_size = num_cells // num_clusters
        self.band_width = d_model // num_clusters
        self.stream_mode = stream_mode
        self.sub_band_mode = sub_band_mode

        # Hierarchical frequency & decay initialization (matching PureBasic v2)
        c_idx = torch.arange(num_cells, dtype=torch.float32)
        phase = torch.empty(num_cells).uniform_(-math.pi, math.pi)

        if layer_idx == 0:
            f0_init = 0.15 + 1.80 * torch.pow(c_idx / num_cells, 1.3)
            fd_init = torch.empty(num_cells).uniform_(-0.008, 0.008)
            decay_init = torch.empty(num_cells).uniform_(0.65, 0.92)
            gain_init = 0.45 * torch.exp(1j * phase)
        else:
            f0_init = 0.005 + 0.35 * torch.pow(c_idx / num_cells, 1.8)
            fd_init = torch.empty(num_cells).uniform_(-0.001, 0.001)
            decay_init = torch.empty(num_cells).uniform_(0.92, 0.994)
            gain_init = 0.35 * torch.exp(1j * phase)

        self.f0 = nn.Parameter(f0_init)
        self.fd = nn.Parameter(fd_init)
        self.theta_decay = nn.Parameter(decay_init)
        self.gain = nn.Parameter(gain_init.to(torch.complex64))

        # Cross-channel input routing: (c + l * 7) % dModel
        in_chan = (torch.arange(num_cells, dtype=torch.long) + layer_idx * 7) % d_model
        self.register_buffer("in_chan", in_chan)
        self.register_buffer("active_mask", torch.ones(num_cells, dtype=torch.float32))

        # Block-diagonal vs. dense projection weights
        active_fan_in = self.clu_size if (sub_band_mode and num_clusters > 1) else num_cells
        scale_proj = 0.25 / math.sqrt(active_fan_in)

        if sub_band_mode and num_clusters > 1:
            # Shape: [num_clusters, band_width, clu_size] -> zero cross-band parameters!
            shape = (num_clusters, self.band_width, self.clu_size)
        else:
            shape = (1, d_model, num_cells)

        def rand_complex(s):
            re = torch.empty(s).uniform_(-scale_proj, scale_proj)
            im = torch.empty(s).uniform_(-scale_proj, scale_proj)
            return torch.complex(re, im)

        self.proj_w = nn.Parameter(rand_complex(shape))
        self.inter_w = nn.Parameter(rand_complex(shape))
        self.proj_b = nn.Parameter(torch.zeros(d_model, dtype=torch.complex64))

        # Envelope-mode specific parameters
        demod_phase = torch.empty(num_cells).uniform_(-math.pi, math.pi)
        self.demod = nn.Parameter(torch.exp(1j * demod_phase).to(torch.complex64))
        self.env_w = nn.Parameter(torch.empty(shape).uniform_(-scale_proj, scale_proj))

    def _project(self, feat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Projects [B, num_cells] onto [B, d_model] via block-diagonal or dense matmul."""
        B = feat.shape[0]
        if self.sub_band_mode and self.num_clusters > 1:
            # Reshape into [B, K, clu_size] and multiply per sub-band [K, band_width, clu_size]
            x_blk = feat.view(B, self.num_clusters, self.clu_size)
            out_blk = torch.einsum("bkc,kdc->bkd", x_blk, weight)
            return out_blk.reshape(B, self.d_model)
        return F.linear(feat, weight.squeeze(0))

    def forward_step(self, stream: torch.Tensor, z: torch.Tensor, t_step: int):
        """Advances oscillators by one step and updates the residual stream."""
        # 1. Gather assigned channels & compute Chirp-Gabor complex rotation
        cell_in = stream[:, self.in_chan]
        decay = torch.clamp(self.theta_decay, 0.50, 0.998)
        omega = self.f0 + self.fd * float(t_step)
        rot = decay * torch.exp(1j * omega)

        # 2. Complex state update with branchless active_mask
        z_next = (z * rot + cell_in * self.gain) * self.active_mask

        # 3. Nonlinearity & Cross-cell phase interference I_c = Act[c] * conj(Act[next])
        if self.stream_mode == IQCML_MODE_PHASE_COHERENT:
            act = mod_tanh(z_next)
            if self.sub_band_mode and self.num_clusters > 1:
                act_blk = act.view(-1, self.num_clusters, self.clu_size)
                inter = (act_blk * torch.conj(torch.roll(act_blk, shifts=-1, dims=-1))).reshape_as(act)
            else:
                inter = act * torch.conj(torch.roll(act, shifts=-1, dims=-1))

            delta = self._project(act, self.proj_w) + self._project(inter, self.inter_w) + self.proj_b
            return stream + delta, z_next
        else:
            mag = z_next.abs()
            unit = torch.where(mag > 1e-6, z_next / (mag + 1e-6), torch.zeros_like(z_next))
            mix_val = (unit.real * self.demod.real + unit.imag * self.demod.imag)
            env_val = torch.tanh(mag) - 0.5

            if self.sub_band_mode and self.num_clusters > 1:
                u_blk = unit.view(-1, self.num_clusters, self.clu_size)
                inter_re = (u_blk.real * torch.roll(u_blk.real, -1, -1) + u_blk.imag * torch.roll(u_blk.imag, -1, -1)).reshape_as(mag)
            else:
                inter_re = unit.real * torch.roll(unit.real, -1, -1) + unit.imag * torch.roll(unit.imag, -1, -1)

            delta_re = (
                self._project(mix_val, self.proj_w.real)
                + self._project(inter_re, self.inter_w.real)
                + self._project(env_val, self.env_w)
                + self.proj_b.real
            )
            out = torch.complex(stream.real + delta_re, torch.zeros_like(stream.real))
            return out, z_next

class IQCMLNet(nn.Module):
    """Multi-Layer Phase-Coherent Chirp-Gabor Neural Network (PyTorch Port)."""

    def __init__(
        self,
        d_model: int = 48,
        num_layers: int = 2,
        cells_per_layer: int = 128,
        clusters_per_layer: int = 4,
        stream_mode: int = IQCML_MODE_PHASE_COHERENT,
        sub_band_mode: bool = True,
        vocab_size: int = 256,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.cells_per_layer = cells_per_layer
        self.clusters_per_layer = clusters_per_layer
        self.stream_mode = stream_mode
        self.sub_band_mode = sub_band_mode

        # Complex byte embeddings with unit-circle phase diversity
        scale_emb = 0.80 / math.sqrt(d_model)
        amp = torch.empty(vocab_size, d_model).uniform_(0.5, 1.0) * scale_emb
        phase = torch.empty(vocab_size, d_model).uniform_(-math.pi, math.pi)
        self.embed = nn.Parameter((amp * torch.exp(1j * phase)).to(torch.complex64))

        self.layers = nn.ModuleList([
            IQCMLLayer(l, d_model, cells_per_layer, clusters_per_layer, stream_mode, sub_band_mode)
            for l in range(num_layers)
        ])

        # Phase-sensitive complex readout: Logit[v] = Re( <W_v, StreamTop> ) + b_v
        scale_read = 0.5 / math.sqrt(d_model)
        w_re = torch.empty(vocab_size, d_model).uniform_(-scale_read, scale_read)
        w_im = torch.empty(vocab_size, d_model).uniform_(-scale_read, scale_read)
        self.readout_w = nn.Parameter(torch.complex(w_re, w_im))
        self.readout_b = nn.Parameter(torch.zeros(vocab_size, dtype=torch.float32))

    def init_states(self, batch_size: int, device: torch.device):
        return [
            torch.zeros(batch_size, self.cells_per_layer, dtype=torch.complex64, device=device)
            for _ in range(self.num_layers)
        ]

    def forward_tokens(self, tokens: torch.Tensor, states=None, t_offset: int = 0):
        """tokens: [B, T] int64 -> returns logits [B, T, 256], updated states."""
        B, T = tokens.shape
        if states is None:
            states = self.init_states(B, tokens.device)

        logits_seq = []
        for t in range(T):
            stream = self.embed[tokens[:, t]]
            if self.stream_mode == IQCML_MODE_ENVELOPE:
                stream = torch.complex(stream.real, torch.zeros_like(stream.real))

            for l, layer in enumerate(self.layers):
                stream, states[l] = layer.forward_step(stream, states[l], t_offset + t)

            # Re(W * x) = W.real @ x.real - W.imag @ x.imag
            logit = (
                F.linear(stream.real, self.readout_w.real)
                - F.linear(stream.imag, self.readout_w.imag)
                + self.readout_b
            )
            logits_seq.append(logit)

        return torch.stack(logits_seq, dim=1), states

    def forward_complex(self, seq_complex: torch.Tensor, states=None, t_offset: int = 0):
        """Direct continuous complex signal interface [B, T, d_model] (FFT / Hilbert / I-Q)."""
        B, T, _ = seq_complex.shape
        if states is None:
            states = self.init_states(B, seq_complex.device)

        out_seq = []
        for t in range(T):
            stream = seq_complex[:, t, :]
            if self.stream_mode == IQCML_MODE_ENVELOPE:
                stream = torch.complex(stream.real, torch.zeros_like(stream.real))
            for l, layer in enumerate(self.layers):
                stream, states[l] = layer.forward_step(stream, states[l], t_offset + t)
            out_seq.append(stream)

        return torch.stack(out_seq, dim=1), states

    @torch.no_grad()
    def mute_cluster(self, layer_idx: int, cluster_idx: int, mute_state: bool = True):
        """Live interpretability surgery: mutes/unmutes a specific frequency sub-band."""
        layer = self.layers[layer_idx]
        start = cluster_idx * layer.clu_size
        end = start + layer.clu_size
        layer.active_mask[start:end] = 0.0 if mute_state else 1.0

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 120, temperature: float = 0.0, stop_token: str = "") -> str:
        self.eval()
        device = self.embed.device
        p_bytes = list(prompt.encode("ascii", errors="ignore"))
        states = self.init_states(1, device)
        t_pos = 0

        if len(p_bytes) > 0:
            inp = torch.tensor([p_bytes], dtype=torch.long, device=device)
            logits, states = self.forward_tokens(inp, states, t_offset=0)
            t_pos = len(p_bytes)
            next_logits = logits[:, -1, :]
        else:
            next_logits = torch.zeros(1, self.vocab_size, device=device)

        generated = ""
        for _ in range(max_new_tokens):
            if temperature <= 0.05:
                tok = int(torch.argmax(next_logits, dim=-1).item())
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                tok = int(torch.multinomial(probs, num_samples=1).item())
            if tok == 0:
                break
            ch = chr(tok)
            generated += ch
            if stop_token and stop_token in generated:
                break
            inp = torch.tensor([[tok]], dtype=torch.long, device=device)
            logits, states = self.forward_tokens(inp, states, t_offset=t_pos)
            t_pos += 1
            next_logits = logits[:, -1, :]

        return prompt + generated


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus = (
        "Chirp-Gabor resonators process language directly in the frequency domain.\n"
        "Each neuron oscillates at a carrier frequency and retains temporal context.\n\n"
        "Procedure.i AddInt(a.i, b.i)\n  Protected res.i = a + b\n  ProcedureReturn res\nEndProcedure\n\n"
        "Procedure.f MixVal(a.f, b.f)\n  Protected res.f = (a + b) * 0.5\n  ProcedureReturn res\nEndProcedure\n\n"
        "Procedure.f SumFloat(a.f, b.f)\n  Protected res.f = a + b\n  ProcedureReturn res\nEndProcedure\n"
    )
    sections = [s for s in corpus.split("\n\n") if len(s) >= 4]

    for sb_mode in [False, True]:
        print(f"\n=== PyTorch Benchmark: sub_band_mode = {sb_mode} (device={device}) ===")
        model = IQCMLNet(48, 2, 128, 4, IQCML_MODE_PHASE_COHERENT, sub_band_mode=sb_mode).to(device)
        active_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable tensors count: {active_params:,}")

        opt = torch.optim.Adam(model.parameters(), lr=0.008)
        t0 = time.time()
        for ep in range(1, 121):
            model.train()
            for idx, text_part in enumerate([corpus] + sections):
                data = torch.tensor([list(text_part.encode("ascii"))], dtype=torch.long, device=device)
                opt.zero_grad()
                logits, _ = model.forward_tokens(data[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, 256), data[:, 1:].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            for g in opt.param_groups:
                g["lr"] *= 0.998
            if ep % 40 == 0:
                print(f"  Epoch {ep:03d} | Loss: {loss.item():.4f} | Time: {(time.time() - t0)*1000:.0f} ms")

        print("\n[Unseen CalcAvg Generalization]")
        print(model.generate("Procedure.f CalcAvg(a.f, b.f)", 110, 0.0, "EndProcedure"))
