#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 TxGuard contributors
"""Real-model verification of UpdateTransaction on a pretrained LLM.

This script is deliberately self-contained: it implements just enough Qwen2
forward code to load real pretrained weights (HF-layout checkpoint) with torch, then runs a real
LoRA update, evaluates real held-out next-token accuracy, and exercises both
the accept and reject paths of UpdateTransaction, including a bit-exact
rollback with optimizer state.

It is not part of the unit-test suite: it needs a local model directory and is
resource heavy (CPU-tested). Example (public Qwen2.5-0.5B-Instruct checkpoint files):

    python scripts/real_model_check.py --model-dir /path/to/Qwen2.5-0.5B-Instruct

Only the Qwen2 family is supported. The numbers used in
docs/real_model_validation.md were produced with this script on CPU.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import os
import sys
import tempfile
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from txguard import GateConfig, UpdateTransaction, state_equal  # noqa: E402


# ---------------------------------------------------------------- memory
class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_PSAPI = ctypes.WinDLL("psapi") if os.name == "nt" else None
_K32 = ctypes.WinDLL("kernel32") if os.name == "nt" else None
if _PSAPI is not None:
    _PSAPI.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        ctypes.c_uint32,
    ]
    _PSAPI.GetProcessMemoryInfo.restype = ctypes.c_int
    _K32.GetCurrentProcess.restype = ctypes.c_void_p


def mem_mb():
    if _PSAPI is None:
        return 0.0, 0.0
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    _PSAPI.GetProcessMemoryInfo(
        _K32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return counters.WorkingSetSize / 1024 / 1024, counters.PeakWorkingSetSize / 1024 / 1024


# ---------------------------------------------------------------- qwen2
def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary(q, k, cos, sin):
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class _Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["hidden_size"] // self.num_heads
        hidden = cfg["hidden_size"]
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)

    def forward(self, x, cos, sin):
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rotary(q, k, cos, sin)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        causal = torch.triu(torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1)
        attn = attn.masked_fill(causal, float("-inf"))
        out = (torch.softmax(attn, dim=-1) @ v).transpose(1, 2).reshape(b, s, -1)
        return self.o_proj(out)


class _MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = _RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.self_attn = _Attention(cfg)
        self.post_attention_layernorm = _RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.mlp = _MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen2ForCausalLM(nn.Module):
    """Minimal HF-compatible Qwen2 causal LM (tied embeddings)."""

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.model.layers = nn.ModuleList([_Layer(cfg) for _ in range(cfg["num_hidden_layers"])])
        self.model.norm = _RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        dim = cfg["hidden_size"] // cfg["num_attention_heads"]
        inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, dim, 2).float() / dim))
        self.model.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope(self, seq_len, dtype):
        pos = torch.arange(seq_len, device=self.model.inv_freq.device)
        freqs = torch.outer(pos.float(), self.model.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward(self, input_ids):
        x = self.model.embed_tokens(input_ids)
        cos, sin = self._rope(input_ids.shape[1], x.dtype)
        for layer in self.model.layers:
            x = layer(x, cos, sin)
        x = self.model.norm(x)
        return F.linear(x, self.model.embed_tokens.weight)


def load_model(model_dir, threads):
    torch.set_num_threads(threads)
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    t0 = time.time()
    state = {k: v.float() for k, v in load_file(os.path.join(model_dir, "model.safetensors")).items()}
    model = Qwen2ForCausalLM(cfg)
    model.load_state_dict(state, strict=True)
    model.eval()
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    return model, tok, cfg, time.time() - t0


# ---------------------------------------------------------------- lora
def attach_lora(model, rank=4, alpha=8.0):
    for p in model.parameters():
        p.requires_grad = False
    params = []
    for layer in model.model.layers:
        for name in ("q_proj", "v_proj"):
            linear = getattr(layer.self_attn, name)
            out_f, in_f = linear.weight.shape
            a = nn.Parameter(torch.randn(rank, in_f) * 0.01)
            b = nn.Parameter(torch.zeros(out_f, rank))
            linear.register_parameter("lora_A", a)
            linear.register_parameter("lora_B", b)
            params.extend([a, b])

            def forward(x, linear=linear, scaling=alpha / rank):
                base = F.linear(x, linear.weight, linear.bias)
                return base + ((x @ linear.lora_A.t()) @ linear.lora_B.t()) * scaling

            linear.forward = forward
    return params


# ---------------------------------------------------------------- data/metrics
def read_texts(repo):
    names = {
        "old": ["README.md"],
        "new": ["docs/transformers.md"],
        "train": ["docs/design.md", "CHANGELOG.md"],
    }
    out = {}
    for key, files in names.items():
        chunks = []
        for name in files:
            with open(os.path.join(repo, name), encoding="utf-8") as fh:
                chunks.append(fh.read())
        out[key] = "\n\n".join(chunks)
    return out


def blocks(tok, text, seq):
    ids = tok.encode(text).ids
    return [ids[i * seq:(i + 1) * seq] for i in range(len(ids) // seq)]


def metrics(model, tok, text, seq, limit):
    data = blocks(tok, text, seq)[:limit]
    loss_sum, hits, total = 0.0, 0, 0
    with torch.no_grad():
        for block in data:
            x = torch.tensor([block], dtype=torch.long)
            logits = model(x)[0, :-1, :]
            gold = x[0, 1:]
            loss_sum += float(F.cross_entropy(logits, gold, reduction="sum"))
            hits += int((logits.argmax(-1) == gold).sum())
            total += gold.numel()
    return {"loss": loss_sum / total, "top1": hits / total, "tokens": total}


def train_steps(model, opt, tok, text, steps, lr, seq, batch):
    model.train()
    data = blocks(tok, text, seq)
    if not data:
        raise SystemExit("training text too short for one block")
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(data), (batch,), generator=g).tolist()
        x = torch.tensor([data[i] for i in idx], dtype=torch.long)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    return losses


def run_transaction(name, model, tokenizer, optimizer, config, texts, train_text, *, steps, lr, seq, vocab):
    tx = UpdateTransaction(model, config, optimizer=optimizer)
    base_old = metrics(model, tokenizer, texts["old"], seq, limit=5)
    base_new = metrics(model, tokenizer, texts["new"], seq, limit=5)
    base_opt = copy.deepcopy(optimizer.state_dict())
    t0 = time.time()
    tx.begin()
    snapshot_s = time.time() - t0
    losses = train_steps(model, optimizer, tokenizer, train_text, steps, lr, seq, 1)
    update_s = time.time() - t0 - snapshot_s
    after_old = metrics(model, tokenizer, texts["old"], seq, limit=5)
    after_new = metrics(model, tokenizer, texts["new"], seq, limit=5)
    report = tx.evaluate(
        selected_accuracy=after_new["top1"],
        k_classes=vocab,
        baseline_scores={"old": base_old["top1"]},
        updated_scores={"old": after_old["top1"]},
    )
    result = {
        "name": name,
        "train_loss_first": losses[0],
        "train_loss_last": losses[-1],
        "old_before": base_old["top1"],
        "old_after": after_old["top1"],
        "new_before": base_new["top1"],
        "new_after": after_new["top1"],
        "report": report.to_dict(),
        "snapshot_s": round(snapshot_s, 2),
        "update_s": round(update_s, 2),
        "rss_mb": round(mem_mb()[0]),
        "peak_mb": round(mem_mb()[1]),
    }
    if report.accepted:
        tx.commit()
        result["path"] = "commit"
    else:
        t0 = time.time()
        result["rollback_verified"] = tx.reject()
        result["reject_s"] = round(time.time() - t0, 2)
        result["optimizer_restored"] = state_equal(optimizer.state_dict(), base_opt)
        restored_old = metrics(model, tokenizer, texts["old"], seq, limit=5)
        restored_new = metrics(model, tokenizer, texts["new"], seq, limit=5)
        result["restored_old"] = restored_old["top1"]
        result["restored_new"] = restored_new["top1"]
        result["restored_losses_match"] = (
            abs(restored_old["loss"] - base_old["loss"]) < 1e-9
            and abs(restored_new["loss"] - base_new["loss"]) < 1e-9
        )
        result["path"] = "reject"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="directory with config.json, model.safetensors, tokenizer.json")
    parser.add_argument("--repo-root", default=".", help="txguard checkout (for real held-out text)")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seq", type=int, default=48)
    parser.add_argument("--safe-steps", type=int, default=6)
    parser.add_argument("--safe-lr", type=float, default=2e-3)
    parser.add_argument("--unsafe-steps", type=int, default=40)
    parser.add_argument("--unsafe-lr", type=float, default=1e-1)
    args = parser.parse_args()

    # Some restricted runners cannot write a temp directory; point torch at an
    # existing one. On normal machines this is a no-op.
    tmp = os.environ.get("TXGUARD_FAKE_TMP")
    if tmp:
        tempfile.tempdir = tmp
        tempfile.gettempdir = lambda: tmp
        os.makedirs(os.path.join(tmp, "torchinductor_" + os.environ.get("USERNAME", "user")), exist_ok=True)

    model, tok, cfg, load_s = load_model(args.model_dir, args.threads)
    params = sum(p.numel() for p in model.parameters())
    print("model params=%.4fB load_s=%.2f rss=%.0fMB peak=%.0fMB" % (params / 1e9, load_s, *mem_mb()))
    texts = read_texts(args.repo_root)
    torch.manual_seed(0)
    lora = attach_lora(model)
    opt = torch.optim.Adam(lora, lr=args.safe_lr)
    print("lora params=%d" % sum(p.numel() for p in lora))
    config = GateConfig(chance_margin=0.30, retention_ratio=0.90)
    safe = run_transaction(
        "safe", model, tok, opt, config, texts, texts["train"],
        steps=args.safe_steps, lr=args.safe_lr, seq=args.seq, vocab=cfg["vocab_size"],
    )
    print("SAFE", json.dumps(safe, ensure_ascii=False))
    unsafe = run_transaction(
        "unsafe", model, tok, opt, config, texts, texts["train"][:1600],
        steps=args.unsafe_steps, lr=args.unsafe_lr, seq=args.seq, vocab=cfg["vocab_size"],
    )
    print("UNSAFE", json.dumps(unsafe, ensure_ascii=False))
    print("FINAL rss=%.0fMB peak=%.0fMB" % mem_mb())


if __name__ == "__main__":
    main()
