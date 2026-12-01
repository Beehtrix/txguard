# Real-model validation: Qwen2.5-0.5B transaction on CPU

This note records a real-model verification of `UpdateTransaction`, beyond the
unit-test fixtures. It was run against a public pretrained LLM with real
weights, a real LoRA update, real held-out evaluation, and a real rejected
update followed by bit-exact rollback.

The script used for the run is `scripts/real_model_check.py` (torch-only; no
`transformers` dependency).

## Model and environment

| Item | Value |
| --- | --- |
| Model | Qwen2.5-0.5B-Instruct (public weights) |
| Parameters | 0.494B (custom torch loader, HF-compatible state-dict names) |
| `model.safetensors` | 988,097,824 bytes, sha256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| `tokenizer.json` | sha256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| `config.json` | sha256 `18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45` |
| CPU / RAM | Intel i9-12900H (14C/20T), 15.7 GB, no usable GPU |
| Python / torch | 3.14.5 / 2.13.0+cpu |
| tokenizers / safetensors | 0.22.2 / 0.8.0 |

## Protocol

1. Load the real weights into a minimal Qwen2 implementation (fp32 on CPU).
2. Attach LoRA rank 4, alpha 8, to `q_proj` and `v_proj` of all 24 layers
   (270,336 trainable parameters); freeze the base model; Adam optimizer.
3. Held-out metrics: next-token top-1 accuracy on real text,
   OLD = `README.md`, NEW = `docs/transformers.md` (5 blocks of 48 tokens).
4. SAFE transaction: snapshot model + optimizer, train LoRA for 6 steps on
   `docs/design.md` + `CHANGELOG.md`, evaluate gates, commit if accepted.
5. UNSAFE transaction: snapshot again, train LoRA for 40 steps at a high
   learning rate on a short 1,600-character slice, evaluate, reject and
   verify the rollback.

Gate settings: `chance_margin=0.30`, `retention_ratio=0.90`,
`k_classes=151936` (vocabulary), so the learnability threshold is ~0.300005.

## Results

| Step | OLD top-1 | NEW top-1 | Gate | Path |
| --- | ---: | ---: | --- | --- |
| Baseline | 0.3489 | 0.3617 | - | - |
| SAFE update (6 steps, lr 2e-3) | 0.3617 | 0.3617 | learnability ✅, retention ✅ | commit |
| UNSAFE update (40 steps, lr 0.1) | 0.3021 | 0.3064 | learnability ✅, retention ❌ | reject |
| After verified rollback | 0.3617 | 0.3617 | - | restored |

Training losses: safe 4.946 -> 2.859 (deliberately overfitting the small
training text); unsafe 4.570 -> 0.061. The unsafe update degraded the OLD
capability by 16.5% relative (0.3617 -> 0.3021), below the 90% retention floor,
so the transaction rejected it even though the learnability gate still passed.
That is the intended division of responsibility: learnability checks the new
task, retention protects existing capability.

## Measured cost

| Metric | Value |
| --- | ---: |
| Model load (mmap + fp32 cast) | 2.63 s |
| Snapshot (deepcopy of ~1.98 GB state dict) | 0.24 s |
| Safe LoRA update (6 steps, seq 48, batch 1) | 2.20 s |
| Unsafe LoRA update (40 steps) | 14.62 s |
| Verified reject + restore | 0.27 s |
| Optimizer state restored | ✅ (`state_equal`) |
| Restored held-out metrics match baseline | ✅ (loss delta < 1e-9) |
| Working set / peak RSS | 4.22 GB / 4.34 GB |

For comparison, the 27B Ternary Bonsai model on the same machine is a
GGUF/llama.cpp artifact and cannot be loaded by PyTorch TxGuard; that is a
format boundary, not a transaction result. See the 0.5B run above for a real
PyTorch-weight transaction.

## Limitations (read before citing)

- Small model (0.5B) on CPU; adapter-only (LoRA) update, not full fine-tuning.
- Held-out text comes from this repository and is small; the measured
  accuracy is noisy at the 1-2% level.
- One seed; no GPU/distributed path.
- The script is a manual verification tool, not part of CI (it requires a
  local model download).
- The learnability threshold uses `k = vocabulary size`, which is extremely
  permissive; here the retention gate is the one that rejected the bad update.

## Reproduction

Download the Qwen2.5-0.5B-Instruct files (`config.json`, `model.safetensors`,
`tokenizer.json`) from a Hugging Face mirror, then run:

~~~bash
python scripts/real_model_check.py --model-dir /path/to/Qwen2.5-0.5B-Instruct --repo-root .
~~~

`torch`, `safetensors`, and `tokenizers` are required. On a normal machine no
extra environment setup is needed; in a read-only sandbox, `TXGUARD_FAKE_TMP`
can point torch at an existing temporary directory.
