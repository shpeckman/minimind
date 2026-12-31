<div align="center">

![logo](./images/logo.png)

</div>

# MiniMind, retargeted

This is a fork of [jingyaogong/minimind](https://github.com/jingyaogong/minimind) that retargets its tiny language models from Chinese chat to English, code, multiple-choice decisions (SemIf/Jev) and PAW programs. The models stay small: 768 hidden × 8 layers, about 72M parameters with the new 16,384-token vocabulary, so they run fast on a CPU or in a browser and make cheap bases for adapters.

Upstream's README, with its Chinese training data, sample outputs and benchmark tables, describes upstream's models, not this fork's. Read it [upstream](https://github.com/jingyaogong/minimind#readme); its English version is in this fork's history up to v0.1.1 as `README_en.md`.

## Status

| Stage                                                       | State                                                      |
|-------------------------------------------------------------|------------------------------------------------------------|
| English cleanup of code, prompts and interfaces             | done                                                       |
| Tokenizer: 16,384 tokens on English, code, Crystal and chat | chosen by an equal-compute study, `scripts/vocab_study.py` |
| Packed pretraining on a flat token file                     | done, `--data_format packed`                               |
| Pretraining on 2–3B tokens                                  | planned                                                    |
| SFT on chat, code, tool calls, SemIf and PAW tasks          | planned                                                    |
| SemIf distillation, PAW adapters, RL                        | planned                                                    |
| Export to transformers (Qwen3), GGUF, browser               | planned                                                    |

No retargeted model has been released yet. The trainers and scripts still default to upstream's 6,400-token tokenizer in `./model`; pass `--tokenizer_path` and `--vocab_size 16384` for the new one.

## Model

A decoder-only Transformer aligned with Qwen3, so `scripts/convert_model.py` can export it to `transformers`, `llama.cpp`, `ollama` and `vllm`:

- pre-norm RMSNorm, SwiGLU feed-forward, tied embedding and output layer
- grouped-query attention: 8 query heads, 4 key/value heads, RMSNorm on q and k
- RoPE with `rope_theta=1e6` and YaRN extrapolation
- optional MoE feed-forward: 4 experts, top-1 routing, auxiliary balance loss

| Config                       | Hidden | Layers | Vocabulary | Parameters       |
|------------------------------|--------|--------|------------|------------------|
| this fork, dense             | 768    | 8      | 16,384     | ~72M             |
| upstream `minimind-3`, dense | 768    | 8      | 6,400      | ~64M             |
| upstream `minimind-3-moe`    | 768    | 8      | 6,400      | 198M, 64M active |

The configuration is `MiniMindConfig` in [model/model_minimind.py](./model/model_minimind.py).

## Setup

```bash
git clone https://github.com/shpeckman/minimind
cd minimind
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch -r requirements.txt
```

Every trainer runs from `trainer/`, reads `../dataset` and writes weights to `--save_dir` (default `../out`) and resumable checkpoints to `../checkpoints`. `--from_weight NAME` loads `SAVE_DIR/NAME_HIDDEN.pth`, so a later stage finds the previous stage's weights when both use the same `--save_dir`.

## Data and tokenizer

```bash
# English (FineWeb-Edu, Cosmopedia v2), code (github-code-clean), Crystal (local folders) and chat (SmolTalk)
python scripts/prepare_corpus.py --out data/corpus --crystal ~/src/crystal-projects

# tokenizers at several vocabulary sizes, compared at equal compute
python scripts/vocab_study.py --corpus data/corpus --work data/vocab-study

# one flat uint16 token file (OUT.bin, with OUT.json) for packed pretraining
python scripts/tokenize_corpus.py --tokenizer data/vocab-study/tokenizers/v16384 \
  --data data/corpus/train.jsonl --out data/pretrain_v16384
```

The tokenizer is byte-level BPE with single-digit numbers (Qwen2's pre-tokenizer). It keeps the Qwen special tokens in their order, so the chat template, tool calls and `<think>` work unchanged, and puts the FIM tokens (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|file_sep|>`) in ids 27–31. It packs 4.39 / 3.29 / 3.11 bytes per token on English / Python / Crystal, against 3.10 / 2.33 / 2.19 for upstream's tokenizer.

SFT data is JSON Lines of `{"conversations": [{"role": ..., "content": ...}, ...]}`; tool calls use the `tool_calls` field and are rendered as `<tool_call>` blocks. See [dataset/dataset.md](./dataset/dataset.md).

## Training

```bash
cd trainer

# pretraining on the packed token file
python train_pretrain.py --data_format packed --data_path ../data/pretrain_v16384.bin \
  --tokenizer_path ../data/vocab-study/tokenizers/v16384 --vocab_size 16384

# supervised fine-tuning; the loss covers the assistant turns only
python train_full_sft.py --from_weight pretrain --data_path ../dataset/sft.jsonl

# the other stages
python train_lora.py          # LoRA adapters
python train_distillation.py  # knowledge distillation from a larger MiniMind
python train_dpo.py           # DPO on preference pairs
python train_ppo.py           # PPO
python train_grpo.py          # GRPO and CISPO
python train_agent.py         # multi-turn tool-use RL
```

Every trainer takes `--from_resume 1` to continue from its checkpoint, runs on several GPUs under `torchrun --nproc_per_node N` and logs with `--use_wandb`. On an RTX 4070 the dense model pretrains at 53–58k tokens/s (bf16, batch 8 × 1024).

## Evaluation

The main metric is bits per byte on [UncheatableEval-2026-10](https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10), on its English and code categories, and on held-out sources:

```bash
python scripts/eval_bpb.py --weight out/pretrain_768.pth \
  --tokenizer data/vocab-study/tokenizers/v16384 --vocab_size 16384 \
  --holdout data/corpus/holdout/*.jsonl --out results/pretrain.json

# learning curves from the weight snapshots of training runs
python scripts/eval_curve.py --runs data/vocab-study/runs/v16384 \
  --tokenizers data/vocab-study/tokenizers --out results/curves.json
```

The vocabulary study's 300M-token run reaches 1.306 bits per byte on English and code; upstream's Chinese-trained `minimind-3` scores about 1.82 there.

## Chat and serving

```bash
python eval_llm.py --weight full_sft               # command-line chat on out/full_sft_768.pth
python scripts/serve_openai_api.py                 # OpenAI-compatible API with reasoning_content and tool_calls
cd scripts && streamlit run web_demo.py            # web demo with thinking display and tool calls
python scripts/eval_toolcall.py --weight full_sft  # tool-call test
```

## Credits

The architecture, trainers and most of the code are upstream's, by Jingyao Gong and the MiniMind contributors; changes up to upstream commit `6c774d8` are theirs. This fork's changes are in [CHANGELOG.md](./CHANGELOG.md).

## License

[Apache 2.0](./LICENSE)
