# MiniMind retarget checklist

Retargets MiniMind from Chinese chat to English, code, SemIf/Jev decisions and PAW programs, and ports it to Crystal on torch-cr. Sections are in work order.

## 0. Decisions

- [x] Keep the models small: 768 hidden × 8 layers, about 64–72M parameters.
- [x] English cleanup comes first, the Crystal port right after it.
- [x] Work on branches in this checkout.
- [x] Vocab size: **16384** (~72M parameters), from the vocabulary study (`scripts/vocab_study.py`, report 08 in minimind-cr): at equal compute 16k beats 8k on held-out English prose and ties on UncheatableEval; 8k's lead on code shrinks steadily over training and is projected to reverse at the full budget; 16k packs ~11% more text per token than 8k.

- [ ] Teacher for SemIf/PAW data: local gemma-4-12b or MiniCPM5-2B, or the Claude API.
- [X] Chinese: drop it entirely
- [ ] Deleted `README.md` (uncommitted): restore it or commit the deletion and keep `README_en.md` as the only README.
- [x] Crystal port repo: `~/.ai/minimind-cr`.
- [ ] After the port: which side runs the main training runs (PyTorch scripts or the Crystal port).
- [x] Inference model in the port: a separate, trainable `Torch::NN::Module` model.

## 1. English cleanup

- [x] Translate the text the model sees:
  - [x] `SYSTEM_PROMPTS` and other strings in `dataset/lm_dataset.py`
  - [x] prompts in `eval_llm.py`, `scripts/eval_toolcall.py`, `trainer/train_agent.py`, `trainer/rollout_engine.py`
- [x] Translate the interface text: `scripts/web_demo.py`, `scripts/chat_api.py`, `scripts/serve_openai_api.py`. The web demo's language switch is gone.
- [x] Translate help texts, log messages and errors in every trainer, `trainer/trainer_utils.py` and `trainer/train_tokenizer.py`.
- [x] Translate comments in the same pass.
- [x] Rewrite `dataset/dataset.md` in English.
- [x] Tool test data: translation pairs now go from English to French, Spanish and German.
- [x] Tokenizer compression test: the Chinese sample is now a code sample.
- [x] Verify:
  - [x] a script finds no CJK characters left in `*.py`
  - [x] `python -m py_compile` passes on every file
  - [x] a short `train_pretrain.py` and `train_full_sft.py` run on dummy data works
- [ ] `README_en.md`: its Chinese is upstream's sample outputs and data examples. Rewrite it once the new models exist.
- [ ] `dataset/agent_rl.jsonl` (downloaded data) still has Chinese prompts and `gt` values; the new SFT/RL data replaces it.
- [ ] Upstream quirk: `init_model` loads `--from_weight` from `../out` and ignores `--save_dir`.

## 2. Crystal port (torch-cr)

Ports the current model and pipeline as it is, checked against PyTorch runs of this repository, so later stages can run on either side.

- [x] Shard on torch-cr, set up like mini-agi-cr: `shard.yml`, specs, `spec/fixtures/*.py` writing `.npz`.
- [ ] `packager.json` and a command-line tool.
- [x] Config: `MiniMindConfig` read from `config.json` or the defaults, with every derived field (`head_dim`, `intermediate_size`, YaRN `rope_scaling`).
- [x] Model as `Torch::NN::Module`s:
  - [x] RMSNorm, rotary embedding with YaRN, attention with GQA, q/k RMSNorm and SDPA
  - [x] SiLU-gated MLP
  - [x] MoE: top-k router, `norm_topk_prob` and the straight-through top-1 weight, aux loss
  - [x] tied embedding and `lm_head`
  - [x] KV cache (`Torch::NN::KVCache`)
- [x] Weights: load the native `.pth` files and the transformers safetensors export; save both.
- [x] Tokenizer: `Torch::BPE` from `tokenizer.json`, plus a Crystal rendering of the chat template (system, user, assistant, `<think>`, tools, `<tool_call>`, `<tool_response>`), checked against `apply_chat_template` output.
- [x] Generation: temperature, top-k, top-p, repetition penalty, stop tokens, thinking on/off, streaming.
- [x] Training:
  - [x] JSONL readers for the pretrain and SFT formats, with the SFT loss mask on assistant turns only
  - [x] AdamW, cosine schedule with warmup, gradient accumulation and clipping
  - [x] bf16 autocast
  - [x] checkpoints with resume (stopping only at optimizer steps: the Python trainers lose the accumulated gradient when a save falls mid-accumulation)
- [x] LoRA, selected by module name (shared with section 6), in `model_lora.py`'s file format, with merging.
- [ ] Fixtures against PyTorch:
  - [x] logits of a fixed batch, dense and MoE
  - [x] cached and uncached decoding give the same tokens
  - [x] datasets, and losses, rates and weights after 8 training steps (dense and MoE)
  - [x] LoRA forward, gradients and merging
  - [x] tokenizer and chat template on fixed conversations
- [x] Run the released `minimind-3` weights (dense, MoE, LoRA) and compare greedy output with PyTorch: same tokens (`bench/released.cr`).
- [x] Benchmark on the 4070: training steps 5–15% slower than PyTorch, eager decoding 165 against 257 tokens/s (torch-cr costs ~2–4 µs more per operation).
- [x] Profile decoding: same ~780 operations per token as PyTorch, same time inside them, ~2 µs more per call in torch-cr; both stacks wait on launches.
- [x] CUDA graph decoding (`generate(cuda_graph: true)`): 605 tokens/s for the 64M model at batch 1 on the 4070.
- [x] MoE in the graph without CPU syncs: gathers the chosen experts' weights when token-expert pairs are fewer than experts, else runs every expert: 437 tokens/s at batch 1 (274 running every expert).
- [x] Batched graph decoding: the model reuses its last graph for calls of the same batch size, capacity (rounded up to 128), weights and autocast state; `Tokenizer#pad` left-pads prompts. Graph throughput: 64M 660 / 4,655 / 14,669 / 22,117 new tokens/s at batch 1 / 8 / 32 / 64, MoE 472 / 2,138 / 7,406 / 11,995 (`bench/batched.cr`).
- [ ] Try bfloat16 weights instead of autocast for decoding: autocast converts the float32 weights on every step.
- [ ] Batched scoring for SemIf: option log-probabilities for many rows at once, on the batched graph path.
- [ ] Later in the port: distillation, DPO, GRPO/CISPO (with the section 7 fix), Muon from mini-agi-cr.

## 3. Tokenizer

- [x] Train on a mix (`scripts/prepare_corpus.py`): by bytes 58% English (FineWeb-Edu, Cosmopedia), 30% code (github-code-clean, half Python), 6% Crystal, 5% chat (SmolTalk). The Stack is gated; github-code-clean replaces it.
- [x] Split numbers into single digits (Qwen2's pre-tokenizer, which torch-cr's BPE reads: same ids as Hugging Face on 241 held-out texts).
- [x] Keep the Qwen special tokens in their current order, so the chat template, SemIf and PAW keep working.
- [x] Put the FIM tokens in the buffer slots (ids 27–31): `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|file_sep|>`.
- [x] Measure bytes per token against the old tokenizer: 16k gives 4.39 / 3.29 / 3.11 bytes per token on English / Python / Crystal, against 3.10 / 2.33 / 2.19.
- [ ] Retrain the 16k tokenizer on the final pretraining corpus, or adopt the study's `data/vocab-study/tokenizers/v16384` as the model's tokenizer.

## 4. Pretraining

- [x] Packed pretraining: `scripts/tokenize_corpus.py` writes a flat uint16 token file, `PackedPretrainDataset` cuts it into 1024-token samples (`train_pretrain.py --data_format packed`).
- [ ] Data: FineWeb-Edu, Cosmopedia/SmolLM, python-edu, Stack v2 subsets (Crystal, Python, Rust, Go, C, shell, JSON/YAML).
- [ ] Repeat the Crystal corpus (about 55 MB) 3–5×.
- [ ] Rewrite about 50% of code documents as FIM.
- [ ] Optimizer: Muon for 2D weight matrices, AdamW for embeddings and norms (discussion #752; mini-agi-cr has a Muon fixture).
- [ ] Budget: 2–3B tokens. Measured: 53–58k tokens/s at batch 8 × 1024 (bf16, 4070), so 2–3B tokens take 10–16 hours.
- [x] Short runs checked on UncheatableEval bpb (`scripts/eval_bpb.py`): the study's 300M-token 16k run reaches 1.306 bpb on English and code, the released Chinese-trained minimind-3 about 1.82.
- [ ] Ablation: Muon against AdamW on the same tokens, compared on bpb.

## 5. SFT

- [ ] Data:
  - chat: SmolTalk
  - code: OSS-Instruct, Magicoder
  - tool calls: xLAM, Hermes function-calling, in the existing `<tool_call>` format
- [ ] Check that tool-response turns stay out of the loss in the SFT and agent paths (SmolSwarm: train only on the agent's own turns).
- [ ] One mixed SFT run over chat, code, tools, SemIf and PAW-style tasks instead of separate models.

## 6. SemIf / Jev and PAW

SemIf:

- [ ] Synthetic rows in SemIf's format: `state`, `question`, lettered `options`.
- [ ] Pipeline: propose → solve → review → filter (INTELLECT-4 "Data Factory").
- [ ] Labels from a team of 4 teachers per row: vote fraction as soft target, unanimous answers as hard labels (SmolSwarm).
- [ ] Filter by SmolSwarm's rules: correct answer, clean trace, valid format.
- [ ] Distill with KL on the answer-letter position only (`train_distillation.py`).
- [ ] Shuffle option letters against position bias.
- [ ] Calibrate with SemIf's per-workload temperature.
- [ ] Benchmark against Qwen3-0.6B: accuracy, ECE, latency.

PAW:

- [ ] Rewrite `model/model_lora.py`:
  - [ ] select layers by name, all 7 projections by default (#849)
  - [ ] raise an error when no layer matches
  - [ ] work when `head_dim` is not `hidden_size / num_attention_heads`
- [ ] Export adapters as GGUF (`blk.N.attn_q.weight.lora_a`, `adapter.lora.alpha`).
- [ ] SFT on (pseudo-program, input, output) triples so the base follows program prefixes.
- [ ] Compile programs with paw-cr's FWSP compiler or `compile-by-training`.
- [ ] Load the exported model in paw-cr `Qwen3::Model.load` (`rope_scaling` must be null).
- [ ] Run the paw-cr benchmarks against PAW on Qwen3-0.6B and GPT-2 compact.

## 7. RL

- [ ] Fix #848: with the torch rollout the GRPO/CISPO ratio is exactly 1, so clipping never applies. Add an inner update loop like `train_ppo.py`'s.
- [ ] Check `trainer/train_agent.py` for the same problem (same rollout engine).
- [ ] `verifiers`-style rewards:
  - SemIf: correct answer and calibration
  - PAW: matching input/output pairs
  - code: passing tests
- [ ] Run them on the existing CISPO trainer (prime-rl is too heavy for 12 GB).

## 8. Evaluation

- [ ] Main metric: UncheatableEval-2026-10 bpb, overall and on the code split.
- [ ] lm-eval: HellaSwag, ARC-e, PIQA, always with standard errors (#839).
- [ ] Drop C-Eval and CMMLU (CMMLU no longer loads on current `datasets`).
- [ ] FIM exact match on held-out Crystal.
- [ ] bpb against byte-level mini-AGI on the same documents.
- [ ] Store the exact eval command with every result (#839: the README's command doesn't match its table).

## 9. Export and deploy

- [ ] `scripts/convert_model.py` output loads as Qwen3 in transformers.
- [ ] GGUF via llama.cpp, loaded through mem-kernel's model path.
- [ ] Browser run with wllama.

## 10. Experiments

- [ ] Baseline for mini-agi-exp: pretrain, then per-repo LoRA or continued pretraining, scored on the `run3.sh` pairs against mini-AGI's online learning.
- [ ] mem-kernel extractor: distill a small fact extractor, export to GGUF, replace the 1.3 GB default models.
- [ ] Tool router: tool choice for `toolcall`, or natural language to shell for crish, trained with `train_agent.py`.
- [ ] Crystal completion: treesitter-lsp completions and repo-map reranking.
- [ ] Hybrid linear attention: about 3 Gated DeltaNet layers per full-attention layer (#704), aimed at paw-cr `qwen35`.
  - [ ] Fixed-size state for SemIf: one evidence state shared by many questions.
  - [ ] Measure repetition and exact-recall loss against the dense model.
  - [ ] Get the `fla` and `causal-conv1d` kernels working on the 4070 (the PyTorch fallback is slow).
- [ ] dLM (#618): masked-diffusion fine-tune for code infilling.
  - [ ] Freeze the FFN and train attention only, then Q/K only.
  - [ ] Compare with FIM in the normal model: quality and latency.
  - [ ] Try a small Q/K adapter as a PAW program.
- [ ] Vision (MiniMind-V): retrain the SigLIP2 projector on the new base for screenshot decisions (poltergeist, tuimg). Adds the frozen ~90M encoder.
- [ ] SmolSwarm-style self-distillation from filtered team transcripts. Only on a larger base; 64M models can't hold the format.
- [ ] Dense against MoE, only if needed: #838 found the released MoE routes 3.8× more unevenly than at init, #839 found no significant gain over dense.
- Skipped: MiniMind-O (speech).
