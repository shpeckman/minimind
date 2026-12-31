"""Trains a byte-level BPE tokenizer for MiniMind.

The special tokens keep MiniMind's ids and order (chat, vision, audio, tool and thinking tokens), so the chat
template, SemIf and PAW work unchanged; the fill-in-the-middle tokens take the first reserved slots. The
pre-tokenizer is Qwen2's by default: NFC, single digits, words, punctuation runs and whitespace split
apart, then byte-level BPE. tokenizer_config.json is written from a template, by default MiniMind's own,
so the chat template and the special-token names carry over unchanged.

    python trainer/train_tokenizer.py --data data/corpus/train.jsonl --max_bytes 400000000 \\
        --vocab_size 16384 --out_dir data/tokenizers/v16384
"""
import argparse
import json
import os
import sys

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEMPLATE = os.path.join(HERE, "..", "model", "tokenizer_config.json")
SPECIAL_TOKENS_NUM = 36

# MiniMind's special tokens, in their id order; the first 21 are marked special.
SPECIAL_TOKENS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
    "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>",
    "<tts_text_bos_single>",
]
ADDITIONAL_TOKENS = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"]
FIM_TOKENS = ["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|file_sep|>"]

# Qwen2's pre-tokenizer split, which the Crystal port's Torch::BPE reads too.
QWEN2_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
               r"\s*[\r\n]+|\s+(?!\S)|\s+")


def all_special_tokens(special_tokens_num=SPECIAL_TOKENS_NUM):
    """Returns the special tokens in id order: MiniMind's, the FIM tokens, then reserved buffers."""
    named = SPECIAL_TOKENS + ADDITIONAL_TOKENS + FIM_TOKENS
    if len(named) > special_tokens_num:
        raise ValueError(f"{len(named)} named special tokens do not fit in {special_tokens_num} slots")
    return named + [f"<|buffer{i}|>" for i in range(1, special_tokens_num - len(named) + 1)]


def get_texts(paths, max_bytes=0):
    """Yields the texts of JSON Lines *paths*, {"text": ...} or {"conversations": [{"content": ...}]}, up to
    *max_bytes* (0: all).

    Raises ValueError when no line holds text, which would train a vocabulary without merges.
    """
    used = count = 0
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if max_bytes and used >= max_bytes:
                    return
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "text" in data:
                    text = str(data["text"])
                else:
                    text = "\n".join(m.get("content") for m in data.get("conversations", []) if m.get("content"))
                if text.strip():
                    used += len(text.encode("utf-8"))
                    count += 1
                    yield text
    if count == 0:
        raise ValueError(f'no usable text in {", ".join(map(str, paths))}: each line should be {{"text": ...}} '
                         f'or {{"conversations": [{{"role": ..., "content": ...}}, ...]}}')


def train_tokenizer(paths, out_dir, vocab_size, *, max_bytes=0, pre_tokenizer="qwen2", template=DEFAULT_TEMPLATE,
                    special_tokens_num=SPECIAL_TOKENS_NUM):
    """Trains the tokenizer on *paths* and writes tokenizer.json and tokenizer_config.json to *out_dir*."""
    specials = all_special_tokens(special_tokens_num)
    tokenizer = Tokenizer(models.BPE())
    if pre_tokenizer == "qwen2":
        tokenizer.normalizer = normalizers.NFC()
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(QWEN2_SPLIT), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
    elif pre_tokenizer == "bytelevel":
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    else:
        raise ValueError(f"unknown pre_tokenizer {pre_tokenizer!r}; use qwen2 or bytelevel")
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, show_progress=True,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=specials)
    tokenizer.train_from_iterator(get_texts(paths, max_bytes), trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    tokenizer.add_special_tokens(SPECIAL_TOKENS)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "tokenizer.json")
    tokenizer.save(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for token in data.get("added_tokens", []):
        token["special"] = token["content"] in SPECIAL_TOKENS
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    for i, token in enumerate(specials):
        if tokenizer.token_to_id(token) != i:
            raise RuntimeError(f"special token {token} got id {tokenizer.token_to_id(token)}, expected {i}")
    with open(template, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["added_tokens_decoder"] = {
        str(i): {"content": token, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False,
                 "special": token in SPECIAL_TOKENS}
        for i, token in enumerate(specials)
    }
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print(f"Trained a {tokenizer.get_vocab_size()}-token tokenizer into {out_dir}.", file=sys.stderr)


def eval_tokenizer(tokenizer_dir):
    """Prints a chat template rendering, its round trip, compression on a few samples and streaming decoding."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    messages = [
        {"role": "system", "content": "You are an excellent chatbot, always providing me with correct responses!"},
        {"role": "user", "content": 'Where do you come from?'},
        {"role": "assistant", "content": 'I come from the Moon'},
        {"role": "user", "content": 'Where exactly are you from?'},
        {"role": "assistant", "content": 'I come from Earth'}
    ]
    new_prompt = tokenizer.apply_chat_template(messages, tokenize=False)
    print('-' * 100)
    print(new_prompt)
    print('-' * 100)
    print('tokenizer vocabulary size:', len(tokenizer))
    model_inputs = tokenizer(new_prompt)
    print('encoder length:', len(model_inputs['input_ids']))
    response = tokenizer.decode(model_inputs['input_ids'], skip_special_tokens=False)
    print('decoder consistency:', response == new_prompt, "\n")
    print('-' * 100)
    print('Compression Ratio Test (Chars/Tokens):')
    test_texts = [
        # Code samples
        "def top_k_logits(logits, k):\n    if k <= 0:\n        return logits\n    values, _ = torch.topk(logits, k, dim=-1)\n    threshold = values[..., -1, None]\n    return logits.masked_fill(logits < threshold, float('-inf'))\n\n\nclass RMSNorm(nn.Module):\n    def __init__(self, dim: int, eps: float = 1e-6):\n        super().__init__()\n        self.eps = eps\n        self.weight = nn.Parameter(torch.ones(dim))\n\n    def forward(self, x):\n        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)\n",
        # English prose samples
        "Interstellar travel refers to navigation within or between galaxies. Due to the vastness of space, traditional chemical rocket propulsion is insufficient for interstellar travel. Scientists have proposed various solutions, including ion thrusters, nuclear thermal rockets, and even concepts utilizing antimatter as an energy source. Additionally, sci-fi concepts such as warp drives and wormhole travel are frequently explored in theoretical physics research. Although human footprints are currently limited to the Moon, breakthroughs in nuclear fusion technology and materials science will make traveling to Mars and even the farther edges of the solar system possible.",
        "Large language models (LLMs) are a type of artificial intelligence (AI) trained on vast amounts of text data to understand and generate human-like language. These models use deep learning techniques, specifically transformers, to process and predict the next word in a sequence. LLMs like GPT-4, Llama, and Claude have demonstrated remarkable capabilities in coding, translation, and creative writing. However, they also face challenges such as hallucinations, where the model generates factually incorrect information, and the need for significant computational resources.",
        "The development of sustainable energy is crucial for the future of our planet. As climate change continues to impact global weather patterns, transitioning from fossil fuels to renewable sources like solar, wind, and hydroelectric power has become an urgent priority. Innovations in battery storage technology and smart grid management are essential to ensure a reliable energy supply. International cooperation and policy frameworks are also necessary to drive the global shift towards a greener economy and reduce carbon emissions.",
        "Python is a high-level programming language known for its concise syntax and powerful ecosystem. It is widely used in data science, machine learning, and web development. Developers can leverage libraries such as NumPy, Pandas, and PyTorch to quickly build complex applications. Learning Python is an enjoyable process because its code reads like English. Whether you are a beginner or an expert, Python offers something for everyone.",
    ]
    total_compression = 0
    for i, text in enumerate(test_texts):
        encoded = tokenizer.encode(text)
        compression_ratio = len(text) / len(encoded)
        total_compression += compression_ratio
        print(f"Sample {i+1} | Chars: {len(text):4} | Tokens: {len(encoded):3} | Compression Ratio: {compression_ratio:.2f}")
    print(f"Average compression ratio: {total_compression / len(test_texts):.2f}")
    print('-' * 100)
    print('Streaming decoding (byte buffering) test:')
    token_cache = []
    for tid in model_inputs['input_ids']:
        token_cache.append(tid)
        current_decode = tokenizer.decode(token_cache)
        if current_decode and '\ufffd' not in current_decode:
            display_ids = token_cache[0] if len(token_cache) == 1 else token_cache
            raw_tokens = [tokenizer.convert_ids_to_tokens(int(t)) for t in token_cache]
            print(f'Token ID: {str(display_ids):15} -> Raw: {str(raw_tokens):20} -> Decode Str: {current_decode}')
            token_cache = []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", default=[os.path.join(HERE, "..", "dataset", "sft_t2t_mini.jsonl")],
                        help="JSON Lines files of {\"text\": ...} or {\"conversations\": [...]}")
    parser.add_argument("--max_bytes", type=int, default=0, help="bytes of text to train on, 0 for all")
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--out_dir", default=os.path.join(HERE, "..", "model_learn_tokenizer"))
    parser.add_argument("--pre_tokenizer", choices=["qwen2", "bytelevel"], default="qwen2")
    parser.add_argument("--template", default=DEFAULT_TEMPLATE, help="tokenizer_config.json to copy settings from")
    parser.add_argument("--eval", action="store_true", help="print the template, compression and decoding tests")
    args = parser.parse_args()
    train_tokenizer(args.data, args.out_dir, args.vocab_size, max_bytes=args.max_bytes,
                    pre_tokenizer=args.pre_tokenizer, template=args.template)
    if args.eval:
        eval_tokenizer(args.out_dir)


if __name__ == "__main__":
    main()
