"""Small LoRA workshop. 'check' needs only Python's standard library."""
import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LIMIT = 512
SEED = 3407


def load_data(folder):
    voice = (folder / "voice.txt").read_text(encoding="utf-8").strip()
    if not voice:
        raise ValueError("Empty voice.txt")
    seen = set()
    splits = {}
    for split in ("train", "eval"):
        rows = []
        path = folder / f"{split}.jsonl"
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            where = f"{path}:{i}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{where} invalid JSON") from exc
            messages = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(messages, list) or not messages or len(messages) % 2:
                raise ValueError(f"{where} expected complete user/assistant pairs")
            for j, m in enumerate(messages):
                role = ("user", "assistant")[j % 2]
                if (not isinstance(m, dict) or set(m) != {"role", "content"}
                        or m["role"] != role or not isinstance(m["content"], str)
                        or not m["content"].strip() or "<|" in m["content"]):
                    raise ValueError(f"{where} invalid {role} message at position {j + 1}")
            key = " ".join(messages[0]["content"].casefold().split())
            if key in seen:
                raise ValueError(f"{where} duplicate opening prompt across data")
            seen.add(key)
            rows.append([{"role": "system", "content": voice}, *messages])
        if not rows:
            raise ValueError(f"{path} is empty")
        splits[split] = rows
    return voice, splits


def encode(tok, messages):
    """Score only the assistant text and end-of-turn markers, including earlier turns."""
    ids = tok.apply_chat_template(messages, tokenize=True)
    if len(ids) > LIMIT:
        raise ValueError(f"{len(ids)} tokens exceeds {LIMIT}. Shorten this conversation.")
    labels = [-100] * len(ids)
    for i in range(2, len(messages), 2):
        prefix = tok.apply_chat_template(messages[:i], add_generation_prompt=True)
        turn = tok.apply_chat_template(messages[:i + 1])
        if ids[:len(prefix)] != prefix or ids[:len(turn)] != turn or len(prefix) >= len(turn):
            raise ValueError("Chat template changed. Check assistant boundaries.")
        labels[len(prefix):len(turn)] = ids[len(prefix):len(turn)]
    return ids, labels


def train(model, tok, splits, output, epochs):
    import torch
    from peft import LoraConfig, get_peft_model

    batches = [encode(tok, row) for row in splits["train"]]
    config = LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4)
    model.train()
    for epoch in range(epochs):
        random.shuffle(batches)
        total = 0.0
        for ids, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=torch.tensor([ids], device=model.device),
                         labels=torch.tensor([labels], device=model.device),
                         use_cache=False).loss
            if not math.isfinite(loss.item()):
                raise ValueError("Non-finite loss. Stop and check the data and precision.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1} mean training loss {total / len(batches):.4f}")
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output)
    (output / "voice.txt").write_text(splits["train"][0][0]["content"], encoding="utf-8")
    print(f"Saved adapter in {output}")


def reply(model, tok, history, count=1):
    import torch

    inputs = tok.apply_chat_template(history, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(model.device)
    start = inputs.input_ids.shape[1]
    if start > 2048:
        raise ValueError("Chat exceeds the workshop limit. Shorten the input or use /reset.")
    sampling = {} if count > 1 else dict(temperature=None, top_k=None, top_p=None)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=64, do_sample=count > 1,
                                 num_return_sequences=count, pad_token_id=tok.eos_token_id,
                                 **sampling)
    return [x.strip() for x in tok.batch_decode(outputs[:, start:], skip_special_tokens=True)]


def compare(model, tok, rows):
    import torch

    for row in rows:
        ids, labels = encode(tok, row)
        context = row[:-1]
        print("\nUser:", context[-1]["content"])
        for name, base in [("Base", True), ("Adapter", False)]:
            with model.disable_adapter() if base else nullcontext(), torch.inference_mode():
                loss = model(input_ids=torch.tensor([ids], device=model.device),
                             labels=torch.tensor([labels], device=model.device)).loss
                answer = reply(model, tok, context)[0]
            print(f"{name} (loss {loss.item():.3f}): {answer}")
        print("Reference:", row[-1]["content"])


def rank(draft, recent):
    """Transparent demonstration of two signals. No trained classifier here."""
    words = draft.lower().split()
    if not words:
        return -100
    score = 1 if 3 <= len(words) <= 35 else 0
    for old in recent:
        if old.lower() == draft.lower():
            return -10
        if words[:2] == old.lower().split()[:2]:
            score -= 2
    return score


def chat(model, tok, voice, count):
    history = [{"role": "system", "content": voice}]
    print("Local chat. /reset clears context. /quit exits.")
    while True:
        try:
            user = input("You: ").strip()
        except EOFError:
            break
        if user == "/quit":
            break
        if user == "/reset":
            history = history[:1]
            continue
        if not user:
            continue
        context = history + [{"role": "user", "content": user}]
        try:
            drafts = reply(model, tok, context, count)
        except ValueError as exc:
            print(exc)
            continue
        recent = [m["content"] for m in history if m["role"] == "assistant"]
        best = max(drafts, key=lambda x: rank(x, recent))
        if not best:
            print("No reply. Try a shorter prompt.")
            continue
        print("Character:", best)
        history = [history[0]] + (context[1:] + [{"role": "assistant", "content": best}])[-8:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "train", "compare", "chat", "merge"])
    parser.add_argument("--data", type=Path, default=Path("examples"))
    parser.add_argument("--adapter", type=Path, default=Path("runs/mira"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--candidates", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    voice, splits = load_data(args.data)
    print(f"Checked {len(splits['train'])} training and {len(splits['eval'])} held-out conversations")
    if args.action == "check":
        return
    if args.action == "train":
        if args.adapter.exists() or args.epochs < 1:
            parser.error("Use a new adapter directory and at least one epoch.")
    else:
        saved = args.adapter / "voice.txt"
        if not saved.exists() or saved.read_text(encoding="utf-8") != voice:
            parser.error("Train first and use the same voice.txt and adapter for this run.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, dtype=dtype, use_safetensors=True
    ).to(device)
    if args.action == "train":
        train(model, tok, splits, args.adapter, args.epochs)
        return

    from peft import PeftModel

    model = PeftModel.from_pretrained(model, args.adapter).eval()
    if args.action == "compare":
        compare(model, tok, splits["eval"])
    elif args.action == "merge":
        target = args.adapter.parent / (args.adapter.name + "-merged")
        target.mkdir(exist_ok=False)
        model.merge_and_unload(safe_merge=True).half().save_pretrained(target)
        tok.save_pretrained(target)
        print(f"Saved merged model and tokenizer in {target}")
    else:
        chat(model, tok, voice, args.candidates)


if __name__ == "__main__":
    main()
