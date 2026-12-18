# How I built FrancescaChat

People ask how I got Francesca to sound like the same person across a whole conversation. The short answer is that I split the job into three parts. **Examples teach the voice. Context tells her what just happened. A reply selector catches habits that get annoying by turn ten.**

For instance, imagine telling a character, “I came last in my first race.” A playful voice might be fun most days. Here, it matters whether the character can put the jokes away. And if your next message is “Everyone had packed up,” a good reply should pick up on the empty finish line. That's why I care so much about the *second* reply in a training conversation.

[Read the Francesca build notes](docs/francesca.md) for the original 27B model, data counts, LoRA settings, preference ranker, memory and repetition checks. Or [build your own character](docs/workshop.md) with the small working example below.

## Where the behavior comes from

```mermaid
flowchart LR
    A["Example conversations"] --> B["LoRA fine-tuning"]
    B --> C["Character model"]
    D["Voice + recent turns + relevant memories"] --> C
    C --> E["1 to 3 drafts"]
    F["Preference pairs"] --> G["Reply ranker"]
    G --> H["Score drafts and check repetition"]
    E --> H
    H --> I["Reply"]
```

Francesca v1 ran as a merged **Qwen3.5 27B** model in Q4_K_M GGUF format. The application handled memory and reply selection. A copy of the weights alone would leave out those parts.

## Try the smaller version

The example teaches **Mira**, a fictional AI who runs a bicycle shop at night. It uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), 12 original training conversations and four held-out tests. You can inspect every example in a few minutes. No Francesca weights, private prompts, user messages or production services are included.

With Python 3.12, run these commands from the project root. The first two work without downloading a model.

```sh
python character.py check
python -m unittest -v
```

Create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the following.

```sh
python -m pip install -r requirements.txt
python character.py train
python character.py compare
python character.py chat --candidates 3
```

The first training run downloads roughly 1 GB of model weights plus tokenizer files. Allow additional space for PyTorch and its dependencies. The script uses CUDA when available and otherwise runs on CPU, which can be slow. The adapter goes in `runs/mira/`. Use `/reset` to clear the chat or `/quit` to exit.

## What to look for

In one test run, the small model correctly picked up a scooter's new name, Pepper, after a correction. It also confidently made up a childhood nickname it had never been told. Both examples got lower loss after training. **Read the answers.** A lower loss means the model assigned more probability to the reference words. It can still choose a bad reply.

| If you want to… | Start here |
| --- | --- |
| Understand what was actually trained | [Original build and evidence](docs/francesca.md) |
| Change the character | [Voice brief](examples/voice.txt) and [training conversations](examples/train.jsonl) |
| See how the assistant tokens are selected for training | [`encode` and `train` in character.py](character.py) |
| Test a new voice and export a GGUF | [Workshop](docs/workshop.md) and [held-out prompts](examples/eval.jsonl) |

This is a teaching project. Use invented conversations or material you have permission to use. Keep personal data, voice samples, logs, account details and trained artifacts out of public commits. Check the terms for the particular base model and any data or weights you plan to share.
