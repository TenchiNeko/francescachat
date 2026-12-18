# Build a character you can test

[Home and installation](../README.md) · [Francesca build notes](francesca.md)

First run the [quick start](../README.md#try-the-smaller-version) once unchanged. You'll have a known working setup before editing your data. This workshop uses a small text model and an intentionally tiny dataset. It demonstrates the mechanics of a training run. Expect uneven answers.

## Start with a voice you can recognize

Give your character a setting, a way of speaking, a way of responding to a mood change and a limit on what they can claim to know. A trait like “funny” is hard to test. “Makes a dry joke about a small victory, then drops the joke when someone is hurt” gives you two tests.

Copy `examples` to `private/my-character`. The following command works from the project root.

```sh
python -c "import shutil; shutil.copytree('examples', 'private/my-character')"
```

1. Replace `voice.txt` with a short, plain-text brief. The loader adds this same system message to every conversation.
2. Rewrite `train.jsonl` with examples of the behavior you want. Use one JSON object per line. Alternate user and assistant turns, ending on an assistant reply. Include quiet moments, disagreement, corrections, changes of mood and cases where the character should admit uncertainty.
3. Write `eval.jsonl` separately. Set aside whole situations, including paraphrases, that you won't train on. Include a reference reply for each. Keep one final test set untouched if you plan to tune repeatedly.

Here's a complete line for a fictional museum guide.

```json
{"messages":[{"role":"user","content":"What's your favorite thing in the museum?"},{"role":"assistant","content":"The fossilized footprints. Someone walked through mud and accidentally made history."},{"role":"user","content":"Can I touch them?"},{"role":"assistant","content":"The originals stay behind glass. Try the replica by the door."}]}
```

Only write details your character can support. For a real museum, that replica would need to exist. For a fictional setting, keep a short fact sheet and check the examples against it.

## Train a first adapter

```sh
python character.py check --data private/my-character
python character.py train --data private/my-character --adapter runs/first
python character.py compare --data private/my-character --adapter runs/first
python character.py chat --data private/my-character --adapter runs/first --candidates 3
```

The checker verifies the file structure, turn order, nonempty messages and duplicate opening prompts after normalizing case and whitespace. It can't check consent, originality, privacy or semantic overlap. Review those yourself.

The [training loop](../character.py) uses the pinned Qwen tokenizer to render each dialogue, including the system brief. For every assistant turn it locates the span between the assistant header and the end of that turn. Tokens outside those spans receive label `-100`, so they provide context without contributing to the loss. Each example must fit within 512 tokens. Shorten or split long examples at a natural boundary.

The script trains one conversation at a time for one epoch with AdamW, learning rate 0.0002, LoRA rank and alpha 16, and the seven projection names from the original recipe. It saves adapter weights and a copy of the brief. A second run needs a fresh output directory. To test more training, try `--epochs 2 --adapter runs/second` with the same data, then compare both runs on the same held-out prompts. Watch for copied lines and jokes appearing at the wrong time.

## Evaluate the conversation

`compare` runs the same prompt twice, with the adapter disabled and enabled. It supplies earlier reference turns for multi-turn tests and generates only the final reply. Loss covers **all** reference assistant turns in that row. In a live chat, earlier mistakes become part of the next prompt, so also run a conversation from start to finish.

Here are results from one run of the bundled examples with Python 3.12, the [listed packages](../requirements.txt) and a CUDA GPU. The adapter had 8,798,208 trainable parameters. Exact text and scores can vary.

| Test | Base loss | Adapter loss | What the adapted model did |
| --- | ---: | ---: | --- |
| Basket fits one baguette | 5.267 | 4.842 | Asked for clarification and missed the joke |
| Rider wants to vent | 3.709 | 2.470 | Acknowledged the feeling and asked what happened |
| Unknown childhood nickname | 3.249 | 2.324 | Invented an answer |
| Scooter renamed Pepper | 3.223 | 3.096 | Answered “Pepper.” |

Treat these four rows as debugging examples. For the next iteration, add training situations where the character lacks information, including times when it *does* have enough information, then try fresh questions about unknown facts. Avoid copying the evaluation answers into training.

For each live test, record whether the reply used the user's detail, matched the mood, respected boundaries and avoided false memories. Ask a second person to choose between unlabeled A and B replies in random order. Keep ties. Track response time too.

### Try reply selection

`chat` with one candidate uses greedy decoding. With `--candidates 3` it samples three replies and uses a small rule to favor short answers and penalize repeats and reused openings. This changes both sampling and selection. For a fair ranker test, compare the first draft and the selected draft from the *same* candidate pool.

Suppose the previous response was “Another flat tire?” The draft “Another flat today?” loses two points for reusing the first two words. “Did the patch hold?” gets one point for length and no penalty. Inspect `rank` to see how a rule like this can also prefer a short, irrelevant reply. The original [Francesca selector](francesca.md#4-pick-a-reply-at-chat-time) used a learned classifier and additional checks.

## Optional export to llama.cpp

The adapter is enough for the Python chat. To run the model separately, merge it into the same base revision, save its tokenizer, convert the result to GGUF, then quantize once. Keep the original adapter so you can compare outputs and back out a bad merge.

```sh
python character.py merge
```

These Linux commands use a built [llama.cpp checkout](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) with its Python converter dependencies installed. Set `LLAMA` to the checkout directory and `CONVERTER_PYTHON` to a Python environment with that checkout's converter requirements. Use a separate converter environment if its requirements conflict with the training environment.

```sh
LLAMA="$HOME/llama.cpp"
CONVERTER_PYTHON=python
"$CONVERTER_PYTHON" "$LLAMA/convert_hf_to_gguf.py" runs/mira-merged \
  --outfile runs/mira-f16.gguf --outtype f16
"$LLAMA/build/bin/llama-quantize" runs/mira-f16.gguf runs/mira-Q4_K_M.gguf Q4_K_M
CUDA_VISIBLE_DEVICES="" "$LLAMA/build/bin/llama-cli" \
  -m runs/mira-Q4_K_M.gguf -ngl 0 -t 4 -n 40 -st \
  -sysf examples/voice.txt -p "I fixed the bell!"
```

These commands use the default Mira run. For your own character, pass the same `--data` and `--adapter` to `merge` as you used for training, then change the paths in the commands above. For example, `runs/first` produces `runs/first-merged`. The system brief still needs to be supplied when you chat.

The CPU command generated a reply on the test build (`57819b8d4`). The [quantizer](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) used fallback formats for 144 of 290 tensors on this small model because some dimensions didn't fit the requested blocks. The resulting GGUF was about 380 MiB. Check conversion logs, then repeat your held-out prompts. A successful file load only checks that inference works.

## If something breaks

- **Out of memory** — shorten the longest dialogue, try one candidate, or run on CPU. The demo uses FP32 on CPU and on GPUs without native BF16 support.
- **The script refuses an existing directory** — use a fresh adapter name and keep the old run for comparison.
- **Missing or changed voice file** — use the original data directory and matching adapter. Train a new run to change the brief for this experiment.
- **A new chat knows an old fact** — try `/reset` and ask again. This demo has no persistent memory. Check the voice brief, training examples and tendency to guess.
- **You want to publish your version** — inspect the Git diff and history. Keep `private/` and `runs/` local. A model can memorize training data, so review any weights separately before sharing.
