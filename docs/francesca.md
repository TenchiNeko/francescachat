# How Francesca v1 worked

[Home](../README.md) · [Build a smaller version](workshop.md)

A model can sound convincing for one message and then open the next five with the same phrase. Or it can have a beautiful voice and forget the one detail that mattered. Those problems need different fixes. Here's how the original project tackled them.

## 1. Give the character different situations to react to

The scenario generator varied who was speaking, their topic, emotional state, writing style, setting, relationship dynamic and the kind of response Francesca should give. It could generate an opener and follow-ups. This makes it possible to test whether the character changes tone when the conversation changes.

Take a single topic, a bike ride. These are fresh examples for the workshop.

| User | What the reply should do | Possible reply |
| --- | --- | --- |
| “Made it up the hill without stopping!” | Celebrate a detail | “The hill has filed a formal complaint.” |
| “I made it up the hill. Dad would've loved the view.” | Notice a shift in mood | “What would he have pointed out first?” |
| “No pep talk. My knee gave out halfway up.” | Respect a boundary | “Okay, no pep talk. That sounds frustrating.” |

Write the second and third turns too. Try a one-word correction, a change of subject and a request to stop joking. If every reply ends in a question, the character will eventually sound like an interviewer.

## 2. Separate conversations from preferences

The project stored two different kinds of examples as JSON Lines, one record per line.

| Recovered snapshot | Records | Meaning |
| --- | ---: | --- |
| Initial supervised fine-tuning (SFT) file | 18,077 | Conversations with role-tagged messages |
| Clean SFT file | 17,995 | 2,494 had one assistant reply. 15,501 had two or more, up to 12 |
| Regraded v3 preference file | 63,680 | Prompts with a preferred and a rejected reply plus scores |
| Separate background collection | 149,579 | Automatically scored pairs accumulated by an idle worker |

These are file counts. Versions can overlap. The counts don't tell us how many rows reached a particular training run. The background collector produced data when capacity was available. It didn't update the language model after each chat.

An SFT example demonstrates what the character **should say**. The [workshop JSONL](../examples/train.jsonl) stores the turns and adds a shared system message from [voice.txt](../examples/voice.txt) when it loads them. The original clean data already had a system message.

A preference pair demonstrates **which of two drafts works better**. Here is an invented, simplified pair.

```json
{
  "prompt": [{"role": "user", "content": "No advice please. Rough ride home."}],
  "chosen": "Okay. I'll put the tools down and listen.",
  "rejected": "Here are five ways to improve your commute."
}
```

One collection script sampled two drafts at temperatures 0.7 and 0.9 for the same scenario. It graded both and skipped the pair when the score gap was below 0.05. That's a useful way to collect candidates, but automatic scores reflect the grader's biases. Review a sample blind, especially cases where the longer answer wins despite ignoring the request.

## 3. Teach the voice with LoRA

Supervised fine-tuning trains the model to predict words in the example conversations. [LoRA](https://huggingface.co/docs/peft/v0.18.0/package_reference/lora) freezes the original weights and learns small updates to selected layers. The updates can be saved as an adapter, tested against the original model, then merged into a copy for deployment.

The recovered Unsloth training script specified the following configuration.

| Setting | Value in the script |
| --- | --- |
| Starting checkpoint | `huihui-ai/Huihui-Qwen3.5-27B-abliterated`, 16-bit load |
| Context and labels | 4,096 tokens, full formatted text, padding masked with `-100` |
| LoRA | Rank 16, alpha 16, dropout 0, no bias |
| Target projections | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Batch | 2 examples per device, 4 gradient accumulation steps |
| Training | 1 epoch, learning rate 0.0002, cosine schedule, 50 warmup steps |
| Memory and optimizer | Gradient checkpointing, BF16 requested, 8-bit AdamW |
| Reproducibility | Seed 3407, save every 500 steps, keep 3 checkpoints |

**What I can verify.** The model file and loader log identify Francesca v1 as a merged Qwen3.5 model with about 26.9 billion parameters, served by llama.cpp from a Q4_K_M GGUF file of about 16.55 GB. That file size describes the deployment artifact. It doesn't tell you how much memory training took.

**Where the record stops.** The surviving training log ends when the trainer can't find its formatted `text` file. The clean source contains `messages` instead. A separate archived base GGUF also has a different checkpoint label from the training script. There's no complete chain linking a precise source revision, data split and successful run to the final file. Treat the table as a recovered recipe. The exact final training configuration remains unverified.

For a fresh build, use the base tokenizer's [chat template](https://huggingface.co/docs/transformers/v4.57.3/en/chat_templating) to turn roles into tokens. Print one rendered **synthetic** conversation and inspect the assistant boundaries first. The workshop does this conversion in memory and trains on assistant replies only. That's a deliberate change from the archived full-text script.

## 4. Pick a reply at chat time

The names of several preference files include “DPO,” short for direct preference optimization. The code I could verify uses pairs to train a **separate random forest classifier**. I found no completed DPO run that would establish that those pairs changed the language model's weights.

The ranker training script labeled chosen responses 1 and rejected responses 0. It extracted features such as length, question use, concrete language and repeated stock phrases. Its forest used 200 trees, a maximum depth of 12 and at least 10 samples per leaf. A separate experiment used word sequences and logistic regression as an extra scoring signal.

The chat server used a sequence like this.

1. Assemble the character instructions, conversation stage, recent turns, language cues and relevant memories.
2. Generate up to three candidates in parallel. A slower or busier server reduced that to two or one. One draft was sampled a little cooler for variety.
3. Check for contradictions with the character's biography. Score the remaining drafts with the ranker, reward signals when available, a novelty bonus and penalties for familiar openings.
4. Compare the top draft with recent replies. The loop detector looked at windows of five and twelve replies. When a rewrite was triggered, it had to clear additional checks and improve the repetition score before replacing the first version.

For example, “So tell me, how did it go?” and “So tell me, what happened next?” aren't duplicates, but using that opener every turn is conspicuous. Changing the wording of the question alone won't fix it. A specific observation might work better than another question.

**One improvement for a rebuild.** The saved ranker script split individual answers into training and test sets. Split by prompt or scenario family *before* expanding the pairs instead. Otherwise one half of a pair can land in each set. Measure how often the preferred draft wins on entirely new situations, and compare against always taking the first draft. Audit the features used in training and serving together. The historical trainer defaulted the scenario feature to casual while the server inferred it.

## 5. Remember details outside the model

A separate memory component asked a smaller summarizer to extract facts, stored them in SQLite by session, reinforced facts when topics returned and reduced old weights over time. It capped stored memories at 50 per session and selected a smaller set for the prompt. Language handling also lived in the application, including explicit language changes and filtering conflicting history.

For a new app, test this with a temporary fact like “My bike is yellow.” Correct it to blue. Ask again, then start a different session and ask again. The first session should say blue. The second should say it doesn't know. Keep memory opt-in, isolate users, support correction and deletion, and avoid saving sensitive information. The workshop keeps only the last four exchanges in process and writes no conversation log.

## 6. Know which part to change

| Symptom | First experiment |
| --- | --- |
| Every reply sounds like customer support | Compare the base and adapter with the same brief. Revise examples that sound generic. |
| First reply is great, sixth reply repeats it | Inspect all drafts. If a fresh one exists, change selection. If all repeat, inspect history and add varied follow-ups. |
| A corrected fact keeps returning | Inspect the context and stored memory before training again. |
| One language works and another drifts | Test language switches with native reviewers and inspect the history being supplied. |
| The adapter works but the export sounds wrong | Compare the exact prompt, special tokens and stop conditions before and after conversion. |

[Try it on a small model →](workshop.md)
