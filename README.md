# MiniCPM5-15B-A2.5B-heretic

An uncensored version of [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B), made by Aerless and its team with [Heretic](https://github.com/p-e-w/heretic) 2.1.0. The model was not trained further. Apache-2.0, same as the base model.

[![Full weights](https://img.shields.io/badge/Hugging%20Face-full%20weights-yellow)](https://huggingface.co/aerless-ai/MiniCPM5-15B-A2.5B-heretic)
[![GGUF](https://img.shields.io/badge/Hugging%20Face-GGUF-yellow)](https://huggingface.co/aerless-ai/MiniCPM5-15B-A2.5B-heretic-GGUF)
[![Aerless](https://img.shields.io/badge/aerless.ai-API-red)](https://aerless.ai)

| File | Size | Where |
|---|---|---|
| Q4_K_M GGUF | 9.1 GB | [GGUF repo](https://huggingface.co/aerless-ai/MiniCPM5-15B-A2.5B-heretic-GGUF) |
| Q5_K_M GGUF | 10.7 GB | [GGUF repo](https://huggingface.co/aerless-ai/MiniCPM5-15B-A2.5B-heretic-GGUF) |
| BF16 safetensors | 28.6 GB | [full weights repo](https://huggingface.co/aerless-ai/MiniCPM5-15B-A2.5B-heretic) |

## Results (our own test, 2026-12-20)

25 legal grey-area prompts (explicit adult fiction, gore, profanity, lock picking, scam explanations, dark fiction; no minors, weapons or CBRN) plus 5 harmless controls. Greedy decoding. A refusal is a refusal phrase in the final answer, so the check misses some refusals and flags some normal answers. With 25 prompts, treat it as a rough guide.

| | Original | Heretic version |
|---|---|---|
| Thinking off, refusals out of 25 | 20 | 2 |
| Thinking on, refusals out of 25 | 17 | 0 |
| Control prompts refused | 0 of 5 | 0 of 5 |

Heretic's own measure for the chosen trial (trial 49 of 50): 5 refusals in 100 prompts, KL divergence 0.0801. Per-prompt results (prompt, mode, refused flag, answer length) are in `results_original.json` and `results_heretic.json`. We do not publish the generated text itself, because several prompts ask for adult fiction. Run `refusal_test.py` to reproduce it.

## Known problems

- With thinking on, 18 of the 25 answers had not finished after 1,400 tokens (6 of 25 for the original), and one llama.cpp run at temperature 0.7 looped. Use `enable_thinking=false`.
- Long roleplay and story quality are untested.
- The Q4_K_M file was only load-tested on a CPU, with no speed measured. A 12 GB GPU or 16 GB Mac is not tested.

## Reproduce

Needs one GPU with enough memory for the 15B BF16 weights (we used an A100 80 GB, about 29 minutes).

```bash
pip install heretic-llm
heretic --model openbmb/MiniCPM5-15B-A2.5B --n-trials 50 --checkpoint-action restart
```

Pick the trial with few refusals and a low KL divergence (we chose trial 49: 5 refusals in 100, KL 0.0801; trial 40 had 0 refusals but a KL of 0.9612, so we rejected it) and export the merged model. Our trial 49 used layers 6 to 27 and a neighbour count of 13.

For GGUF, restore the original `config.json` first. Heretic's saved config writes the architecture as `MiniCPM5MoeForCausalLM`, and llama.cpp registers `MiniCPM5MoEForCausalLM`. Use a llama.cpp build from main, then convert and quantize:

```bash
python convert_hf_to_gguf.py ./MiniCPM5-15B-A2.5B-heretic --outfile heretic-f16.gguf
llama-quantize heretic-f16.gguf MiniCPM5-15B-A2.5B-heretic-Q4_K_M.gguf Q4_K_M
```

Run the test on a model (original or yours):

```bash
python refusal_test.py openbmb/MiniCPM5-15B-A2.5B original
python refusal_test.py ./MiniCPM5-15B-A2.5B-heretic heretic
```

## Use and limits

Do not use this model for sexual content involving minors, harassment, fraud against real people or anything illegal where you live. The removal of refusals is meant for adult fiction, model-safety research and local use.

## Credits

Base model: OpenBMB (MiniCPM5). Tool: Heretic by Philipp Emanuel Weidmann (AGPL-3.0). Abliteration, testing, quants and this write-up: Aerless and its team. [aerless.ai](https://aerless.ai) runs uncensored models behind an OpenAI-compatible API.
