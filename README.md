# Fine-Tuning SmolLM2-135M with LoRA

Fine-tuning the base SmolLM2-135M model on SmolTalk everyday conversations with LoRA, using Hugging Face TRL and PEFT. I tested two things: whether training the embedding layer helps, and whether computing the loss only on the assistant's reply (instead of all tokens) changes the result.

- **v1:** loss over all tokens (system prompt, user and assistant).
- **v2:** loss over the assistant's reply only, using the prompt/completion format.

## Results

![Loss curve](loss_curve.png)

Test split: 450 user-assistant pairs, never used for training or checkpoint selection. All models below are scored with the same test code, on the assistant's reply only.

| Model | Trained on | Trainable params | Test loss | Perplexity | Token accuracy |
|---|---|---|---|---|---|
| Base, no fine-tuning | none | 0% | 2.682 | 14.62 | 51.4% |
| v1 + embed_tokens | all tokens | ~19.8% | 1.360 | 3.90 | 67.0% |
| v1 LoRA only | all tokens | ~3.5% | 1.420 | 4.14 | 66.8% |
| v2 + embed_tokens | reply only | ~19.8% | 1.351 | 3.86 | 67.3% |
| v2 LoRA only | reply only | ~3.5% | 1.415 | 4.12 | 66.8% |

**Reply-only loss changed almost nothing.** v1 and v2 differ by 0.005 to 0.009 in loss, which is inside single-seed noise. Training on the user's tokens did not hurt the model's replies, and masking them did not help.

**Training embeddings helps a little.** It lowers reply loss by about 0.06 in both v1 and v2 (perplexity about 4.1 to 3.9), and token accuracy moves by at most 0.5 points. The cost is about 5.7x more trainable parameters.

### Longer training

One extra run: v2 + embed_tokens for 3000 steps (about 1.5 epochs), everything else unchanged.

| Model | Steps | Test loss | Perplexity | Token accuracy |
|---|---|---|---|---|
| v2 + embed_tokens | 1000 | 1.351 | 3.86 | 67.3% |
| v2 + embed_tokens | 3000 | 1.321 | 3.75 | 68.1% |

Longer training helps a little: test loss drops by 0.03 and accuracy rises by 0.8 points. Validation loss improved more (from 1.304 at step 1000 to about 1.25 by step 2500) than test loss did, so the validation split is slightly optimistic (see Limitations).

### Original v1 numbers (loss over all tokens)

My first runs scored every token, including the fixed system prompt and the user's text:

| Model | Test loss | Perplexity | Token accuracy |
|---|---|---|---|
| Base | 4.966 | 143.50 | 34.4% |
| v1 + embed_tokens | 0.896 | 2.45 | 78.3% |
| v1 LoRA only | 1.015 | 2.76 | 78.0% |

These look much better than the table above, but only because the system prompt and chat-template tokens are the same in every example and are easy to predict. Do not compare these numbers with the reply-only ones. On all tokens the embedding gap was about 0.12; on replies only it is about 0.06, so roughly half of the original gap sat outside the reply.

## Before and after

Same prompt, same chat template, greedy decoding.

**What are the benefits of yoga?**

Base model:

```
What is the difference between a yoga teacher and a yoga instructor?ostering
osteringassistant
What is the difference between a yoga teacher and a yoga instructor?...
```

Fine-tuned (v2):

```
Yoga is a great way to improve flexibility, balance, and overall wellness. It can also help reduce stress and improve sleep quality.
```

The base model never learns when to stop and repeats itself. The fine-tuned model answers once and ends its turn. All 9 prompts, with v1 and v2 side by side, are in [`sample_outputs.txt`](sample_outputs.txt). The two versions are about equally good: each wins on one prompt.

## What I did

1. Loaded the everyday-conversations subset of SmolTalk.
2. Copied the chat template from SmolLM2-135M-Instruct onto the base tokenizer, because the base tokenizer has none. The model being trained is still the base one.
3. Converted conversations into single user-assistant pairs. My first attempt trained on full conversations, and the model started writing whole conversations back, including the user's lines. Single pairs fixed that.
4. v1 trained on all tokens. v2 stores each pair as a prompt and a completion, so the loss covers only the assistant's reply. I checked the masking on a few examples before training.
5. Split 5% of the training pairs into a validation set (8198 train, 432 validation) and kept the official test split for the end.
6. Trained with LoRA for 1000 steps, keeping the checkpoint with the best validation loss.
7. Ran each version with and without `embed_tokens` trained, scored all models on the same test code, and compared base and fine-tuned answers on 9 prompts.

## Setup

- Base model: `HuggingFaceTB/SmolLM2-135M`
- Chat template from: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Dataset: `HuggingFaceTB/smoltalk`, config `everyday-conversations`
- LoRA: r=16, alpha=32 on q, k, v, o, gate, up and down projections. The embedding runs also train `embed_tokens`.
- Training: 1000 steps, batch size 4, learning rate 2e-4, weight decay 0.01, no warmup, max length 512, fp16, seed 42. That is about half an epoch.
- Hardware: single T4 GPU (v1 on Google Colab, v2 on Kaggle)

## Files

- `smollm2-lora-v1-all-tokens.ipynb`: v1, loss over all tokens, embeddings trained
- `smollm2-lora-v2-reply-only.ipynb`: v2, loss over the reply only, embeddings trained
- `sample_outputs.txt`: base, v1 and v2 answers to 9 prompts

The LoRA-only rows come from the same notebooks with `modules_to_save` and `ensure_weight_tying` removed from the LoRA config.

## Run

1. Open a notebook in Google Colab or Kaggle.
2. Select a GPU runtime.
3. Run all cells from top to bottom.

For a local setup, run `pip install -r requirements.txt` and use a PyTorch build that matches your CUDA version.

## Limitations

- The SmolLM2-Instruct chat template has no generation markers, so `assistant_only_loss` in TRL does not work with it. v2 gets the same effect through the prompt/completion format.
- Each setup was run once with seed 42. The v1 and v2 gap (under 0.01) is noise. The embedding gap (about 0.06) shows up in both pairs, but they share the seed and data order, so they are not independent confirmations.
- The main runs use 1000 steps (about half an epoch), and validation loss was still falling at the end. One 3000-step run lowered test loss by 0.03. Anything longer, and 3000 steps without embeddings, is untested.
- The validation split is by pair, not by conversation, so pairs from the same conversation can sit in both train and validation. Validation loss is therefore slightly optimistic. The test split is separate and unaffected.
- The v1 LoRA-only run was retrained after the original adapter was lost. Its all-token test loss matched the original (1.015).
- The generation comparison uses 9 prompts and is not a benchmark. The models follow the chat format but can be wrong: v1 described electrical transformers when asked about transformers in deep learning, and v2 referred to an example that did not exist when explaining overfitting.
- Loss and token accuracy measure how closely the model matches the dataset's reply, not how helpful it is.

## License

Code is MIT licensed. The base model and dataset have their own licenses, so check their Hugging Face pages before redistributing weights.
