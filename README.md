# Fine-Tuning SmolLM2-135M with LoRA

Fine-tuning the base `SmolLM2-135M` model on SmolTalk everyday conversations with LoRA, using Hugging Face TRL and PEFT. I also tested whether training the embedding layer helps.

## Results
![Loss curve](loss.png)

Test split: 450 user-assistant pairs, never used for training or checkpoint selection.

| Setup                         | Trainable params | Test loss | Perplexity | Token accuracy |
|-------------------------------|------------------|-----------|------------|----------------|
| LoRA + `embed_tokens` trained | ~19.8%           | 0.896     | 2.45.      | 78.3%          |
| LoRA only                     | ~3.5%            | 1.015     | 2.76       | 78.0%          |

Training the embedding layer lowered test loss by about 0.12 (perplexity 2.76 to 2.45), at the cost of far more trainable parameters. Token accuracy is nearly the same, so most of the gain is in how confident the model is, probably on the chat-template tokens that the base model barely saw.

Loss is measured over all tokens, not only the assistant's (see Limitations).

## Before and after

Same prompt, same chat template, greedy decoding.

**What are the benefits of yoga?**

Base model:
```
What is the difference between a yoga teacher and a yoga instructor?ostering
osteringassistant
What is the difference between a yoga teacher and a yoga instructor?...
```

Fine-tuned:
```
The benefits of yoga include improved flexibility, balance, and strength. It can also help reduce stress and anxiety.
```

The base model never learns when to stop and repeats itself. The fine-tuned model answers once and ends its turn.

## What I did

1. Loaded the `everyday-conversations` subset of SmolTalk.
2. Copied the chat template from `SmolLM2-135M-Instruct` onto the base tokenizer as the base tokenizer didnt have one. The model being trained is still the base one.
3. Converted conversations into single user-assistant pairs. My first attempt trained on full conversations, and the model started writing whole conversations back, including the user's lines. Single pairs fixed that.
4. Split 5% of the training pairs into a validation set (8198 train, 432 validation) and kept the official test split for the end.
5. Trained with LoRA for 1000 steps and tracked training and validation loss.
6. Evaluated on the test split and compared base and fine-tuned answers on 9 prompts.

## Setup

- Base model: [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- Chat template from: [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- Dataset: [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), config `everyday-conversations`
- LoRA: r=16, alpha=32 on q, k, v, o, gate, up and down projections
- Training: 1000 steps, batch size 4, learning rate 2e-4, weight decay 0.01, max length 512, seed 42
- Hardware: Google Colab, Tesla T4

## Run

1. Open `fine-tuning-lora.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Run all cells from top to bottom.

For a local setup, run `pip install -r requirements.txt` and use a PyTorch build that matches your CUDA version.

## Limitations

- The chat template has no generation markers, so assistant-only loss was not possible. Loss and perplexity include the user's tokens too.
- Each setup was run once, so the 0.12 gap between them is not averaged over seeds.
- The generation comparison uses 9 prompts and is not a benchmark.
- The model follows the chat format well but can still be wrong. When asked about transformers in deep learning, it described electrical transformers instead.

## License

Code is MIT licensed. The base model and dataset have their own licenses, so check their Hugging Face pages before redistributing weights.
