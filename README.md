# Train a tiny language model from scratch

The code from the Embracing Low Level video on training a small model on your own computer.
Five short files take you from a text file to a 48.5M-parameter GPT that writes children's stories:

| Step | File | What it does |
|---|---|---|
| 1 | `tokenizer.py` | Trains a byte-level BPE tokenizer with 8,192 tokens |
| 2 | `prepare.py` | Encodes the stories once into `train.bin` / `val.bin` (2 bytes per token) |
| 3 | `model.py` | A small GPT: 14 blocks, width 512, context 512. Run it to print the parameter count |
| 4 | `train.py` | The training loop: memory-mapped data, AdamW, warmup + cosine learning rate, mixed precision, gradient accumulation, checkpoints |
| 5 | `sample.py` | Writes a story from a prompt (temperature 0.8, top-40) |

`gen_samples.py` runs the same prompt through every saved snapshot, to see the model improve.

Video: https://www.youtube.com/@EmbracingLowLevel · Website: https://embracinglowlevel.com

Feel free to read it, run it, and change it for your own task: put your text in `data/train.txt`, a small
slice of it in `data/valid.txt`, and run the steps below from `tokenizer.py` on. MIT licensed.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./get_data.sh          # TinyStories: 22 MB validation + the first 300 MB of training text
python tokenizer.py    # -> data/tok.json
python prepare.py      # -> data/train.bin (~72M tokens), data/val.bin
python model.py        # 48,526,336 parameters
python train.py        # prints validation loss every 100 steps, saves ckpt.pt
python sample.py "Once upon a time"
```

Works on an NVIDIA GPU (CUDA), an Apple Silicon Mac (MPS) or the CPU.

## Which size fits your computer

One training step with `batch=4`, measured on an Apple M5 Mac. Your speed will differ; memory scales
the same way everywhere (16 bytes per parameter, plus activations that grow with `batch`).

| Model | Settings | GPU memory | GPU tokens/s | CPU-only RAM | CPU tokens/s |
|---|---|---|---|---|---|
| 5.4M | `layers=4 d=256 heads=4` | ~1.2 GB | 56,000 | 0.7 GB | 19,000 |
| 14M | `layers=6 d=384 heads=6` | ~1.1 GB | 28,000 | 1.1 GB | 9,500 |
| 48.5M | default | 2.3 GB | 9,700 | 2.1 GB | 2,900 |
| 101M | `layers=16 d=704 heads=11` | 5.1 GB | 5,600 | | |

With 8 GB of memory, the 48.5M model at `batch=4` leaves room for the operating system; with 16 GB,
100M fits. On the CPU, `train.py` stays in 32-bit: 16-bit math is emulated there and was about
90× slower in our test.

## What to expect

The run from the video, with the default settings on an Apple M5 Mac (MPS):

| Step | Validation loss | Time |
|---|---|---|
| 0 | 9.15 | 0 |
| 100 | 3.93 | 5 min |
| 400 | 2.39 | 20 min |
| 800 | 1.90 | 40 min |
| 1,800 | 1.59 | 91 min |

About 10,800 tokens per second, 59M training tokens in total. A sample after training
(`python sample.py "Once upon a time"`):

> Once upon a time, a little girl named Mia found a big box of powder. She put the powder on her
> hands and went to play with her friends. They all had fun together. While they were playing, the
> powder started to grow. It grew bigger and bigger! Mia and her friends were very surprised.

Your numbers will differ a little: the batches are random, and so is sampling.

## Knobs

Everything is a `key=value` argument to `train.py`:

```bash
python train.py layers=4 d=256 steps=1000      # a ~5M model, good for a first try
python train.py batch=8 accum=8                # out of memory? same effective batch, half the activations
python train.py minutes=1                      # train one minute, print tokens per second, stop
```

## Checks while you build

- **Step 0 loss should be about ln(8192) = 9.01.** A random model spreads its guesses evenly over the
  vocabulary. If you see something far from 9, the model or the data is wired wrong.
- **Fixed memory is 16 bytes per parameter** (weight, gradient, and Adam's two moments, 4 bytes each):
  48.5M parameters is about 0.78 GB. Everything above that is activations, which grow with `batch`.
- **Training time is tokens / (tokens per second).** Each step is `batch × accum × 512` tokens.

## Data

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan & Li 2023,
[arXiv 2305.07759](https://arxiv.org/abs/2305.07759)), CDLA-Sharing-1.0. It is downloaded by
`get_data.sh` and not included in this repository.

## License

MIT
