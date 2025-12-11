# GPT-2 From Scratch (Zero to Hero)

This repo mirrors the training script shown in the nanoGPT / Zero-to-Hero series: it builds a GPT-2–style model in pure PyTorch, prepares a FineWeb-Edu dataset shard, and evaluates on HellaSwag during training.

## What you get
- `train.py`: full GPT-2 model definition + training loop (supports single GPU/CPU and torchrun DDP).
- `fineweb.py`: downloads HuggingFace FineWeb-Edu (sample-10BT), tokenizes with GPT-2 BPE, and writes token shards to `edu_fineweb10B/`.
- `hellaswag.py`: downloads HellaSwag and provides helpers for evaluation.
- `input.txt`: a small sample text (not used by the main training loop).

## Prerequisites
- Python 3.10+ recommended.
- PyTorch 2.1+ with CUDA for GPU training. CPU works for smoke tests but is far too slow for real runs.
- Disk: each 100M-token shard is ~200 MB; the sample-10BT subset will write several GB to `edu_fineweb10B/`.

### Install environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # pick the right CUDA/CPU wheel for your system
pip install transformers datasets tiktoken tqdm numpy requests
```

## Prepare data (FineWeb-Edu)
`fineweb.py` pulls the public *FineWeb-Edu sample-10BT* split and tokenizes it.

```bash
python fineweb.py
```
Outputs:
- Shards in `edu_fineweb10B/` named `edufineweb_{train|val}_000000.npy`, each up to 100M tokens (uint16).

Notes:
- The first shard is treated as `val`, the rest as `train` (see code).
- Tokenizer is GPT-2 BPE via `tiktoken`; documents are delimited with `<|endoftext|>`.

## Train
`train.py` expects the shards in `edu_fineweb10B/` and will log to `log/log.txt` and optionally save checkpoints.

### Single GPU (or CPU)
```bash
python train.py
```
- Auto-selects `cuda` if available, else `mps`/`cpu`.
- Default batch config: global batch ~0.5M tokens (`B=64`, `T=1024`, grad accumulation set from `total_batch_size=524288`).
- Uses bfloat16 autocast when available.

### Multi-GPU (DDP)
Use `torchrun` (PyTorch DDP). Example for 8 GPUs on one node:
```bash
torchrun --standalone --nproc_per_node=8 train.py
```
- `RANK/LOCAL_RANK/WORLD_SIZE` are set by `torchrun`; code derives device and logging responsibility (`master_process`).
- Gradient accumulation is adjusted by `ddp_world_size` to keep the global batch fixed.

### Checkpoints and logs
- Logs: `log/log.txt` with lines like `<step> <phase> <value>` (e.g., `250 train 2.3456`, `500 hella 0.3123`).
- Checkpoints: written every 5k steps (and on the last step) to `log/model_<step>.pt`, containing `state_dict`, config, step, and val loss.

### Learning rate schedule
Cosine decay with linear warmup:
$$\text{lr}(t) = \begin{cases} \text{max\_lr} \cdot \frac{t+1}{\text{warmup}} & t < \text{warmup} \\ \text{min\_lr} + 0.5(1+\cos(\pi \cdot r)) (\text{max\_lr}-\text{min\_lr}) & \text{otherwise} \end{cases}$$
where $r = \frac{t-\text{warmup}}{\text{max\_steps}-\text{warmup}}$ with defaults `max_lr=6e-4`, `min_lr=6e-5`, `warmup_steps=715`, `max_steps=19073` (~1 epoch over 10B tokens at 0.5M tokens/step).

## Evaluation: HellaSwag
The training loop optionally evaluates HellaSwag every 250 steps (and on the last step) when `use_compile=False` (default).
- Data is auto-downloaded to `hellaswag/` via `hellaswag.py`.
- Metric logged as `hella <acc_norm>` representing normalized accuracy over the validation split.

To run stand-alone evaluation on a pretrained HF model (outside training loop):
```bash
python -m hellaswag -m gpt2 -d cuda
```
This loads the model with `transformers` and reports streaming accuracy.

## Text generation during training
Every 250 steps (except step 0) the script generates 4 samples up to 32 tokens from prompt `"Hello, I'm a language model,"` using top-k (k=50) sampling. Output appears in stdout.

## Practical tips
- If you run out of memory, lower `B` (micro-batch) and/or `T` in `train.py` and adjust `total_batch_size` accordingly.
- For faster IO, keep shards on local SSD and avoid network filesystems.
- To resume from a checkpoint, load `state_dict` into a `GPT(GPTConfig(...))` instance and restore optimizer/lr state as needed (script currently saves only model + basic metadata).
- `torch.compile` is disabled because it conflicts with HellaSwag eval/generation; enable at your own risk by setting `use_compile=True`.

## Minimal smoke test (CPU)
```bash
python train.py  # will start training; expect very slow steps on CPU
```
You should see validation and HellaSwag metrics printing every ~250 steps and training loss logs per step.

## Repository structure
- `train.py` — model + training loop (FineWeb-Edu shards required)
- `fineweb.py` — dataset download/tokenization to `edu_fineweb10B/`
- `hellaswag.py` — HellaSwag download/eval helpers
- `input.txt` — example text (not used by training loop)

Happy training!
