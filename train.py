"""Minimal GPT-2 training run on TinyStoriesV2-GPT4 (GPT-2 BPE tokenizer via Hugging Face).

Usage:  python train.py
First run downloads the dataset (~2.2GB) and tokenizes it once into data/*.bin (a few minutes);
later runs reuse the .bin files. Training itself is ~6-7 min on a single GPU at the default settings.

written heavily using ai but since its learning i spent the time to review and understand what im doing
"""
import itertools
import os
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_with_min_lr_schedule_with_warmup

from models.gpt2 import GPT2
from models.gptforlm import GPT2ForCausalLM

# ---- config ----
context_size = 128
batch_size = 64
num_layers, hidden_size, num_heads = 4, 256, 4
max_steps = 3000
eval_every = 250
eval_iters = 100          # test batches per evaluation (always the same ones: the test loader isn't shuffled)
lr, min_lr, warmup = 1e-3, 1e-4, 100
data_dir = 'data'
checkpoint_path = 'data/gpt2_tinystories.pt'
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # ROCm GPUs show up as 'cuda'


def main():
    torch.manual_seed(0)

    # ---- data: tokenized once into uint16 .bin files, served as fixed-length chunks ----
    tokenizer = AutoTokenizer.from_pretrained('gpt2')  # downloaded from the HF hub on first use, then cached
    tokenizer.model_max_length = int(1e9)  # silence the ">1024 tokens" warning: we chunk the text ourselves
    train_tokens = load_tokens('train', tokenizer)
    test_tokens = load_tokens('valid', tokenizer)
    print(f'{len(train_tokens):,} train tokens / {len(test_tokens):,} test tokens')

    train_loader = DataLoader(TokenChunks(train_tokens, context_size), batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=2, persistent_workers=True, pin_memory=device == 'cuda')
    test_loader = DataLoader(TokenChunks(test_tokens, context_size), batch_size=batch_size, shuffle=False,
                             drop_last=True)
    print(f'{len(train_loader):,} batches per epoch; {max_steps:,} steps = {max_steps / len(train_loader):.2f} epochs')

    # ---- model + optimizer ----
    model = GPT2ForCausalLM(num_layers=num_layers, vocab_size=len(tokenizer), hidden_size=hidden_size,
                            num_heads=num_heads, context_size=context_size, expand_size=4 * hidden_size).to(device)
    print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params on {device}')

    # weight decay on 2-D tensors (linear + embedding matrices); none on 1-D ones (biases, LayerNorm)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=lr, betas=(0.9, 0.95))
    # linear warmup to lr, then cosine decay to min_lr (a plain torch LambdaLR under the hood)
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        opt, num_warmup_steps=warmup, num_training_steps=max_steps, min_lr=min_lr)

    # ---- training loop ----
    batches = cycle(train_loader)  # step-based: restarts (and reshuffles) the loader whenever an epoch ends
    running_loss, running_steps = torch.zeros((), device=device), 0
    t0 = time.time()
    for step in range(max_steps + 1):
        if step % eval_every == 0:
            # train = average training loss since the last eval (with dropout on); test = fixed held-out batches
            train_loss = (running_loss / running_steps).item() if running_steps else float('nan')
            test_loss = evaluate(model, test_loader, eval_iters)
            print(f'step {step:5d} | train {train_loss:.3f} | test {test_loss:.3f} '
                  f'| lr {scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s')
            running_loss.zero_()
            running_steps = 0

        # move data from cpu to gpu
        batch = next(batches).to(device, non_blocking=True)
        # mixed precision training
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            loss = model(batch)['loss']
        # detach the grads
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()  # after opt.step(): sets the lr for the next step
        running_loss += loss.detach()  # kept on the GPU: calling .item() every step would force a sync
        running_steps += 1

    torch.save(model.state_dict(), checkpoint_path)
    print(generate(model, tokenizer, 'Once upon a time'))


# ---- data ----

class TokenChunks(Dataset):
    """Non-overlapping windows of context_size+1 tokens; the model shifts them into inputs/labels itself."""

    def __init__(self, tokens: np.ndarray, context_size: int):
        self.tokens, self.size = tokens, context_size

    def __len__(self):
        return (len(self.tokens) - 1) // self.size

    def __getitem__(self, i):
        s = i * self.size
        return torch.from_numpy(self.tokens[s:s + self.size + 1].astype(np.int64))


def load_tokens(split: str, tokenizer) -> np.ndarray:
    """Token ids for one split, memory-mapped from disk. Downloads and tokenizes on first use."""
    bin_path = os.path.join(data_dir, f'TinyStoriesV2-GPT4-{split}.bin')
    if not os.path.exists(bin_path):
        txt_path = hf_hub_download('roneneldan/TinyStories', f'TinyStoriesV2-GPT4-{split}.txt',
                                   repo_type='dataset', local_dir=data_dir)
        print(f'tokenizing {txt_path} (one-time)...')
        tokenize_to_bin(txt_path, bin_path, tokenizer)
    return np.memmap(bin_path, dtype=np.uint16, mode='r')  # GPT-2's 50257 ids fit in uint16


def tokenize_to_bin(txt_path: str, bin_path: str, tokenizer, stories_per_batch: int = 10_000):
    """Tokenize every story, join them with <|endoftext|>, and stream the ids to a flat uint16 file."""
    eot = tokenizer.eos_token_id
    tmp_path = bin_path + '.tmp'  # renamed only when complete, so an interrupted run never leaves a bad .bin
    with open(tmp_path, 'wb') as out:
        for stories in itertools.batched(iter_stories(txt_path), stories_per_batch):
            ids = tokenizer(list(stories))['input_ids']
            np.fromiter(itertools.chain.from_iterable(s + [eot] for s in ids), dtype=np.uint16).tofile(out)
    os.replace(tmp_path, bin_path)


def iter_stories(txt_path: str):
    """Yield each story from a file where stories are separated by <|endoftext|> lines."""
    lines = []
    with open(txt_path, encoding='utf-8') as f:
        for line in f:
            if line.strip() == '<|endoftext|>':
                if story := ''.join(lines).strip():
                    yield story
                lines = []
            else:
                lines.append(line)
    if story := ''.join(lines).strip():
        yield story


def cycle(loader: DataLoader):
    while True:
        yield from loader


# ---- training helpers ----

@torch.no_grad()
def evaluate(model, loader: DataLoader, iters: int) -> float:
    model.eval()
    losses = [model(batch.to(device))['loss'].item() for batch in itertools.islice(loader, iters)]
    model.train()
    return sum(losses) / len(losses)


# just for fun calling forward and actually just having it run. doesn't really matter too much
@torch.no_grad()
def generate(model, tokenizer, prompt: str, n: int = 300, temperature: float = 0.8) -> str:
    model.eval()
    x = torch.tensor([tokenizer.encode(prompt)], device=device)
    for _ in range(n):
        logits = GPT2.forward(model, x[:, -context_size:])[:, -1] / temperature  # bypass the loss wrapper
        next_id = torch.multinomial(logits.softmax(-1), 1)
        if next_id.item() == tokenizer.eos_token_id:  # end of story
            break
        x = torch.cat([x, next_id], dim=1)
    model.train()
    return tokenizer.decode(x[0].tolist())


if __name__ == '__main__':
    main()
