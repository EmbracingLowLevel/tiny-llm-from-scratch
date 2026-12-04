# Step 4: the training loop.
import math, time, sys
import numpy as np, torch
from model import GPT, Config

dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
cfg = Config(**{k: int(v) for k, v in (a.split("=") for a in sys.argv[1:] if "=" in a)
                if k in Config.__annotations__})
opts = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
batch, accum = int(opts.get("batch", 16)), int(opts.get("accum", 4))
steps, warmup, peak_lr = int(opts.get("steps", 1800)), 100, float(opts.get("lr", 8e-4))
minutes = float(opts.get("minutes", 1e9))

train = np.memmap("data/train.bin", dtype=np.uint16, mode="r")   # on disk, not in RAM
val = np.memmap("data/val.bin", dtype=np.uint16, mode="r")

def get_batch(data):
    i = np.random.randint(0, len(data) - cfg.ctx - 1, batch)
    x = torch.from_numpy(np.stack([data[j:j + cfg.ctx] for j in i]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[j + 1:j + 1 + cfg.ctx] for j in i]).astype(np.int64))
    return x.to(dev), y.to(dev)

def lr_at(step):                       # warmup, then cosine decay to 10%
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, steps - warmup)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

@torch.no_grad()
def val_loss():
    model.eval()
    l = sum(model(*get_batch(val)).item() for _ in range(20)) / 20
    model.train()
    return l

model = GPT(cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1)
# Mixed precision on GPUs only: bfloat16 where supported; older NVIDIA cards (T4, GTX 10xx/16xx) need
# float16 + a loss scaler. On the CPU, 16-bit math is emulated and far slower, so stay in 32-bit there.
half = torch.bfloat16 if dev != "cuda" or torch.cuda.is_bf16_supported() else torch.float16
amp = dict(device_type=dev, dtype=half, enabled=dev != "cpu")
scaler = torch.amp.GradScaler(enabled=dev == "cuda" and half == torch.float16)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params on {dev}, "
      f"{batch * accum * cfg.ctx:,} tokens per step")

t0, busy, log = time.time(), 0.0, open("log.csv", "w")   # busy: seconds spent training, for tokens/s
for step in range(steps + 1):
    done = step == steps or time.time() - t0 > minutes * 60
    if step % 100 == 0 or done:
        vl, sec = val_loss(), time.time() - t0
        print(f"step {step:5d}  val loss {vl:.3f}  {sec:6.0f}s  {step * batch * accum * cfg.ctx / max(busy, 1e-9):7,.0f} tokens/s",
              flush=True)
        log.write(f"{step},{vl:.4f},{sec:.1f}\n"); log.flush()
        torch.save({"model": model.state_dict(), "cfg": cfg}, "ckpt.pt")
        if step in (100, 300, 600, 1000):  # snapshots, to compare samples later
            torch.save({"model": model.state_dict(), "cfg": cfg}, f"ckpt_{step}.pt")
    if done:
        break
    tic = time.time()
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    for _ in range(accum):             # gradient accumulation: one big batch, small memory
        with torch.autocast(**amp):
            loss = model(*get_batch(train)) / accum
        scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    busy += time.time() - tic
