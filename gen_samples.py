# Helper for the video: same prompt, same seed, every snapshot -> samples.json
import json, torch
from tokenizers import Tokenizer
from model import GPT

tok = Tokenizer.from_file("data/tok.json")
EOT = tok.token_to_id("<|endoftext|>")

def write(path, prompt="Once upon a time", seed=0, n=120):
    ck = torch.load(path, weights_only=False)
    m = GPT(ck["cfg"]); m.load_state_dict(ck["model"]); m.eval()
    idx = torch.tensor([tok.encode(prompt).ids]); torch.manual_seed(seed)
    with torch.no_grad():
        for _ in range(n):
            lg = m(idx[:, -ck["cfg"].ctx:])[:, -1] / 0.8
            v, _ = torch.topk(lg, 40); lg[lg < v[:, -1:]] = -float("inf")
            nx = torch.multinomial(torch.softmax(lg, -1), 1)
            if nx.item() == EOT: break
            idx = torch.cat([idx, nx], 1)
    return tok.decode(idx[0].tolist())

out = {k: write(f"ckpt_{k}.pt") for k in ["100", "300", "600", "1000"]}
out["final"] = write("ckpt.pt")
json.dump(out, open("samples.json", "w"), indent=1)
for k, v in out.items(): print(f"--- {k}\n{v}\n")
