# Step 5: ask the model to write.
import sys, torch
from tokenizers import Tokenizer
from model import GPT

tok = Tokenizer.from_file("data/tok.json")
ck = torch.load("ckpt.pt", weights_only=False)
model = GPT(ck["cfg"]); model.load_state_dict(ck["model"]); model.eval()

idx = torch.tensor([tok.encode(sys.argv[1] if len(sys.argv) > 1 else "Once upon a time").ids])
torch.manual_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
with torch.no_grad():
    for _ in range(120):
        logits = model(idx[:, -ck["cfg"].ctx:])[:, -1] / 0.8    # temperature 0.8
        v, _ = torch.topk(logits, 40)
        logits[logits < v[:, -1:]] = -float("inf")               # keep the top 40
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        if nxt.item() == tok.token_to_id("<|endoftext|>"):
            break
        idx = torch.cat([idx, nxt], 1)
print(tok.decode(idx[0].tolist()))
