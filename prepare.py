# Step 2: turn text into one long array of token ids on disk (2 bytes each).
import numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file("data/tok.json")
EOT = tok.token_to_id("<|endoftext|>")

def write(src, dst):
    out = open(dst, "wb")
    n = 0
    for story in open(src).read().split("<|endoftext|>"):
        ids = tok.encode(story.strip()).ids + [EOT]
        np.array(ids, dtype=np.uint16).tofile(out)
        n += len(ids)
    print(dst, f"{n:,} tokens")

write("data/valid.txt", "data/val.bin")
write("data/train.txt", "data/train.bin")
