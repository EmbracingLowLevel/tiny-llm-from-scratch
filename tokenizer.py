# Step 1: train our own small tokenizer (8192 tokens) on the stories.
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=8192, special_tokens=["<|endoftext|>"])
tok.train(["data/valid.txt"], trainer)
tok.save("data/tok.json")

ids = tok.encode("Once upon a time, there was a little dog.").ids
print(len(ids), "tokens:", [tok.decode([i]) for i in ids])
