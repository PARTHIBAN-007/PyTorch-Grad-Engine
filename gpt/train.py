import numpy as np
import micro_torch
import micro_torch.nn as nn
import micro_torch.optim as optim

from .model import GPT, GPTConfig
from tqdm import tqdm

from .utils import prep_dataset, sample

AUTO_GRAD = False

TRAINING_ITERS = 3000
EVAL_ITERS = 250
LR = 0.00001
BATCH_SIZE = 16
GEN_ITER = 1000
GEN_START = "K"


trainset , testset , metadata  = prep_dataset()
char2idx = metadata["char2idx"]
idx2char = metadata["idx2char"]

config = GPTConfig(vocab_size=metadata["vocab_size"], auto_grad= AUTO_GRAD)
model = GPT(config)

optimizer = optim.AdamW(model.parameters(), lr = LR)

loss_fn = nn.CrossEntropyLoss()

steps = 0
train = True
progress_bar = tqdm(range(TRAINING_ITERS))

def generate():
    start_idx = [char2idx[i] for i in GEN_START]
    start_tensor = micro_torch.Tensor(start_idx,dtype = micro_torch.uint32).unsqueeze(0)

    for _ in range(config.max_seq_len):
        with micro_torch.no_grad():
            last_logits = model(start_tensor)[:, -1, :]
            last_logits = last_logits.astype(micro_torch.float32)
            exp_logits = micro_torch.exp(last_logits - micro_torch.max(last_logits))
            probs = exp_logits / micro_torch.sum(exp_logits)
            next_id = micro_torch.multinomial(probs, num_samples=1)[0].item()
        
        start_idx.append(next_id)
        start_tensor = micro_torch.Tensor(start_idx, dtype=micro_torch.uint32).unsqueeze(0)
    
    return start_idx
            
while train:
        
    ### Sample some data ###
    inputs = [sample(trainset, config.max_seq_len) for _ in range(BATCH_SIZE)]
    x = np.array([i[0] for i in inputs])
    y = np.array([i[1] for i in inputs])

    x = micro_torch.Tensor(x, dtype=micro_torch.uint32)
    y = micro_torch.Tensor(y, dtype=micro_torch.uint32)

    ### Get Logits ###
    output = model(x)
    
    ### Compute Loss ###
    loss = loss_fn(output, y)

    ### Update Model ###
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    ### Iter ##
    steps += 1
    progress_bar.update(1)

    if steps % EVAL_ITERS == 0:
        
        model.eval()

        ### EVAL 100 random samples ###
        inputs = [sample(trainset, config.max_seq_len) for _ in range(100)]
        x = np.array([i[0] for i in inputs])
        y = np.array([i[1] for i in inputs])

        x = micro_torch.Tensor(x, dtype=micro_torch.uint32)
        y = micro_torch.Tensor(y, dtype=micro_torch.uint32)

        with micro_torch.no_grad():
            output = model(x)
            eval_loss = loss_fn(output, y)
        
        print(f"Training Loss: {loss.item()}")
        print(f"Eval Loss: {eval_loss.item()}")
        model.train()

    if steps % GEN_ITER == 0 or steps == 1:
        
        model.eval()
        gen_tokens = generate()
        model.train()

        print("Generation:")
        gen = "".join([idx2char[i] for i in gen_tokens])
        print(gen)
        print("-"*50)

    if steps >= TRAINING_ITERS:
        print("Completed Training!!")
        train = False
        break

model.eval()
gen_tokens = generate()

print("Generation:")
gen = "".join([idx2char[i] for i in gen_tokens])
print(gen)
print("-"*50)




    


