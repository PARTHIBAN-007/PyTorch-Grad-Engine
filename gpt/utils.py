import requests
import numpy as np

def prep_dataset(test_split_pct = 0.1):
    data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    all_txt = requests.get(data_url).text
    n = len(all_txt)
    print(f"Data :{n}")

    chars = sorted(list(set(all_txt)))
    vocab_size = len(chars) 
    print(f"No of Unique Characters: {"".join(chars)}")
    print(f"Vocab Size: {vocab_size}")

    char2idx = {c:i for i,c in enumerate(chars)}
    idx2char = {i:c for (c,i) in char2idx.items()}

    def encode(s):
        return [char2idx[c] for c in s]

    train = all_txt[:int(n*(1-test_split_pct))]
    test = all_txt[:int(n*(1-test_split_pct)):]

    train_ids = encode(train)
    val_ids = encode(test)

    print(f"Train Size: {len(train_ids)} tokens")
    print(f"Val Size: {len(val_ids)} Tokens")

    metadata = {
        "vocab_size": vocab_size,
        "char2idx": char2idx,
        "idx2char": idx2char
    }

    train_ids = np.array(train_ids, dtype = np.uint16)
    val_ids = np.array(val_ids, dtype = np.uint16)

    return train_ids, val_ids, metadata


import random
def sample(arr,num_tokens = 256):
    num_sample = num_tokens + 1
    if len(arr) < num_sample:
        raise ValueError("Array is shorter than the requestes sample length")

    start = random.randint(0,len(arr)-num_sample)
    chunk = arr[start: start + num_sample]

    x = chunk[:-1]
    y = chunk[1:]
    return x,y

