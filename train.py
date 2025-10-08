import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import math
import pickle
from transformer import Transformer

# --- 1. Data Loading and Preprocessing ---

class Vocabulary:
    def __init__(self):
        self.word2idx = {"<unk>": 0}
        self.idx2word = {0: "<unk>"}
        self.n_words = 1

    def add_word(self, word):
        if word not in self.word2idx:
            self.word2idx[word] = self.n_words
            self.idx2word[self.n_words] = word
            self.n_words += 1

def tokenize(text):
    return text.lower().split()

def build_vocab(text_path):
    with open(text_path, 'r', encoding='utf-8') as f:
        text = f.read()
    tokens = tokenize(text)
    vocab = Vocabulary()
    for token in tokens:
        vocab.add_word(token)
    return vocab, tokens

def create_dataset(tokens, vocab, seq_length):
    numerical_tokens = [vocab.word2idx.get(token, 0) for token in tokens]
    inputs = []
    targets = []
    for i in range(len(numerical_tokens) - seq_length):
        inputs.append(numerical_tokens[i:i+seq_length])
        targets.append(numerical_tokens[i+1:i+1+seq_length])
    return torch.tensor(inputs), torch.tensor(targets)

# --- 2. Hyperparameters ---
D_MODEL = 128
NHEAD = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
D_FF = 512
BATCH_SIZE = 16
EPOCHS = 1
LR = 0.0001
SEQ_LENGTH = 50
TEXT_PATH = 'Novels.txt'
MODEL_PATH = 'transformer_model.pth'
VOCAB_PATH = 'vocab.pkl'


# --- 3. Main Training Script ---
if __name__ == '__main__':
    print("Building vocabulary...")
    vocab, tokens = build_vocab(TEXT_PATH)
    VOCAB_SIZE = vocab.n_words
    print(f"Vocabulary size: {VOCAB_SIZE}")

    print("Creating dataset...")
    inputs, targets = create_dataset(tokens[:10000], vocab, SEQ_LENGTH)
    dataset = TensorDataset(inputs, targets)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    print("Initializing model...")
    model = Transformer(VOCAB_SIZE, D_MODEL, NHEAD, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, D_FF)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print("Starting training...")
    training_losses = []
    for epoch in range(EPOCHS):
        total_loss = 0
        for i, (src, tgt) in enumerate(dataloader):
            optimizer.zero_grad()

            tgt_mask = (torch.triu(torch.ones(SEQ_LENGTH, SEQ_LENGTH)) == 1).transpose(0, 1)

            output = model(src, tgt, tgt_mask=tgt_mask)
            loss = criterion(output.view(-1, VOCAB_SIZE), tgt.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            training_losses.append(loss.item())

            if (i + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{EPOCHS}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}')

        print(f'Epoch [{epoch+1}/{EPOCHS}] completed. Average Loss: {total_loss / len(dataloader):.4f}')

    print("Training finished.")

    print("Saving model and vocabulary...")
    torch.save(model.state_dict(), MODEL_PATH)
    with open(VOCAB_PATH, 'wb') as f:
        pickle.dump(vocab, f)
    with open('training_losses.pkl', 'wb') as f:
        pickle.dump(training_losses, f)
    print("Model, vocabulary, and losses saved.")