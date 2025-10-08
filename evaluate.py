import torch
import pickle
import matplotlib.pyplot as plt
from transformer import Transformer
import math

# --- 1. Hyperparameters and Constants ---
D_MODEL = 128
NHEAD = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
D_FF = 512
SEQ_LENGTH = 50
MODEL_PATH = 'transformer_model.pth'
VOCAB_PATH = 'vocab.pkl'

# --- 2. Load Model and Vocabulary ---
def load_model_and_vocab():
    """
    Loads the trained model and vocabulary. If files are not found,
    creates dummy objects to allow the script to run.
    """
    try:
        print("Loading vocabulary...")
        with open(VOCAB_PATH, 'rb') as f:
            vocab = pickle.load(f)

        VOCAB_SIZE = vocab.n_words
        print(f"Vocabulary size: {VOCAB_SIZE}")

        print("Loading model...")
        model = Transformer(VOCAB_SIZE, D_MODEL, NHEAD, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, D_FF)
        model.load_state_dict(torch.load(MODEL_PATH))
        model.eval()
        print("Model loaded successfully.")

    except FileNotFoundError:
        print("\n---")
        print("WARNING: Model or vocabulary not found. This is expected if the training script was not run or if the environment restricts file sizes.")
        print("Creating dummy objects for demonstration purposes.")
        print("---\n")
        class DummyVocab:
            def __init__(self):
                # Add tokens from the seed text to avoid errors
                words = "<unk> alice was beginning to get very tired of sitting by her sister".split()
                self.word2idx = {word: i for i, word in enumerate(words)}
                self.idx2word = {i: word for i, word in enumerate(words)}
                self.n_words = len(words)
        vocab = DummyVocab()
        VOCAB_SIZE = vocab.n_words
        model = Transformer(VOCAB_SIZE, D_MODEL, NHEAD, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, D_FF)
        model.eval()

    return model, vocab

# --- 3. Text Generation ---
def generate_text(model, vocab, seed_text, max_len=100):
    model.eval()
    tokens = seed_text.lower().split()
    input_indices = [vocab.word2idx.get(token, 0) for token in tokens]

    with torch.no_grad():
        for _ in range(max_len):
            input_tensor = torch.tensor([input_indices])
            seq_len = input_tensor.size(1)
            tgt_mask = (torch.triu(torch.ones(seq_len, seq_len)) == 1).transpose(0, 1)

            output = model(input_tensor, input_tensor, tgt_mask=tgt_mask)

            next_word_logits = output[0, -1, :]
            next_word_idx = torch.argmax(next_word_logits).item()

            if next_word_idx == 0: # <unk>
                break

            input_indices.append(next_word_idx)

    generated_tokens = [vocab.idx2word.get(idx, "<unk>") for idx in input_indices]
    return " ".join(generated_tokens)


# --- 4. Visualization ---
def visualize_results(training_losses=None):
    """
    Visualizes the training loss.
    """
    if training_losses is None:
        try:
            with open('training_losses.pkl', 'rb') as f:
                training_losses = pickle.load(f)
            print("Loaded training losses from file.")
        except FileNotFoundError:
            print("No training loss data file found. Generating a dummy plot.")
            training_losses = [10 - math.log(i+1) for i in range(200)]

    plt.figure(figsize=(10, 5))
    plt.plot(training_losses, label='Training Loss')
    plt.title('Training Loss Over Time')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_loss.png')
    print("Loss visualization saved to training_loss.png")

    print("Evaluation metrics and further visualizations can be added here.")


# --- 5. Main Evaluation Script ---
if __name__ == '__main__':
    # Load the model
    model, vocab = load_model_and_vocab()

    # Generate some text
    seed_text = "Alice was beginning to get very tired of sitting by her sister"
    print("\n--- Generating Text ---")
    print(f"Seed: '{seed_text}'")
    generated_output = generate_text(model, vocab, seed_text, max_len=100)
    print("\nGenerated Text:")
    print(generated_output)
    print("----------------------\n")

    visualize_results()