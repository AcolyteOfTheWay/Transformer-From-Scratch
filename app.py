import streamlit as st
import torch
import pickle
from transformer import Transformer
from train import tokenize  # Re-using the tokenizer from train.py

# --- 1. Hyperparameters and Constants ---
# These should match the parameters used during training
D_MODEL = 128
NHEAD = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
D_FF = 512
SEQ_LENGTH = 50
MODEL_PATH = 'transformer_model.pth'
VOCAB_PATH = 'vocab.pkl'

# --- 2. Load Model and Vocabulary ---
@st.cache_resource
def load_model_and_vocab():
    """
    Loads the trained model and vocabulary. If files are not found,
    creates dummy objects to allow the script to run.
    """
    try:
        with open(VOCAB_PATH, 'rb') as f:
            vocab = pickle.load(f)

        VOCAB_SIZE = vocab.n_words

        model = Transformer(VOCAB_SIZE, D_MODEL, NHEAD, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, D_FF)

        # Load the model state dict. Handle CPU/GPU differences.
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()

        return model, vocab, device
    except FileNotFoundError:
        st.warning("Model or vocabulary not found. Using dummy objects for demonstration.")
        class DummyVocab:
            def __init__(self):
                # Add tokens from the seed text to avoid errors
                words = "<unk> the queen was in her chamber".split()
                self.word2idx = {word: i for i, word in enumerate(words)}
                self.idx2word = {i: word for i, word in enumerate(words)}
                self.n_words = len(words)
        vocab = DummyVocab()
        VOCAB_SIZE = vocab.n_words
        model = Transformer(VOCAB_SIZE, D_MODEL, NHEAD, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, D_FF)
        device = torch.device('cpu')
        model.to(device)
        model.eval()
        return model, vocab, device

# --- 3. Text Generation Function ---
def generate_text_streamlit(model, vocab, device, seed_text, max_len=100):
    """
    Generates text using the loaded model.
    """
    model.eval()
    tokens = tokenize(seed_text)

    # Start with the seed text tokens
    generated_indices = [vocab.word2idx.get(token, 0) for token in tokens]

    with torch.no_grad():
        for _ in range(max_len):
            input_tensor = torch.tensor([generated_indices[-SEQ_LENGTH:]]).to(device)
            seq_len = input_tensor.size(1)
            tgt_mask = (torch.triu(torch.ones(seq_len, seq_len)) == 1).transpose(0, 1).to(device)

            output = model(input_tensor, input_tensor, tgt_mask=tgt_mask)

            next_word_logits = output[0, -1, :]
            next_word_idx = torch.argmax(next_word_logits).item()

            if next_word_idx == vocab.word2idx["<unk>"]:
                break

            generated_indices.append(next_word_idx)

    # Convert indices back to words
    generated_words = [vocab.idx2word.get(idx, "<unk>") for idx in generated_indices]
    return " ".join(generated_words)

# --- 4. Streamlit App UI ---
st.title("Transformer Chatbot")
st.write("Chat with a transformer model trained on classic novels. Enter a starting phrase and see what it generates!")

# Load model and vocab
model, vocab, device = load_model_and_vocab()

if model is None or vocab is None:
    st.error("Model or vocabulary not found. Please run `train.py` to train and save the model first.")
else:
    # User input
    user_input = st.text_input("Enter your prompt:", "The queen was in her chamber")

    # Generate button
    if st.button("Generate Text"):
        if user_input:
            with st.spinner("Generating..."):
                generated_output = generate_text_streamlit(model, vocab, device, user_input, max_len=150)
                st.subheader("Generated Text:")
                st.write(generated_output)
        else:
            st.warning("Please enter a prompt.")