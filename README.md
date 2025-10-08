# Transformer Chatbot from Scratch

This project contains a complete implementation of a Transformer-based chatbot, built from the ground up using PyTorch. The model is trained on a collection of classic novels and can be interacted with through a Streamlit web application.

## Project Structure

-   `Novels.txt`: The training data, containing the full text of several classic novels.
-   `transformer.py`: Defines the core Transformer model architecture, including custom implementations of Positional Encoding, Multi-Head Attention, and Encoder-Decoder layers.
-   `train.py`: The main script for training the model. It handles data loading, vocabulary creation, and the training loop, then saves the trained model and vocabulary.
-   `evaluate.py`: A script to evaluate the trained model, generate sample text, and visualize the training loss.
-   `app.py`: A Streamlit application that provides an interactive user interface for chatting with the trained model.
-   `requirements.txt`: A list of all the Python dependencies required to run the project.
-   `.gitignore`: Specifies which files and directories to exclude from version control.

## Getting Started

### 1. Set Up the Environment

First, it is recommended to create a virtual environment to keep the project's dependencies isolated. Then, install the required packages using the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

### 2. Train the Model

To train the Transformer model on the provided `Novels.txt` dataset, run the `train.py` script:

```bash
python train.py
```

This script will preprocess the data, build a vocabulary, train the model, and save the following files:
- `transformer_model.pth`: The trained model's state dictionary.
- `vocab.pkl`: The vocabulary object used during training.
- `training_losses.pkl`: A list of training losses recorded during the training process.

**Note:** The training process can be computationally intensive and may take a significant amount of time, depending on your hardware. The hyperparameters in `train.py` have been set to allow for a quicker, demonstration-level training session. For a more robust model, these parameters should be adjusted.

### 3. Evaluate the Model

After training, you can evaluate the model's performance and generate sample text by running the `evaluate.py` script:

```bash
python evaluate.py
```

This will:
- Load the trained model and vocabulary.
- Generate a sample of text based on a hardcoded seed phrase.
- Create a plot of the training loss over time and save it as `training_loss.png`.

### 4. Run the Streamlit Application

To interact with the chatbot through a web interface, run the `app.py` script using Streamlit:

```bash
streamlit run app.py
```

This will launch a local web server and open the application in your browser. You can then enter a prompt and have the model generate a response based on its training.

## How It Works

The core of this project is the `transformer.py` file, which contains a from-scratch implementation of the Transformer architecture, as introduced in the paper "Attention Is All You Need." The model learns the statistical patterns and structures of the English language from the provided novels, allowing it to generate coherent text that mimics the style of the training data.