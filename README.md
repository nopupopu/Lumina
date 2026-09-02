# DescriptAI – Image Captioning & Audio Storytelling System

DescriptAI is a deep learning system that looks at an image, generates a natural-language caption describing it, and reads that caption aloud. It's built as an accessibility-focused tool: the World Health Organization estimates 285 million people worldwide are visually impaired, and this project explores how an encoder-decoder captioning model with attention — paired with text-to-speech — could help make visual content accessible through audio.

## Overview

Given an image, DescriptAI:
1. Extracts visual features using a pretrained CNN.
2. Generates a caption word-by-word using an attention-based recurrent decoder.
3. Converts the generated caption into speech so it can be read aloud.

The model is trained and evaluated on the **Flickr8K** dataset (8,091 images, 5 captions each).

## Architecture

- **Encoder — InceptionV3 (CNN):** A pretrained InceptionV3 (ImageNet weights, classification head removed) extracts an 8×8×2048 feature map for each image, which is projected down through a dense layer to form the encoded image representation.
- **Attention mechanism (Bahdanau-style):** At each decoding step, the attention model combines the encoder's feature map with the decoder's current hidden state to produce a context vector — letting the decoder focus on the most relevant part of the image for the next word, rather than relying on a single static image vector.
- **Decoder — GRU:** A GRU-based recurrent decoder takes the context vector (from attention) concatenated with the embedded previous word, and predicts the next word in the caption. Training uses teacher forcing to stabilize and speed up convergence.

## Data Pipeline

- Captions are cleaned (lowercased, punctuation and numeric tokens stripped) and wrapped with `<start>` / `<end>` tokens.
- Text is tokenized with a 5,000-word vocabulary (Keras `Tokenizer`, OOV token for rare words), then padded to a fixed length.
- Images are resized to 299×299 and preprocessed for InceptionV3; features are pre-extracted once and cached to avoid recomputing them every epoch.
- Data is split 80/20 (train/test, `random_state=42`) and batched with `tf.data` (shuffling, prefetching, `AUTOTUNE`).

## Training

- Loss: masked sparse categorical cross-entropy (padding tokens excluded from the loss via a mask).
- Optimizer: Adam (`lr=0.001`).
- Trained for 15 epochs, with checkpointing on best test loss.
- Training and test loss are tracked and plotted per epoch to check convergence.

## Evaluation

- **Decoding:** Captions are generated with greedy search, always picking the highest-probability next word at each step. (Beam search was explored as a comparison point for quality vs. greedy decoding.)
- **Metric:** BLEU score (via NLTK) compares generated captions against the ground-truth reference captions, giving a similarity score between 0 and 1.
- **Attention visualization:** For sample predictions, the attention weights at each decoding step are overlaid on the image, showing which region the model focused on when generating each word.
- **Text-to-speech:** Predicted captions are converted to an audio clip using Google Text-to-Speech (`gTTS`) and played back inline.

## Tech Stack

- **Deep learning:** TensorFlow / Keras
- **Feature extraction:** InceptionV3 (pretrained on ImageNet)
- **Sequence modeling:** GRU decoder with additive (Bahdanau-style) attention
- **Evaluation:** NLTK BLEU score
- **Audio:** gTTS (Google Text-to-Speech), IPython display/audio, playsound
- **Data handling & visualization:** NumPy, pandas, Matplotlib, Seaborn, WordCloud
- **Dataset:** Flickr8K (images + captions)

## Running the Notebook

This project is a single Jupyter/Colab notebook (`DescriptAI.ipynb`).

1. Open the notebook in Google Colab (recommended, for free GPU access) or a local Jupyter environment with a GPU.
2. Download the Flickr8K dataset (images + `captions.txt`) and update the dataset path in the notebook to point to it.
3. Install the extra dependencies used for visualization and audio:
   ```bash
   pip install wordcloud gtts playsound
   ```
4. Run the notebook top to bottom:
   - Data loading, cleaning, and visualization
   - Image and caption preprocessing
   - Encoder / Attention / Decoder model definition
   - Training loop (15 epochs by default)
   - Evaluation: BLEU scoring, attention map visualization, and audio playback of predicted captions

## Results

The model was evaluated across multiple BLEU weighting schemes (n-gram weight combinations), consistently achieving over 70% BLEU accuracy on most test images, with several samples scoring 100%. Attention visualizations confirmed the model was attending to semantically relevant regions of the image when generating each word.

## Motivation

This project was built to explore how modern captioning architectures (CNN feature extraction + attention + RNN decoding) can be combined with speech synthesis to make images more accessible — effectively narrating visual scenes aloud for users who are blind or visually impaired.
