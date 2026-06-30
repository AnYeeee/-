
# Audio Deepfake Detection (Mamba-based)

## Project Overview
This project implements an audio deepfake detection system based on the Mamba State Space Model (SSM), replacing traditional Transformer encoders for efficient long-sequence modeling.

## Key Improvements
- Transformer replaced with Mamba (SSM)
- O(n²) → O(n) complexity reduction
- Better long-sequence modeling for audio
- Improved inference speed and memory efficiency

## Model Pipeline
Audio Input
→ Feature Extraction (Mel + Wav2Vec2 + WavLM)
→ RawBoost Augmentation
→ Mamba Encoder
→ CSAM Attention Module
→ Classifier Output

## Features
- Mamba-based sequence modeling
- Multi-feature fusion
- RawBoost data augmentation
- Self-supervised speech embeddings
- Attention enhancement module

## Training
bash train.sh

or
python main_train.py

## Evaluation
- Accuracy
- F1-score
- EER

## Structure
model/
 ├── mamba_encoder.py
 ├── csam.py
 ├── feature_extraction.py
 ├── backbone/
 ├── train.py
 ├── test.py

## Main Contribution
This project replaces Transformer with Mamba to achieve efficient and scalable audio deepfake detection.
