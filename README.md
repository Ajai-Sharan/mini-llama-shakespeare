# ✍️ Mini-Llama: A Modern Transformer from Scratch

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b.svg)](https://streamlit.io/)

This repository contains a from-scratch implementation of a **decoder-only Transformer** trained on the TinyShakespeare dataset. Unlike standard GPT-2 clones, this model incorporates modern architectural improvements found in State-of-the-Art (SOTA) open-source models like **Llama 3** and **Mistral**.

---

## 🌟 Key Features & Modern Upgrades

While many implementations focus on the original 2017 Transformer architecture, this project implements the "Modern LLM Stack":

* **Rotary Positional Embeddings (RoPE):** Replaces absolute positional encodings with rotation-based relative positioning, improving the model's ability to handle longer sequences and spatial awareness.
* **Grouped Query Attention (GQA):** An optimization that reduces memory bandwidth overhead during inference by sharing Key and Value heads across multiple Query heads.
* **RMSNorm:** A faster, more stable alternative to LayerNorm that normalizes activations based on the root mean square, ensuring smoother gradient flow.
* **SwiGLU Activation:** A gated linear unit variant (SiLU-based) that provides better performance and non-linearity than standard ReLU or GeLU.
* **Weight Tying:** Shares parameters between the input embedding and output projection layers to reduce the total parameter count and improve regularization.

---

## 🛠️ Architecture Overview

The model is a character-level language model designed for next-token prediction.

| Parameter | Value |
| :--- | :--- |
| **Embedding Dim** | 256 |
| **Layers** | 4 |
| **Query Heads** | 8 |
| **KV Heads** | 2 (4:1 GQA Ratio) |
| **Context Length** | 256 characters |
| **Activation** | SwiGLU |
| **Normalization** | RMSNorm |
| **Total Parameters** | ~1.5 Million |

---

## ⚖️ Comparison: Mini-Llama vs. GPT-3

While this model is designed for educational purposes, it utilizes a more modern architectural "recipe" than the original GPT-3 (the foundation of ChatGPT).

| Feature | This Mini-Llama | GPT-3 (Original) | Why it matters |
| :--- | :--- | :--- | :--- |
| **Parameters** | ~1.5 Million | 175 Billion | Scale determines the "intelligence" and breadth of world knowledge. |
| **Training Data** | 1.1MB (Shakespeare) | 45TB (Internet) | GPT-3 learned from the whole web; this model specializes in one author. |
| **Positional Coding**| **RoPE** (Rotary) | Absolute Learned | RoPE (used here) handles length generalization much better. |
| **Attention Mech** | **GQA** (Grouped) | Multi-Head (MHA) | GQA makes this model significantly more memory-efficient during inference. |
| **Normalization** | **RMSNorm** | LayerNorm | RMSNorm is computationally cheaper and more stable for scaling. |
| **Activation** | **SwiGLU** | GeLU | SwiGLU is the current SOTA used in leading models like Llama 3. |
| **Vocabulary** | Character-level (65) | Byte-Pair (50,257)| GPT-3 uses sub-words; this model learns text literally letter-by-letter. |

---

## 📁 Project Structure

* `train.py`: The core training script. Contains the model architecture (RoPE, GQA, SwiGLU), the training loop, and the data loading logic.
* `app.py`: A lightweight **Streamlit** web interface that loads the trained `.pth` file for real-time text generation with adjustable sampling temperature.
* `shakespeare.txt`: The training corpus (automatically downloaded if missing).
* `requirements.txt`: Project dependencies for deployment.
* `model.pth`: The saved model weights and configuration artifact (generated after training).

---
