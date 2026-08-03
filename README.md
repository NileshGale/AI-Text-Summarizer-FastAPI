
A full-stack Deep Learning & Web Application for dialogue text summarization powered by a fine-tuned **T5 (Text-to-Text Transfer Transformer)** model, built with **FastAPI**, **PyTorch**, **Hugging Face Transformers**, and a modern **Glassmorphism Web UI**.

---

## 🌟 Overview

The **Text Summarizer App** is designed to automatically condense lengthy conversations, news articles, and multi-turn dialogues into concise, accurate summaries. The model is fine-tuned on the **SAMSum dataset** (dialogue-summary pairs) to capture essential key points from conversational text.

---

## 🏗️ Architecture & Features

### 1. 🧠 Model Fine-Tuning (`text_summarizer.ipynb`)
- **Base Architecture**: `t5-small` (Encoder-Decoder Transformer architecture by Google).
- **Dataset**: SAMSum Dataset (`samsum-train.csv`, `samsum-validation.csv`, `samsum-test.csv`).
- **Preprocessing Pipeline**:
  - HTML tag removal (`<.*?>`)
  - Linebreak and whitespace normalization (`\r\n`, multiple spaces)
  - Text lowercasing & trimming
  - Tokenization via `T5Tokenizer` with max sequence length 512 for inputs and 160 for targets.
- **Training Setup**:
  - Hugging Face `Trainer` API with PyTorch backends.
  - Hardware Acceleration support: CUDA (NVIDIA GPUs), MPS (Apple Silicon), or CPU.
  - Hyperparameters: 10 Epochs, weight decay 0.01, 500 warmup steps, batch size 8.
- **Model Export**: Saved weights, configuration files, and tokenizer to `./saved_summary_model/`.

### 2. ⚡ FastAPI Backend (`app.py`)
- **FastAPI Framework**: High-performance RESTful API service.
- **Hardware Auto-Detection**: Automatically leverages CUDA, MPS, or CPU for inference.
- **Data Validation**: Uses Pydantic (`DialogueInput`) to validate incoming JSON payloads.
- **Inference Strategy**: Beam search generation (`num_beams=4`, `max_length=150`, early stopping) to produce high-quality coherent summaries.
- **API Endpoints**:
  - `GET /` : Serves the interactive web interface (`index.html`) using Jinja2 templates.
  - `POST /summarize/` : Accepts a JSON body `{"dialogue": "string"}` and returns `{"summary": "string"}`.

### 3. 🎨 Glassmorphism Web Interface (`index.html`)
- Custom UI built with Vanilla HTML5, CSS3, and JavaScript.
- Features modern **Glassmorphism aesthetics**:
  - Translucent glass card containers (`backdrop-filter: blur()`).
  - Vibrant pastel gradient background with animated floating color blobs.
  - Micro-animations for buttons and smooth interactive feedback during inference.
  - Fully responsive layout for desktop and mobile viewports.

---

## 📂 Project Structure

```
Text_summarizer_app/
├── app.py                   # FastAPI backend server & inference endpoints
├── index.html               # Glassmorphism frontend template
├── text_summarizer.ipynb    # Jupyter notebook for data preprocessing & model training
├── README.md                # Project documentation
├── samsum-train.csv         # SAMSum training split
├── samsum-validation.csv    # SAMSum validation split
├── samsum-test.csv          # SAMSum test split
├── saved_summary_model/     # Saved T5 fine-tuned model weights & tokenizer configs
└── results/                 # Training checkpoints & evaluation outputs
```

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install torch transformers fastapi uvicorn pydantic jinja2 pandas
```

*For GPU acceleration with CUDA, follow the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).*

---

## ⚡ Running the Application

### 1. Model Fine-Tuning (Optional)
If you wish to retrain or fine-tune the model further:
1. Open `text_summarizer.ipynb` in Jupyter Notebook or VS Code.
2. Execute the notebook cells sequentially to clean the dataset, train the T5 model, evaluate loss, and export weights to `./saved_summary_model`.

### 2. Launching the Web App Server
To start the FastAPI web server, run the following command in your terminal:

```bash
uvicorn app:app --reload
```

The server will start at:
👉 **`http://127.0.0.1:8000`**

Open your web browser and navigate to `http://127.0.0.1:8000` to interact with the summarizer UI.

---

## 📡 API Reference

### 1. Home Interface
- **Endpoint**: `GET /`
- **Response**: Renders `index.html`.

### 2. Summarize Text / Dialogue
- **Endpoint**: `POST /summarize/`
- **Content-Type**: `application/json`
- **Request Body**:
  ```json
  {
    "dialogue": "Amanda: I baked cookies. Do you want some?\nJerry: Sure!\nAmanda: I'll bring you tomorrow :-)"
  }
  ```
- **Response**:
  ```json
  {
    "summary": "amanda baked cookies and will bring jerry some tomorrow."
  }
  ```

---

## 🛠️ Tech Stack Summary

- **Language**: Python 3.13 / JavaScript
- **Deep Learning Framework**: PyTorch, Hugging Face `transformers`
- **Model**: T5 (Text-to-Text Transfer Transformer - `t5-small`)
- **Backend API**: FastAPI, Uvicorn, Pydantic, Jinja2
- **Frontend**: HTML5, Vanilla CSS3 (Glassmorphism), JavaScript (Fetch API)
- **Dataset**: SAMSum Dialogue Dataset