# Local GPT-2 Conversational Chatbot (CPU-Only)

This folder contains a complete, plug-and-play, offline chatbot pipeline for your fine-tuned **GPT-2 Medium** conversational model.

---

## 🚀 Quick Start (One-Click Launch)

To start chatting with your model:
1. Open this folder in Windows File Explorer:
   `%USERPROFILE%\Downloads\final_model` (or your cloned `gpt2-chatbot` folder)
2. **Double-click `start.bat`**.

That's it! `start.bat` will automatically activate the local isolated virtual environment (`venv`), load your fine-tuned weights on CPU, and open an interactive terminal chat session.

---

## 📂 Project Directory Structure

```text
final_model/
│
├── start.bat               <-- Double-click to launch the chatbot
├── chat.py                 <-- Interactive streaming chat program
├── requirements.txt        <-- PyTorch (CPU), Transformers, Accelerate
├── README.md               <-- Documentation and usage guide
│
├── venv/                   <-- Isolated virtual environment (pre-installed)
│
├── model.safetensors       <-- Fine-tuned model weights (355M params, ~1.4 GB)
├── config.json             <-- GPT-2 architecture configuration
├── generation_config.json  <-- Generation defaults
├── tokenizer.json          <-- Tokenizer definitions (offline)
├── tokenizer_config.json   <-- Tokenizer configuration (offline)
└── test_model.py           <-- Colab baseline test script
```

---

## ⚙️ Hardware & Environment Optimization

* **Device:** Explicitly locked to `torch.device("cpu")` to prevent CUDA OOM or missing driver errors on Intel integrated graphics.
* **RAM Footprint:** ~2.5 GB peak system RAM during inference, well within your 16 GB laptop capacity.
* **Multi-Threading:** PyTorch automatically uses your multicore CPU threads (`min(os.cpu_count(), 8)`) for responsive local generation.
* **100% Offline:** The tokenizer files were saved locally into the directory, meaning this model requires **zero internet access** or Hugging Face Hub connections to run.

---

## 💬 Chat Commands

While chatting in the terminal, you can use these special commands:

| Command | Action |
| :--- | :--- |
| `exit` or `quit` | Closes the chatbot cleanly |
| `clear` or `reset` | Wipes conversation history and clears the terminal |
| `help` | Shows available commands and tips |
| `Ctrl + C` | Safely interrupts generation or exits |

---

## 🎛️ Tuning Generation Parameters

You can customize response behavior by editing the `generation_kwargs` inside `chat.py`:

```python
generation_kwargs = dict(
    max_new_tokens=90,          # Length of generated response (tokens)
    temperature=0.75,           # Higher = more creative, lower = more deterministic
    top_p=0.90,                 # Nucleus sampling threshold
    top_k=50,                   # Top-k candidate filtering
    repetition_penalty=1.20,    # Prevents looping repetitive phrases
    no_repeat_ngram_size=3,     # Suppresses repeating 3-word n-grams
    pad_token_id=tokenizer.eos_token_id,
)
```

---

## 🛠️ Troubleshooting

* **Terminal Closes Immediately:**
  `start.bat` has built-in `pause` directives on exit or error. If you encounter any issues, run `start.bat` from a Windows PowerShell or Command Prompt window to view the full trace:
  ```powershell
  cd "%USERPROFILE%\Downloads\final_model"
  .\start.bat
  ```
* **Reinstalling Virtual Environment:**
  If you ever need to reset the virtual environment, simply delete the `venv` folder and run `start.bat`. It will automatically re-create the venv and re-install all CPU dependencies.
