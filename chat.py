"""
=============================================================================
Local GPT-2 Interactive Terminal Chatbot (CPU-Optimized)
=============================================================================
This script loads a fine-tuned GPT-2 causal language model locally from disk,
explicitly targets the CPU with optimized multi-threading, and provides an
interactive, conversational terminal chat session with token streaming.
=============================================================================
"""

import os
import sys
import time
import warnings
from threading import Thread

# Suppress unnecessary HF warnings and tokenizers parallelism noise
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer,
    logging as hf_logging,
)

# Silence standard transformers download / loading logs for a clean UI
hf_logging.set_verbosity_error()


def resolve_model_path():
    """
    Dynamically locate the model folder using script-relative paths to avoid
    hardcoded directory breaks when moving the folder or running from shortcuts.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Candidates in order of likelihood
    candidates = [
        script_dir,                               # When chat.py is in final_model
        os.path.join(script_dir, "final_model"),  # When chat.py is in root/parent
        os.path.join(os.path.expanduser("~"), "Downloads", "final_model"),  # Dynamic user fallback
    ]

    for path in candidates:
        if os.path.isdir(path):
            config_file = os.path.join(path, "config.json")
            weights_file = os.path.join(path, "model.safetensors")
            bin_file = os.path.join(path, "pytorch_model.bin")
            if os.path.exists(config_file) and (os.path.exists(weights_file) or os.path.exists(bin_file)):
                return os.path.abspath(path)

    raise FileNotFoundError(
        f"Could not locate valid GPT-2 model files (config.json + model.safetensors). "
        f"Searched candidates:\n" + "\n".join(f" - {c}" for c in candidates)
    )


def print_banner(model_dir: str, num_threads: int):
    """Prints a clean ASCII banner and system configuration."""
    os.system("cls" if os.name == "nt" else "clear")
    print("=" * 70)
    print("          LOCAL GPT-2 CONVERSATIONAL CHATBOT (CPU-ONLY)")
    print("=" * 70)
    print(f" [✓] Target Hardware : CPU (Intel / AMD, CUDA disabled)")
    print(f" [✓] Active Threads  : {num_threads} CPU worker threads")
    print(f" [✓] Model Location  : {model_dir}")
    print(f" [✓] Commands        : Type 'exit' or 'quit' to close")
    print(f"                       Type 'clear' or 'reset' to wipe chat history")
    print("=" * 70)
    print()


def main():
    # 1. Hardware & Environment Setup (Explicit CPU Target)
    device = torch.device("cpu")
    num_threads = min(os.cpu_count() or 4, 8)
    torch.set_num_threads(num_threads)

    # 2. Path Resolution
    try:
        model_dir = resolve_model_path()
    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        input("\nPress Enter to exit...")
        sys.exit(1)

    print("\n[+] Initializing environment and loading model into RAM...")
    print(f"    Folder: {model_dir}")
    print("    Please wait a few seconds (model is ~1.4 GB)...")
    start_time = time.time()

    # 3. Load Tokenizer & Model
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(device)
        model.eval()
    except Exception as err:
        print(f"\n[ERROR] Failed to load model or tokenizer: {err}")
        input("\nPress Enter to exit...")
        sys.exit(1)

    load_duration = time.time() - start_time
    print(f"[✓] Model successfully loaded in {load_duration:.1f}s!\n")
    time.sleep(1)

    print_banner(model_dir, num_threads)

    # 4. Interactive Conversation Loop
    conversation_history = []
    max_history_turns = 3

    print("AI is ready! Type your message below and press Enter.\n")

    stop_phrases = ["\nUser:", "\nUser", "\nAssistant:", "\nBot:", "\nHuman:"]

    while True:
        try:
            try:
                user_input = input("\nYou: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n\nSession ended. Goodbye!")
                break

            if not user_input:
                continue

            # Command checks
            lower_input = user_input.lower()
            if lower_input in ["exit", "quit", ":q"]:
                print("\nExiting chat session. Goodbye!\n")
                break

            if lower_input in ["clear", "reset"]:
                conversation_history.clear()
                print_banner(model_dir, num_threads)
                print("[Chat history reset. Starting a fresh conversation]\n")
                continue

            if lower_input in ["help", "/help"]:
                print("\nAvailable Commands:")
                print("  exit / quit : Exit this chat program")
                print("  clear/reset : Clear screen and reset conversation history")
                print("  help        : Show this help message\n")
                continue

            # Format conversational prompt
            prompt_parts = []
            for u, b in conversation_history[-max_history_turns:]:
                prompt_parts.append(f"User: {u}\nBot: {b}")
            prompt_parts.append(f"User: {user_input}\nBot:")
            full_prompt = "\n".join(prompt_parts)

            # Tokenize input
            inputs = tokenizer(full_prompt, return_tensors="pt").to(device)

            # Prevent context window overflow (GPT-2 max context is 1024)
            if inputs["input_ids"].shape[1] > 850:
                conversation_history.clear()
                full_prompt = f"User: {user_input}\nBot:"
                inputs = tokenizer(full_prompt, return_tensors="pt").to(device)

            # Streamer for real-time token output
            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )

            # Generation parameters tuned for coherent, non-repetitive dialogue
            generation_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=90,
                do_sample=True,
                temperature=0.75,
                top_p=0.90,
                top_k=50,
                repetition_penalty=1.20,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.eos_token_id,
            )

            # Run generation in background thread so tokens stream in main thread
            thread = Thread(target=model.generate, kwargs=generation_kwargs)
            thread.daemon = True
            thread.start()

            print("Bot: ", end="", flush=True)

            bot_reply_accumulated = []

            for new_text in streamer:
                # Check for dialogue turn stop markers
                current_accumulated = "".join(bot_reply_accumulated) + new_text
                matched_stop = None
                for sp in stop_phrases:
                    if sp in current_accumulated:
                        matched_stop = sp
                        break

                if matched_stop:
                    # Print only up to the stop marker
                    prefix = current_accumulated.split(matched_stop)[0]
                    already_printed = "".join(bot_reply_accumulated)
                    if len(prefix) > len(already_printed):
                        print(prefix[len(already_printed):], end="", flush=True)
                        bot_reply_accumulated.append(prefix[len(already_printed):])
                    break

                print(new_text, end="", flush=True)
                bot_reply_accumulated.append(new_text)

            thread.join()
            print()  # newline after completion

            full_reply = "".join(bot_reply_accumulated).strip()
            if full_reply:
                conversation_history.append((user_input, full_reply))

        except (KeyboardInterrupt, EOFError):
            print("\n\nSession terminated by user. Goodbye!")
            break
        except Exception as e:
            print(f"\n[Inference Error] {e}\n")


if __name__ == "__main__":
    main()
