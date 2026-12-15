import argparse
import tiktoken
import torch
from model import MiniLLM


STOP_STRINGS = ("\nTONY STARK:", "<|endoftext|>")


def _is_stop_triggered(text, stop_strings=STOP_STRINGS):
    for stop in stop_strings:
        idx = text.find(stop)
        if idx != -1:
            return idx
    return -1


def _trailing_partial_stop_len(text, stop_strings=STOP_STRINGS):
    max_overlap = 0
    for stop in stop_strings:
        max_check = min(len(text), len(stop) - 1)
        for length in range(max_check, 0, -1):
            if text.endswith(stop[:length]):
                if length > max_overlap:
                    max_overlap = length
                break
    return max_overlap


def trim_tokens_to_block_size(enc, history_chunks, current_turn_prefix, block_size, reserve_tokens=32):
    max_context_tokens = max(1, block_size - reserve_tokens)
    prefix_ids = enc.encode(current_turn_prefix)
    if len(prefix_ids) >= max_context_tokens:
        return prefix_ids[-max_context_tokens:]

    budget = max_context_tokens - len(prefix_ids)
    kept_reversed = []
    for chunk in reversed(history_chunks):
        chunk_ids = enc.encode(chunk)
        if len(chunk_ids) <= budget:
            kept_reversed.append(chunk_ids)
            budget -= len(chunk_ids)
        else:
            break

    context_ids = []
    for chunk_ids in reversed(kept_reversed):
        context_ids.extend(chunk_ids)
    context_ids.extend(prefix_ids)
    return context_ids


def stream_reply(model, enc, history_chunks, user_prompt, max_tokens, temperature, top_k, top_p, block_size, device):
    turn_prefix = f"TONY STARK:\n{user_prompt}\n\nJ.A.R.V.I.S.:\n"
    prompt_ids = trim_tokens_to_block_size(enc, history_chunks, turn_prefix, block_size)
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    print("J.A.R.V.I.S.: ", end="", flush=True)

    raw_generated = ""
    printed_len = 0
    stopped_early = False

    for token_id in model.generate_stream(
        context,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k if top_k > 0 else None,
        top_p=top_p,
    ):
        raw_generated += enc.decode([token_id])
        stop_pos = _is_stop_triggered(raw_generated)
        if stop_pos != -1:
            clean_text = raw_generated[:stop_pos]
            if len(clean_text) > printed_len:
                print(clean_text[printed_len:], end="", flush=True)
                printed_len = len(clean_text)
            raw_generated = clean_text
            stopped_early = True
            break

        hold_back = _trailing_partial_stop_len(raw_generated)
        safe_end = len(raw_generated) - hold_back
        if safe_end > printed_len:
            print(raw_generated[printed_len:safe_end], end="", flush=True)
            printed_len = safe_end

    if not stopped_early and len(raw_generated) > printed_len:
        print(raw_generated[printed_len:], end="", flush=True)

    reply_text = raw_generated.strip()
    if not reply_text.endswith("\n"):
        print()

    history_chunks.append(f"{turn_prefix}{reply_text}\n\n")
    return reply_text


def main():
    parser = argparse.ArgumentParser(description="Interactive J.A.R.V.I.S. CLI for MiniLLM.")
    parser.add_argument("--prompt", type=str, default="Run diagnostics on the suit.", help="Single-turn prompt")
    parser.add_argument("--tokens", type=int, default=120, help="Max new tokens per response")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=40, help="Keep top-k tokens (0 to disable)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling threshold")
    parser.add_argument("--checkpoint", type=str, default="checkpoint.pt", help="Path to checkpoint")
    parser.add_argument("--interactive", action="store_true", help="Start interactive chat loop")
    parser.add_argument("--jarvis", action="store_true", help="Enable J.A.R.V.I.S. persona mode")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    enc = tiktoken.get_encoding(checkpoint.get("tokenizer", "gpt2"))

    block_size = checkpoint["block_size"]
    model = MiniLLM(
        vocab_size=checkpoint["vocab_size"],
        n_embd=checkpoint.get("n_embd", 128),
        num_heads=checkpoint.get("num_heads", 4),
        n_layer=checkpoint.get("n_layer", 4),
        block_size=block_size,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    temperature = args.temperature
    history_chunks = []

    if args.interactive:
        print(
            "J.A.R.V.I.S. online. Good evening, sir. "
            "(Commands: /clear, /temp <val>, /status, exit)\n"
        )
        while True:
            try:
                user_prompt = input("TONY STARK > ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nShutting down.")
                break

            if not user_prompt:
                continue

            lower = user_prompt.lower()
            if lower in {"exit", "quit"}:
                print("Powering down systems, sir.")
                break
            if lower == "/clear":
                history_chunks.clear()
                print("Conversation memory cleared, sir.\n")
                continue
            if lower == "/status":
                print(f"Turns in memory: {len(history_chunks)} | temp={temperature} | top_k={args.top_k} | top_p={args.top_p}\n")
                continue
            if lower.startswith("/temp "):
                try:
                    new_temp = float(user_prompt.split(maxsplit=1)[1])
                    if new_temp > 0:
                        temperature = new_temp
                        print(f"Temperature set to {temperature}, sir.\n")
                    else:
                        print("Temperature must be greater than 0, sir.\n")
                except ValueError:
                    print("Usage: /temp 0.7\n")
                continue

            stream_reply(
                model=model,
                enc=enc,
                history_chunks=history_chunks,
                user_prompt=user_prompt,
                max_tokens=args.tokens,
                temperature=temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                block_size=block_size,
                device=device,
            )
            print("-" * 40)
    else:
        stream_reply(
            model=model,
            enc=enc,
            history_chunks=history_chunks,
            user_prompt=args.prompt,
            max_tokens=args.tokens,
            temperature=temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            block_size=block_size,
            device=device,
        )


if __name__ == "__main__":
    main()
