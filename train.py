import argparse
import matplotlib.pyplot as plt
import tiktoken
import torch
from model import MiniLLM


# Hyperparameters
batch_size = 32
block_size = 64
n_embd = 128
num_heads = 4
n_layer = 4
max_iters = 1500
eval_interval = 300
learning_rate = 3e-4
device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description="Train MiniLLM on a text corpus.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume model, optimizer, and scheduler from checkpoint.pt",
    )
    args = parser.parse_args()

    torch.manual_seed(42)

    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # GPT-2 BPE tokenizer
    enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.n_vocab
    print(f"Loaded GPT-2 BPE tokenizer (vocab_size = {vocab_size})")

    data = torch.tensor(enc.encode(text), dtype=torch.long)
    if len(data) < block_size + 2:
        raise ValueError(
            f"data/input.txt only has {len(data)} tokens, but training needs at least "
            f"block_size + 2 = {block_size + 2}. "
            "Add more dialogue/script text to data/input.txt before training."
        )

    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    # Fall back to the full dataset for validation if the 10% split is too short to sample a batch
    if len(val_data) <= block_size + 1:
        print(f"Warning: Dataset is small ({len(data)} tokens). Using full dataset for train/val.")
        train_data = data
        val_data = data

    def get_batch(split):
        source = train_data if split == "train" else val_data
        ix = torch.randint(len(source) - block_size - 1, (batch_size,))
        x = torch.stack([source[i : i + block_size] for i in ix])
        y = torch.stack([source[i + 1 : i + block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss(model, eval_iters=50):
        model.eval()
        out = {}
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    model = MiniLLM(
        vocab_size=vocab_size,
        n_embd=n_embd,
        num_heads=num_heads,
        n_layer=n_layer,
        block_size=block_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_iters, eta_min=learning_rate * 0.1
    )
    history = {"steps": [], "train_loss": [], "val_loss": []}

    start_step = 0
    if args.resume:
        ckpt = torch.load("checkpoint.pt", map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = ckpt.get("step", 0) + 1
        print(f"Resumed training from step {start_step}")

    last_step = start_step
    for step in range(start_step, max_iters):
        last_step = step
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model)
            history["steps"].append(step)
            history["train_loss"].append(losses["train"])
            history["val_loss"].append(losses["val"])
            print(
                f"Step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f} "
                f"(lr={scheduler.get_last_lr()[0]:.2e})"
            )

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": last_step,
        "tokenizer": "gpt2",
        "vocab_size": vocab_size,
        "n_embd": n_embd,
        "num_heads": num_heads,
        "n_layer": n_layer,
        "block_size": block_size,
    }
    torch.save(checkpoint, "checkpoint.pt")
    print("Saved checkpoint to checkpoint.pt")

    if history["steps"]:
        plt.figure(figsize=(8, 4.5))
        plt.plot(history["steps"], history["train_loss"], label="Train Loss", marker="o")
        plt.plot(history["steps"], history["val_loss"], label="Validation Loss", marker="s")
        plt.xlabel("Iteration")
        plt.ylabel("Cross-Entropy Loss")
        plt.title("Mini-LLM Training & Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("loss_curve.png", dpi=150)
        print("Saved training plot to loss_curve.png")

    context = torch.tensor([[enc.eot_token]], dtype=torch.long, device=device)
    print("\n--- Generated Sample ---")
    print(enc.decode(model.generate(context, max_new_tokens=120, temperature=0.8)[0].tolist()))


if __name__ == "__main__":
    main()
