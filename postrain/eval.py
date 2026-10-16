"""pass@1 evaluation on the frozen Countdown eval set.

This is the measuring instrument, and it exists before any training does. Every
number in the final results table comes from here.

    python -m postrain.eval --model Qwen/Qwen2.5-0.5B
    python -m postrain.eval --model Qwen/Qwen2.5-0.5B --adapter you/postrain-sft

Reports three things per checkpoint:
    format_adherence  fraction of completions with a parseable <answer> block
    pass_at_1         fraction that are number-faithful AND hit the target
    mean_length       mean completion length in tokens

format_adherence is the product of stage 1. pass_at_1 is the headline of stage 4.
mean_length is reported alongside every win rate, because a model that merely got
longer can look better under a length-biased judge.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from postrain import data
from postrain.rewards import get as get_reward

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def evaluate(
    model_id: str,
    adapter: str | None = None,
    max_nums: int = 4,
    max_new_tokens: int = 300,
    batch_size: int = 16,
    task: str = "countdown",
    device: str | None = None,
) -> dict[str, Any]:
    """Greedy-decode the frozen eval set and score it. Greedy, so pass@1 is pass@1."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data.assert_template()
    rows = data.eval_split(max_nums=max_nums)
    reward_fn = get_reward(task)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # required for correct batched generation

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to(device).eval()

    completions: list[str] = []
    lengths: list[int] = []
    started = time.time()

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        prompts = [
            tok.apply_chat_template(
                data.as_chat(r["nums"], r["target"]),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy
                pad_token_id=tok.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1] :]
        lengths.extend(int((g != tok.pad_token_id).sum()) for g in gen)
        completions.extend(tok.batch_decode(gen, skip_special_tokens=True))
        print(f"  {min(start + batch_size, len(rows))}/{len(rows)}", end="\r")

    rewards = reward_fn(
        completions=completions,
        nums=[r["nums"] for r in rows],
        target=[r["target"] for r in rows],
    )

    n = len(rewards)
    result = {
        "model": model_id,
        "adapter": adapter,
        "n_problems": n,
        "format_adherence": sum(r > 0.0 for r in rewards) / n,
        "pass_at_1": sum(r >= 1.0 - 1e-9 for r in rewards) / n,
        "mean_reward": sum(rewards) / n,
        "mean_length": sum(lengths) / n,
        "eval_seed": data.EVAL_SEED,
        "template_version": data.TEMPLATE_VERSION,
        "wall_seconds": round(time.time() - started, 1),
    }

    # keep a few samples: the qualitative evidence is as useful as the number
    result["samples"] = [
        {"nums": rows[i]["nums"], "target": rows[i]["target"],
         "reward": rewards[i], "completion": completions[i][:800]}
        for i in range(min(5, n))
    ]
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="pass@1 on the frozen Countdown eval set")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter repo id or path")
    ap.add_argument("--max-nums", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--tag", default=None, help="name for the results file")
    args = ap.parse_args()

    res = evaluate(
        args.model,
        adapter=args.adapter,
        max_nums=args.max_nums,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )

    print()
    for key in ("format_adherence", "pass_at_1", "mean_reward", "mean_length"):
        print(f"  {key:18s} {res[key]:.4f}")

    tag = args.tag or (args.adapter or args.model).replace("/", "_")
    out = RESULTS_DIR / "eval" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
