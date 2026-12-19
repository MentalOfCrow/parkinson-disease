"""Evaluate a LoRA adapter against its own base model, paired by seed.

    python -m parkinsons_Motor.training.adapter_eval --out runs/adapter_eval

loads the base model in 4-bit with the adapter on top and plays every
(task, seed) episode twice: adapter on ("trained") and adapter off ("base",
PEFT's ``disable_adapter``). Same weights, same seeds, greedy decoding, full
episodes, so the only difference between the two is the adapter.

All episodes run concurrently through the repository's own
``rollout_episode_async`` (prompts, action parsing, env stepping and grading
unchanged). Prompts that arrive together are generated as one left-padded
batch per variant, which makes the run several times faster than playing
episodes one by one. Batched greedy decoding can differ from unbatched
decoding in rare tokens (padding changes low-order bits).

Each finished episode is appended to ``<out>/results.jsonl`` and skipped on a
restart. ``<out>/summary.json`` holds per-task results and the per-seed
paired differences. On a machine with several GPUs run one process per GPU
with ``--seeds`` subsets and ``--port``s, then combine them with ``--merge``.

``--dry-run`` swaps the model for a constant-action stub (no torch, no GPU)
to check the plumbing.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import queue
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

ADAPTER = "virustechhacks/dbs-grpo-qwen3-4b"
ADAPTER_REVISION = "177202ccb734118a568bf7c33369dbc8191a7fe3"
BASE = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
BASE_REVISION = "bbe12ebf9362b3bcbf44e826e4c98910f2c02e72"
TASKS = ("easy", "medium", "hard")
SEEDS = (101, 202, 303, 404, 505)  # EVAL_SEEDS in the training notebook
VARIANTS = ("trained", "base")
REPO_ROOT = Path(__file__).resolve().parents[2]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── model ─────────────────────────────────────────────────────────────────


def load_model(adapter: str, adapter_revision: str | None, base: str, base_revision: str | None):
    """Base model in 4-bit with the LoRA adapter attached (fp16 compute).

    fp16 rather than the checkpoint's bf16 because the adapter was trained on a
    T4, which has no bf16, and so that T4-class GPUs can run this at all.
    """
    import bitsandbytes as bnb  # pyright: ignore[reportMissingImports]
    import torch  # pyright: ignore[reportMissingImports]
    from peft import PeftModel  # pyright: ignore[reportMissingImports]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # pyright: ignore[reportMissingImports]

    tokenizer = AutoTokenizer.from_pretrained(adapter, revision=adapter_revision)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base, revision=base_revision, device_map={"": 0}, dtype=torch.float16
    )
    for module in model.modules():
        if isinstance(module, bnb.nn.Linear4bit):
            module.compute_dtype = torch.float16
    model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision)
    model.eval()
    return model, tokenizer


class Batcher:
    """Collects prompts from concurrent episodes and generates them in batches."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_new_tokens: int,
        max_prompt_length: int,
        dry_run: bool = False,
        window_s: float = 0.15,
    ) -> None:
        self.model, self.tok = model, tokenizer
        self.max_new_tokens, self.max_prompt_length = max_new_tokens, max_prompt_length
        self.dry_run, self.window_s = dry_run, window_s
        self.q: queue.Queue = queue.Queue()
        self.n_batches, self.gen_s = 0, 0.0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def generate_for(self, variant: str):
        """A drop-in for ``train.llm_generate`` that routes through this batcher."""

        def _generate(model, tokenizer, prompt, **_):
            fut: Future = Future()
            self.q.put((variant, prompt, fut))
            return fut.result()

        return _generate

    def close(self) -> None:
        self.q.put(None)
        self.thread.join(timeout=30)

    def _loop(self) -> None:
        while True:
            first = self.q.get()
            if first is None:
                return
            time.sleep(self.window_s)  # let the other episodes' prompts arrive
            items = [first]
            while True:
                try:
                    nxt = self.q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self.q.put(None)
                    break
                items.append(nxt)
            for variant in VARIANTS:
                group = [it for it in items if it[0] == variant]
                if not group:
                    continue
                t = time.time()
                try:
                    outs = self._generate([p for _, p, _ in group], variant)
                except Exception as exc:
                    for _, _, f in group:
                        f.set_exception(exc)
                    continue
                self.gen_s += time.time() - t
                self.n_batches += 1
                for (_, _, f), out in zip(group, outs, strict=True):
                    f.set_result(out)

    def _generate(self, prompts: list[str], variant: str) -> list[tuple[str, Any, Any]]:
        if self.dry_run:
            return [('{"dbs_amplitude": 1.0}', None, None) for _ in prompts]
        import torch  # pyright: ignore[reportMissingImports]

        tok = self.tok
        tok.padding_side = "left"
        enc = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_prompt_length,
        ).to(self.model.device)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ctx = self.model.disable_adapter() if variant == "base" else contextlib.nullcontext()
        with torch.no_grad(), ctx:
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad_id,
            )
        width = enc["input_ids"].shape[1]
        results = []
        for i in range(len(prompts)):
            completion = out[i, width:]
            prompt_ids = enc["input_ids"][i][enc["attention_mask"][i].bool()].cpu()
            text = tok.decode(completion, skip_special_tokens=True)
            results.append((text, prompt_ids, completion.cpu()))
        return results


class _StubTokenizer:
    def apply_chat_template(self, messages, **_):
        return "\n".join(m["content"] for m in messages)


# ── environment server ────────────────────────────────────────────────────


def start_env_server(port: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "parkinsons_Motor.server.app:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=REPO_ROOT,
    )  # fmt: skip
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return proc
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError(f"env server exited with code {proc.returncode}") from None
            time.sleep(1)
    proc.kill()
    raise RuntimeError("env server did not become healthy in 120 s")


# ── evaluation ────────────────────────────────────────────────────────────


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


async def run_episodes(
    batcher: Batcher,
    tokenizer: Any,
    env_url: str,
    tasks: Sequence[str],
    seeds: Sequence[int],
    results_path: Path,
    *,
    max_new_tokens: int,
    max_prompt_length: int,
) -> None:
    from parkinsons_Motor.train import rollout_episode_async
    from parkinsons_Motor.training.llm_eval import _amp_from_history

    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=64))
    done = {(r["variant"], r["task_id"], r["seed"]) for r in load_rows(results_path)}
    lock = asyncio.Lock()
    t0 = time.time()

    async def one(variant: str, task_id: str, seed: int) -> None:
        start = time.time()
        traj = await rollout_episode_async(
            None,
            tokenizer,
            env_url,
            task_id=task_id,
            seed=seed,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
            max_prompt_length=max_prompt_length,
            generate=batcher.generate_for(variant),
        )
        amps = [a for a in map(_amp_from_history, traj.history) if a is not None]
        row = {
            "variant": variant,
            **traj.to_dict(),
            "mean_amp_ma": statistics.mean(amps) if amps else 0.0,
            "wall_s": round(time.time() - start, 1),
        }
        async with lock:
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        log(
            f"{variant:7s} {task_id:6s} seed={seed} score={traj.grader_score:.4f} "
            f"success={traj.episode_success} steps={traj.n_steps} "
            f"invalid={traj.invalid_count} elapsed={(time.time() - t0) / 60:.1f}min"
        )

    jobs = [one(v, t, s) for t in tasks for s in seeds for v in VARIANTS if (v, t, s) not in done]
    log(f"{len(done)} episodes already recorded, starting {len(jobs)} concurrently")
    for outcome in await asyncio.gather(*jobs, return_exceptions=True):
        if isinstance(outcome, BaseException):
            log(f"episode failed: {outcome!r}")


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per task: each variant's scores, and the per-seed paired difference."""
    out: dict[str, Any] = {}
    for task_id in dict.fromkeys(r["task_id"] for r in rows):
        task_rows = [r for r in rows if r["task_id"] == task_id]
        entry: dict[str, Any] = {}
        for variant in VARIANTS:
            sel = [r for r in task_rows if r["variant"] == variant]
            if not sel:
                continue
            scores = [r["grader_score"] for r in sel]
            entry[variant] = {
                "n": len(sel),
                "seeds": [r["seed"] for r in sel],
                "mean_score": statistics.mean(scores),
                "sample_std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
                "min_score": min(scores),
                "max_score": max(scores),
                "pass_rate": sum(r["episode_success"] for r in sel) / len(sel),
                "mean_invalid_actions": statistics.mean(r["invalid_count"] for r in sel),
                "n_truncated": sum(bool(r.get("truncated")) for r in sel),
            }
        by = {(r["variant"], r["seed"]): r["grader_score"] for r in task_rows}
        seeds = sorted({r["seed"] for r in task_rows})
        diffs = [
            by[("trained", s)] - by[("base", s)]
            for s in seeds
            if ("trained", s) in by and ("base", s) in by
        ]
        if diffs:
            entry["paired_difference"] = {
                "n": len(diffs),
                "mean": statistics.mean(diffs),
                "per_seed": diffs,
                "trained_better": sum(d > 0 for d in diffs),
            }
        out[task_id] = entry
    return out


def environment_info(dry_run: bool) -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version()}
    if dry_run:
        return info
    import bitsandbytes  # pyright: ignore[reportMissingImports]
    import peft  # pyright: ignore[reportMissingImports]
    import torch  # pyright: ignore[reportMissingImports]
    import transformers  # pyright: ignore[reportMissingImports]

    info.update(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        transformers=transformers.__version__,
        peft=peft.__version__,
        bitsandbytes=bitsandbytes.__version__,
    )
    return info


def write_summary(out_dir: Path, rows: Sequence[dict[str, Any]], meta: dict[str, Any]) -> Path:
    path = out_dir / "summary.json"
    path.write_text(json.dumps({"meta": meta, "results": summarise(rows)}, indent=2) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--adapter", default=ADAPTER)
    ap.add_argument("--adapter-revision", default=ADAPTER_REVISION)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--base-revision", default=BASE_REVISION)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-prompt-length", type=int, default=1280)
    ap.add_argument("--port", type=int, default=8000, help="port for the local env server")
    ap.add_argument("--env-url", default=None, help="use a running env server instead")
    ap.add_argument("--dry-run", action="store_true", help="constant-action stub, no GPU")
    ap.add_argument("--merge", type=Path, nargs="+", default=None,
                    help="combine these results.jsonl files into --out and summarise")  # fmt: skip
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.jsonl"

    meta: dict[str, Any] = {
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "base": args.base,
        "base_revision": args.base_revision,
        "protocol": {
            "tasks": args.tasks,
            "seeds": args.seeds,
            "max_turns": "full task length",
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "max_prompt_length": args.max_prompt_length,
            "enable_thinking": False,
            "base_variant": "same model with the LoRA adapter disabled",
            "decoding": "greedy, batched across concurrent episodes (left padding)",
        },
        "dry_run": args.dry_run,
    }
    if args.merge:
        rows = [row for path in args.merge for row in load_rows(path)]
        results_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        meta["merged_from"] = [str(p) for p in args.merge]
        log(f"wrote {write_summary(args.out, rows, meta)}")
        return

    t0 = time.time()
    if args.dry_run:
        model, tokenizer = None, _StubTokenizer()
    else:
        model, tokenizer = load_model(
            args.adapter, args.adapter_revision, args.base, args.base_revision
        )
    batcher = Batcher(
        model,
        tokenizer,
        max_new_tokens=args.max_new_tokens,
        max_prompt_length=args.max_prompt_length,
        dry_run=args.dry_run,
        window_s=0.01 if args.dry_run else 0.15,
    )
    server = None if args.env_url else start_env_server(args.port)
    env_url = args.env_url or f"http://127.0.0.1:{args.port}"
    try:
        asyncio.run(
            run_episodes(
                batcher,
                tokenizer,
                env_url,
                args.tasks,
                args.seeds,
                results_path,
                max_new_tokens=args.max_new_tokens,
                max_prompt_length=args.max_prompt_length,
            )
        )
    finally:
        batcher.close()
        if server is not None:
            server.terminate()
    meta.update(
        environment=environment_info(args.dry_run),
        generate_batches=batcher.n_batches,
        generate_minutes=round(batcher.gen_s / 60, 1),
        elapsed_minutes=round((time.time() - t0) / 60, 1),
    )
    log(f"wrote {write_summary(args.out, load_rows(results_path), meta)}")


if __name__ == "__main__":
    main()
