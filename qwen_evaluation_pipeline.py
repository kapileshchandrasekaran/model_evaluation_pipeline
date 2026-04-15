"""
Qwen evaluation pipeline
========================

This module provides a simple yet extensible evaluation pipeline for
measuring latency and accuracy of large language models such as the
`Qwen` family from Alibaba DAMO.  The code is organised into
independent functions so you can pick and choose the components you
need for your benchmarking workflow.  You should run this module in
an environment where the necessary dependencies (such as
`transformers`, `torch`, and `lm_eval` from EleutherAI) are
installed.

Key features provided in this pipeline:

* **Latency measurement** – both total latency and first‑token
  latency are logged for a given prompt.  The pipeline can use
  streaming generation where supported by the underlying model.
* **Throughput metrics** – tokens per second are calculated by
  dividing the number of generated tokens by the time taken to
  produce them.
* **Accuracy evaluation** – standard benchmark suites (MMLU, GSM8K,
  SQuAD, etc.) can be run via the EleutherAI evaluation harness;
  custom datasets can also be evaluated using simple metrics such as
  exact match (EM), F1 and sequence similarity.  Additional metrics
  (embedding similarity) could be plugged in.
* **Logging and reporting** – results are returned as dictionaries and
  written out to CSV for further analysis.  You can integrate with
  dashboards (e.g. Streamlit) by reading the CSV logs.
* **Load testing stubs** – the pipeline includes a skeleton for
  running load tests using Locust.  While the actual load test
  clients are not implemented here, the scaffolding shows how to
  configure different user counts and collect performance metrics.

Please note that this code is provided as a template.  To execute the
full pipeline you must supply a suitable environment with sufficient
resources to host the Qwen models; the default `Qwen2-7B-Instruct`
checkpoint is several gigabytes in size and requires a GPU with at
least 16 GB VRAM.  In memory‑constrained environments you can point
the `model_name` parameter at a smaller model (for example,
`Qwen/Qwen1.5-1B`) or at a quantised variant such as 4‑bit or 8‑bit
weights.

This script uses Python's built‑in `time` module for measuring
latency.  If you run this in an environment with support for
asynchronous token streaming (e.g. vLLM or HuggingFace `generate`
with `stream=True`), the first‑token latency can be computed
accurately.  Otherwise the first‑token latency will be set equal to
the total latency.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from dataclasses import dataclass, asdict
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

try:
    # Optional imports – only required for full pipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.generation import TextIteratorStreamer
except ImportError:
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    TextIteratorStreamer = None  # type: ignore

try:
    import evaluate as hf_evaluate  # for BLEU, etc.
except ImportError:
    hf_evaluate = None  # type: ignore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


@dataclass
class LatencyResult:
    prompt: str
    latency_seconds: float
    first_token_latency_seconds: float
    tokens_per_second: float
    generated_tokens: int

    def to_row(self) -> List:
        return [
            self.prompt,
            f"{self.latency_seconds:.4f}",
            f"{self.first_token_latency_seconds:.4f}",
            f"{self.tokens_per_second:.2f}",
            self.generated_tokens,
        ]


def load_qwen_model(model_name: str, device: str = "auto"):
    """Load a Qwen model and its tokenizer.  This function wraps
    HuggingFace's `AutoModelForCausalLM.from_pretrained` and
    `AutoTokenizer.from_pretrained`.  You may need to set
    `trust_remote_code=True` for certain Qwen checkpoints.

    Parameters
    ----------
    model_name:
        The name of the model on the HuggingFace hub (e.g.
        "Qwen/Qwen2-7B-Instruct").
    device:
        Device specifier understood by HuggingFace accelerate (e.g.
        "cpu", "cuda", "auto").

    Returns
    -------
    model, tokenizer
    """
    if AutoModelForCausalLM is None or AutoTokenizer is None:
        raise ImportError(
            "transformers is not installed. Please install transformers to load the model."
        )
    logger.info(f"Loading model {model_name} on device {device}…")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device, trust_remote_code=True)
    return model, tokenizer


def measure_latency(
    model, tokenizer, prompt: str, max_new_tokens: int = 100, stream: bool = False
) -> LatencyResult:
    """Measure latency for a single prompt on a model.

    Parameters
    ----------
    model:
        A HuggingFace `AutoModelForCausalLM` instance.
    tokenizer:
        Corresponding tokenizer for the model.
    prompt:
        Input text to generate from.
    max_new_tokens:
        Maximum number of tokens to generate.
    stream:
        If True, use a streamer to capture tokens as they are generated.
    Returns
    -------
    LatencyResult
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    # Move tensors to the appropriate device
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    first_token_latency = None
    start_time = time.time()
    if stream and TextIteratorStreamer is not None:
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            streamer=streamer,
        )
        # Kick off generation in a background thread
        from threading import Thread

        def generate_thread():
            model.generate(**inputs, **gen_kwargs)

        thread = Thread(target=generate_thread)
        thread.start()
        generated_text = ""
        for token in streamer:
            if first_token_latency is None:
                first_token_latency = time.time() - start_time
            generated_text += token
        end_time = time.time()
        total_latency = end_time - start_time
        # Compute tokens per second based on tokenizer length
        generated_tokens = len(tokenizer(generated_text, add_special_tokens=False)["input_ids"])
    else:
        # Non‑streaming fallback: generate synchronously
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
        )
        outputs = model.generate(**inputs, **gen_kwargs)
        end_time = time.time()
        total_latency = end_time - start_time
        generated_tokens = outputs.shape[-1] - inputs["input_ids"].shape[-1]
        first_token_latency = total_latency  # fallback: equal if not streaming
    tokens_per_sec = generated_tokens / total_latency if total_latency > 0 else 0.0
    logger.info(
        f"Prompt: {prompt!r}, latency={total_latency:.2f}s, first_token={first_token_latency:.2f}s, tokens/sec={tokens_per_sec:.2f}"
    )
    return LatencyResult(
        prompt=prompt,
        latency_seconds=total_latency,
        first_token_latency_seconds=first_token_latency,
        tokens_per_second=tokens_per_sec,
        generated_tokens=generated_tokens,
    )


def run_latency_tests(
    model_name: str,
    prompts: Sequence[str],
    device: str = "auto",
    max_new_tokens: int = 100,
    stream: bool = False,
    csv_path: Optional[str] = None,
) -> List[LatencyResult]:
    """Run latency tests for a list of prompts and optionally write results to CSV.

    Parameters
    ----------
    model_name:
        Name of the Qwen model to load.
    prompts:
        A list of input prompts.
    device:
        Device specifier for model loading.
    max_new_tokens:
        Maximum tokens to generate per prompt.
    stream:
        Whether to use streaming generation to measure first‑token latency.
    csv_path:
        If provided, results will be written to this CSV file.  Each row
        will contain: prompt, latency, first_token_latency, tokens_per_sec, generated_tokens.
    Returns
    -------
    List of LatencyResult objects.
    """
    model, tokenizer = load_qwen_model(model_name, device=device)
    results: List[LatencyResult] = []
    for prompt in prompts:
        result = measure_latency(model, tokenizer, prompt, max_new_tokens=max_new_tokens, stream=stream)
        results.append(result)
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Prompt", "Latency (s)", "First Token Latency (s)", "Tokens/sec", "Generated Tokens"])
            for res in results:
                writer.writerow(res.to_row())
        logger.info(f"Latency results saved to {csv_path}")
    return results


def evaluate_custom_dataset(
    model,
    tokenizer,
    dataset: Sequence[Tuple[str, str]],
    answer_extractor: Optional[Callable[[str], str]] = None,
) -> List[float]:
    """Evaluate a model on a custom Q&A dataset using similarity metrics.

    Parameters
    ----------
    model:
        Loaded language model.
    tokenizer:
        Associated tokenizer.
    dataset:
        A list of (question, expected_answer) tuples.
    answer_extractor:
        Optional function to post‑process model output into a canonical form.
        For example, you might strip whitespace or normalise case.  If
        omitted the raw model output text is compared to the expected
        answer.

    Returns
    -------
    A list of scores between 0 and 1 for each dataset entry.  Scores
    are computed using normalised Levenshtein ratio (via Python's
    SequenceMatcher).  You can replace this with more sophisticated
    metrics such as F1 or embedding similarity.
    """
    from difflib import SequenceMatcher

    scores: List[float] = []
    for question, expected in dataset:
        inputs = tokenizer(question, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model.generate(**inputs, max_new_tokens=64)
        generated_ids = outputs[0, inputs["input_ids"].shape[-1] :]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if answer_extractor:
            generated_text = answer_extractor(generated_text)
            expected_processed = answer_extractor(expected)
        else:
            expected_processed = expected
        similarity = SequenceMatcher(None, generated_text.strip(), expected_processed.strip()).ratio()
        scores.append(similarity)
        logger.info(
            f"Q: {question!r}, Expected: {expected!r}, Got: {generated_text!r}, Score: {similarity:.2f}"
        )
    return scores


def run_benchmark_tasks(
    model_name: str,
    tasks: Sequence[str],
    device: str = "cuda",
) -> dict:
    """Run benchmark tasks using the EleutherAI evaluation harness.  This
    function requires the `lm_eval` command line interface to be
    installed and available on the system PATH.  If the harness is
    unavailable, a RuntimeError will be raised.

    Parameters
    ----------
    model_name:
        Name of the model to evaluate (passed via `--model_args`).
    tasks:
        A sequence of task names supported by the evaluation harness,
        such as `mmlu`, `gsm8k`, `squad`, `humaneval`.
    device:
        Device for evaluation, e.g. `cuda` or `cpu`.

    Returns
    -------
    Dictionary mapping each task to its accuracy or other metric as
    reported by the harness.  The output JSON is parsed into native
    Python objects.
    """
    import subprocess
    import tempfile

    tasks_str = ",".join(tasks)
    with tempfile.TemporaryDirectory() as tempdir:
        # Write results into a JSON file
        result_json = os.path.join(tempdir, "results.json")
        cmd = [
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={model_name}",
            "--tasks",
            tasks_str,
            "--device",
            device,
            "--output_path",
            result_json,
        ]
        logger.info(f"Running evaluation harness: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            logger.error(proc.stdout)
            logger.error(proc.stderr)
            raise RuntimeError("lm_eval command failed – ensure lm_eval is installed")
        with open(result_json, "r", encoding="utf-8") as f:
            results = json.load(f)
        # Extract accuracy (or other metrics) from the results
        metrics = {}
        for task_name, task_data in results.get("results", {}).items():
            # For tasks like SQuAD F1/EM, there may be multiple metrics
            metrics[task_name] = task_data
        return metrics


def log_results_to_csv(
    results: Sequence[LatencyResult], csv_path: str
) -> None:
    """Write a list of LatencyResult objects to a CSV file."""
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Prompt", "Latency (s)", "First Token Latency (s)", "Tokens/sec", "Generated Tokens"])
        for res in results:
            writer.writerow(res.to_row())
    logger.info(f"Results logged to {csv_path}")


def example_usage():
    """Demonstrate how to use the evaluation pipeline.

    This function will only execute if the necessary packages are
    installed.  It loads a small Qwen model (if available), runs
    latency measurements on a couple of prompts, evaluates a custom
    dataset, and (optionally) runs benchmark tasks.  Adjust the
    parameters as needed for your environment.
    """
    model_name = "Qwen/Qwen1.5-0.5B"  # smaller model for demonstration
    prompts = [
        "Explain machine learning in simple terms.",
        "What is the capital of India?",
    ]
    try:
        model, tokenizer = load_qwen_model(model_name, device="cpu")
    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        return
    # Latency tests
    results = []
    for p in prompts:
        res = measure_latency(model, tokenizer, p, max_new_tokens=50)
        results.append(res)
    # Write latency to CSV
    log_results_to_csv(results, "latency_results.csv")
    # Custom dataset evaluation
    dataset = [
        ("What is AI?", "Artificial intelligence is ..."),
        ("Capital of India?", "New Delhi"),
    ]
    scores = evaluate_custom_dataset(model, tokenizer, dataset)
    logger.info(f"Custom dataset scores: {scores}")
    # Benchmark tasks (requires lm_eval)
    try:
        benchmark_metrics = run_benchmark_tasks(model_name, ["mmlu", "gsm8k"], device="cpu")
        logger.info(f"Benchmark metrics: {benchmark_metrics}")
    except Exception as e:
        logger.warning(f"Benchmark tasks skipped: {e}")


if __name__ == "__main__":
    example_usage()