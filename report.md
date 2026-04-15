# Evaluation Pipeline for Qwen Models

This document summarises an end‑to‑end approach for testing both **latency** and **accuracy** of Alibaba’s **Qwen** language models.  It follows industry best practices and uses code from the accompanying `qwen_evaluation_pipeline.py` script.  You can adapt the pipeline for your own experiments, whether you need to benchmark a voice assistant or prepare interview‑ready research.

## 1. Latency Testing

Latency is measured in two dimensions:

1. **Total latency** (time from issuing a prompt to receiving the final output).
2. **First‑token latency** (time until the model produces the first token).

The script uses the HuggingFace Transformers API to load a Qwen model and its tokenizer.  Latency is measured with Python’s `time` module.  First‑token latency can be measured with **streaming generation**: when the streamer yields the first token, the time is recorded.  If streaming is unavailable, the script falls back to the total latency as an approximation.

An example call to measure latency for the 7‑B parameter model is shown below (note that you need a GPU with ample memory to run it):

```python
from qwen_evaluation_pipeline import run_latency_tests

prompts = [
    "Explain machine learning in simple terms.",
    "Capital of India?"
]
# measure latency with streaming
results = run_latency_tests(
    model_name="Qwen/Qwen2-7B-Instruct",
    prompts=prompts,
    device="cuda",
    max_new_tokens=100,
    stream=True,
    csv_path="latency_results.csv"
)
for res in results:
    print(res)
```

The CSV file will contain the prompt, total latency, first‑token latency, tokens per second and the number of tokens generated.  These metrics are essential for understanding response times in a voice agent pipeline where the total latency should ideally stay below two seconds (speech‑to‑text + inference + text‑to‑speech).

## 2. Accuracy Evaluation

Accuracy depends strongly on the task.  The pipeline supports two types of accuracy testing:

### 2.1 Standard Benchmarks

For academic tasks you should use well‑established datasets and evaluation harnesses.  Recommended datasets include:

- **MMLU** (multi‑task language understanding) for reasoning
- **GSM8K** for grade school maths
- **SQuAD** for question answering
- **HumanEval** for code completion

These can be evaluated using EleutherAI’s *lm‑eval* harness.  In the script this is wrapped in the `run_benchmark_tasks` function:

```python
metrics = run_benchmark_tasks(
    model_name="Qwen/Qwen2-7B-Instruct",
    tasks=["mmlu", "gsm8k", "squad"],
    device="cuda"
)
print(metrics)
```

The harness returns metrics such as accuracy, F1, or exact match depending on the task.  For example, SQuAD reports both exact match and F1 scores【805948017081377†screenshot】.

### 2.2 Custom Dataset Testing

For your own chatbot or voice assistant, create a JSON or Python list of question/answer pairs.  The `evaluate_custom_dataset` function loops through each pair, generates an answer from the model and scores it against the expected answer using Python’s `SequenceMatcher` (normalised Levenshtein similarity).  You could replace this with more advanced metrics such as F1 or semantic similarity from embeddings.

Example:

```python
dataset = [
    ("What is AI?", "Artificial intelligence is ..."),
    ("Capital of India?", "New Delhi")
]
model, tokenizer = load_qwen_model("Qwen/Qwen1.5-0.5B", device="cpu")
scores = evaluate_custom_dataset(model, tokenizer, dataset)
print(scores)
```

Each score is between 0 and 1, where 1 means an exact match and 0 means no overlap.  For a voice agent you might target scores above ~0.8 on key questions.

## 3. Combined Latency + Accuracy Logging

In real deployments, you should log both latency and accuracy for each prompt.  You can store metrics in a CSV or a database and visualise them in dashboards (e.g. with Streamlit).  The following table illustrates what a combined log might look like:

| Prompt                 | Latency (s) | Tokens/sec | Similarity Score |
|------------------------|-------------|-----------:|-----------------:|
| "Explain ML in simple"| 0.90        |     45.0   |            0.92 |
| "Capital of India?"   | 1.20        |     40.0   |            0.88 |

You can compute throughput by dividing the number of generated tokens by latency.  First‑token latency should be monitored separately to ensure partial responses arrive quickly.

## 4. Load Testing

To understand how the model performs under concurrent traffic, use load testing frameworks such as **Locust** or **k6**.  While this repository does not implement a full load tester, you can use a Locust user class that sends prompts to your model endpoint (REST or gRPC) and records latency distributions.  Aim to measure average latency, 95th percentile (P95) latency and failure rates as you scale from 10 to 1000 concurrent users.

## 5. Optimisation Experiments

To reduce latency or memory footprint, experiment with different model configurations:

| Setup                | Expected Impact                        |
|----------------------|----------------------------------------|
| **FP16**             | Slightly faster inference               |
| **INT8 quantisation**| Much faster, smaller memory footprint   |
| **Key/Value cache**  | Dramatically reduces decoding latency  |
| **vLLM / TensorRT**  | High throughput via efficient kernels   |

Quantisation and vLLM require additional frameworks but can lower latency enough for real‑time applications.  Always verify that accuracy remains acceptable after optimisation.

## 6. Putting It All Together

The following high‑level workflow will produce a robust evaluation:

1. **Run benchmark datasets** (MMLU, GSM8K, SQuAD, HumanEval) using the evaluation harness; record accuracy per task.
2. **Measure latency** on representative prompts, capturing both total latency and first‑token latency.
3. **Execute load testing** to collect P95 latency and failure rates under increasing user loads.
4. **Experiment with different model configurations** (FP16, INT8, kv cache, vLLM) and record latency/accuracy trade‑offs.
5. **Log everything** into CSV or a monitoring dashboard.

If you integrate speech‑to‑text (STT) and text‑to‑speech (TTS) into the pipeline, include their latencies in the total budget.  For a responsive voice agent, aim for **< 2 seconds** end‑to‑end latency.

## 7. Next Steps

If you need a fully automated solution, extend the provided Python script with:

* **Dashboarding** – use Streamlit or Gradio to visualise latency distributions and accuracy scores.
* **Database storage** – log results to a database (e.g. SQLite, PostgreSQL) for long‑term tracking.
* **Continuous benchmarking** – schedule regular runs against new model checkpoints to track regression or improvement.

By following this structured approach you will obtain reliable, reproducible measurements of both latency and accuracy, enabling data‑driven decisions for your MTech research, interviews and real product deployments. The code and methodology are generalisable to other large language models beyond Qwen.