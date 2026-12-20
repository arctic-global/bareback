"""Runs the same chat workloads against any OpenAI-compatible server.

Measure one server, then the other, with the same model and the GPU free:
    python tests/bench.py --url http://127.0.0.1:8080/v1 --label bareback
    python tests/bench.py --url http://127.0.0.1:61815/v1 --label llama
    python tests/bench.py --compare target/bench-llama.json target/bench-bareback.json
"""

import argparse
import json
import random
import statistics
import time
import urllib.request

CODE = '''def parse_orders(lines):
    orders = []
    for line in lines:
        parts = line.strip().split(",")
        if len(parts) != 4:
            continue
        order_id, customer, amount, status = parts
        try:
            amount = float(amount)
        except ValueError:
            continue
        if status not in ("open", "paid", "shipped"):
            continue
        orders.append({"id": order_id, "customer": customer, "amount": amount, "status": status})
    totals = {}
    for order in orders:
        totals[order["customer"]] = totals.get(order["customer"], 0) + order["amount"]
    best = None
    for customer, total in totals.items():
        if best is None or total > best[1]:
            best = (customer, total)
    return orders, totals, best
'''


def long_text(words):
    # Seeded, so every run and every server reads the same prompt.
    rng = random.Random(7)
    vocab = (
        "the river city market winter engine signal harbor garden letter council "
        "morning bridge station history machine ledger valley lantern season border"
    ).split()
    sentences = []
    while sum(len(s.split()) for s in sentences) < words:
        n = rng.randint(8, 18)
        sentences.append(" ".join(rng.choice(vocab) for _ in range(n)).capitalize() + ".")
    return " ".join(sentences)


WORKLOADS = {
    "short": ("Explain what a hash map is in three sentences.", 256),
    "story": ("Write a 400-word short story about a lighthouse keeper.", 768),
    "code_edit": (
        "Rewrite this function with type hints and a docstring. Keep the logic. "
        "Reply with the full code only.\n\n" + CODE,
        1024,
    ),
    "long_prompt": (long_text(6000) + "\n\nSummarize the text above in three bullet points.", 192),
}


def call(url, body, timeout=3600):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def request_body(model, prompt, max_tokens, effort):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "cache_prompt": False,
    }
    if effort:
        body["reasoning_effort"] = effort
    return body


def run_once(url, body):
    start = time.perf_counter()
    reply = call(url + "/chat/completions", body)
    wall = time.perf_counter() - start
    t = reply.get("timings", {})
    tokens = reply["usage"]["completion_tokens"]
    return {
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "completion_tokens": tokens,
        "prompt_per_second": t.get("prompt_per_second"),
        "predicted_per_second": t.get("predicted_per_second"),
        "end_to_end_per_second": tokens / wall,
        "seconds": wall,
        "finish_reason": reply["choices"][0]["finish_reason"],
    }


def median(runs, key):
    values = [r[key] for r in runs if r[key] is not None]
    return statistics.median(values) if values else None


def measure(args):
    url = args.url.rstrip("/")
    model = args.model or get(url + "/models")["data"][0]["id"]
    call(url + "/chat/completions", request_body(model, "Say hi.", 16, args.reasoning_effort))
    results = {"label": args.label, "model": model, "workloads": {}}
    for name, (prompt, max_tokens) in WORKLOADS.items():
        body = request_body(model, prompt, max_tokens, args.reasoning_effort)
        runs = [run_once(url, body) for _ in range(args.runs)]
        results["workloads"][name] = runs
        print(f"{name}: {summary(runs)}")
    path = f"target/bench-{args.label}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    print(f"Saved {path}")


def summary(runs):
    return (
        f"prompt {fmt(median(runs, 'prompt_per_second'))} tok/s, "
        f"reply {fmt(median(runs, 'predicted_per_second'))} tok/s, "
        f"end to end {fmt(median(runs, 'end_to_end_per_second'))} tok/s, "
        f"{median(runs, 'completion_tokens'):.0f} tokens"
    )


def fmt(value):
    return "n/a" if value is None else f"{value:,.0f}"


def compare(paths):
    sets = [json.load(open(p)) for p in paths]
    labels = [s["label"] for s in sets]
    metrics = [
        ("Prompt reading (tok/s)", "prompt_per_second"),
        ("Reply speed (tok/s)", "predicted_per_second"),
        ("Whole request (tok/s)", "end_to_end_per_second"),
    ]
    for title, key in metrics:
        print(f"\n{title}\n")
        print("| Workload | " + " | ".join(labels) + " |")
        print("| --- |" + " ---: |" * len(labels))
        for name in sets[0]["workloads"]:
            cells = [fmt(median(s["workloads"].get(name, []), key)) for s in sets]
            print(f"| {name} | " + " | ".join(cells) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", help="model name; default: the server's first model")
    p.add_argument("--label", default="server", help="names the results file")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--reasoning-effort", help="sent as reasoning_effort when given")
    p.add_argument("--compare", nargs="+", metavar="JSON", help="print tables from saved results")
    args = p.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        measure(args)


if __name__ == "__main__":
    main()
