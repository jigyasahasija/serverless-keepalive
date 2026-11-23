# Step 2 of the decision-model test (runs on a PACE GPU node, see scripts/pace/d3.sbatch): send every request in
# azure_requests.jsonl to a running vLLM server's /v1/systemone endpoint and save each answer's probabilities.
# Standard library only, so it runs in the vLLM environment without the project's dependencies.
#
#   python scripts/decision_models/score_d3.py --model vllm-sr/d3-mini \
#       --requests data/decision_models/azure_requests.jsonl --out data/decision_models/azure_d3-mini.jsonl
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def ask(url: str, model: str, req: dict, retries: int = 3) -> dict:
    body = json.dumps({"model": model, "state": req["state"], "questions": req["questions"]}).encode()
    err: Exception | None = None
    for attempt in range(retries):
        try:
            r = urllib.request.Request(url, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=120) as resp:
                a = json.loads(resp.read())["answers"]
            # The docs give the yes-probability both as "noul" and as probabilities["yes"]; take whichever is there.
            # The raw answers are kept too, in case the field names differ from the docs.
            long_gap = a["long_gap"]
            p_long = long_gap.get("noul", long_gap.get("probabilities", {}).get("yes"))
            return {"decision": req["decision"], "p_long": p_long,
                    "next_gap": a["next_gap"].get("probabilities"), "raw": a}
        except Exception as e:  # noqa: BLE001 - report the last error after the retries
            err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"decision {req['decision']}: {err}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://localhost:8000/v1/systemone")
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    reqs = [json.loads(line) for line in open(args.requests)]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool, open(args.out, "w") as f:
        for i, ans in enumerate(pool.map(lambda r: ask(args.url, args.model, r), reqs), 1):
            f.write(json.dumps({**ans, "model": args.model}) + "\n")
            if i % 500 == 0:
                print(f"{i:,}/{len(reqs):,} answered ({i / (time.time() - t0):.1f}/s)", flush=True)
    print(f"{args.model}: {len(reqs):,} decisions in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
