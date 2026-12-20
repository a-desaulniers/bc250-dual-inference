#!/usr/bin/env python3
"""Run the EE problem set against llama-server and score answers.

usage: run_eval.py LABEL [key=value sampling overrides, e.g. presence_penalty=0] [--ids 1,2,3]
"""
import json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080") + "/v1/chat/completions"
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "")}
TOL = 0.02  # 2 % relative tolerance
INSTR = ("Solve the problem. Show your working briefly. End your reply with one final line of the form "
         "'ANSWER: <number>' giving only the number in the requested unit (no unit, no LaTeX).")


def parse(text):
    m = re.findall(r"ANSWER:\s*\**\s*([-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?)", text or "")
    return float(m[-1].replace(",", "")) if m else None


def main():
    label = sys.argv[1]
    over, ids = {}, None
    args = sys.argv[2:]
    if "--ids" in args:
        ids = {int(x) for x in args[args.index("--ids") + 1].split(",")}
        args = args[:args.index("--ids")]
    for a in args:
        k, v = a.split("=", 1)
        over[k] = float(v)
    probs = [p for p in json.load(open(os.path.join(HERE, "problems.json"))) if not ids or p["id"] in ids]
    rows, t_all = [], time.time()
    for p in probs:
        body = {"messages": [{"role": "user", "content": f"{p['q']} Give the result in {p['unit'] or 'plain units'}.\n\n{INSTR}"}],
                "max_tokens": 16384, "seed": 1000 + p["id"], **over}
        t = time.time()
        try:
            r = urllib.request.Request(URL, json.dumps(body).encode(), HDR)
            d = json.load(urllib.request.urlopen(r, timeout=1800))
            msg = d["choices"][0]["message"]
            got = parse(msg.get("content"))
            ok = got is not None and abs(got - p["answer"]) <= TOL * abs(p["answer"])
            row = {"id": p["id"], "ok": ok, "got": got, "want": p["answer"], "s": round(time.time() - t),
                   "think_chars": len(msg.get("reasoning_content") or ""), "tokens": d["usage"]["completion_tokens"]}
        except Exception as e:  # noqa: BLE001
            row = {"id": p["id"], "ok": False, "error": repr(e), "s": round(time.time() - t)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    score = sum(r["ok"] for r in rows)
    summary = {"label": label, "overrides": over, "score": f"{score}/{len(rows)}",
               "minutes": round((time.time() - t_all) / 60, 1),
               "mean_tokens": round(sum(r.get("tokens", 0) for r in rows) / len(rows)), "rows": rows}
    with open(os.path.join(HERE, "results.jsonl"), "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(f"SCORE {label}: {summary['score']} in {summary['minutes']} min, mean {summary['mean_tokens']} tokens")


if __name__ == "__main__":
    main()
