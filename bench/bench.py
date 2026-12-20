#!/usr/bin/env python3
"""Benchmark llama-server configurations: start, measure, stop, record. Run on the host.

usage: bench.py LABEL [ENV=VAL ...] [-- extra llama-server args]
"""
import glob
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080")
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "")}

TG_PROMPTS = [
    "Explain how a synchronous buck converter regulates its output voltage, including the role of the "
    "inductor, the duty cycle relation, continuous versus discontinuous conduction, and the main loss mechanisms.",
    "Write a Python function that parses a SPICE netlist into a list of components with their nodes and "
    "values (handling engineering suffixes like k, meg, u, n, p), with type hints and a short docstring.",
    "Write a short reflective paragraph on whether machines that imitate understanding can be said to understand.",
]


def req(path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(URL + path, data, HDR)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.load(resp)


def chat(messages, max_tokens, seed=1, cache=True):
    t = time.time()
    d = req("/v1/chat/completions", {"messages": messages, "max_tokens": max_tokens, "seed": seed,
                                     "cache_prompt": cache})
    d["_wall"] = time.time() - t
    return d


def long_prompt(n_chars=24000):
    text = ""
    for f in sorted(glob.glob(os.path.expanduser("~/llama.cpp/docs/**/*.md"), recursive=True)):
        text += open(f, errors="ignore").read() + "\n"
        if len(text) > n_chars:
            break
    return f"[{random.random()}]\n" + text[:n_chars] + "\n\nSummarize the above in one sentence."


def sample_mem():
    import glob  # card0 on Bazzite, card1 on CachyOS
    dev = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))[0].rsplit("/", 1)[0] + "/"
    rd = lambda f: int(open(dev + f).read()) // 2**20
    pid = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
    rss = 0
    if pid:
        for line in open(f"/proc/{pid[0]}/status"):
            if line.startswith("VmRSS"):
                rss = int(line.split()[1]) // 1024
    avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024
    return {"vram": rd("mem_info_vram_used"), "gtt": rd("mem_info_gtt_used"), "rss": rss, "avail": avail}


def net_bytes():
    for line in open("/proc/net/dev"):
        if line.strip().startswith("enp4s0:"):
            f = line.split(":")[1].split()
            return int(f[0]) + int(f[8])
    return 0


def wait_ready(proc, timeout=900):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return False
        try:
            if req("/health", timeout=3).get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def main():
    label = sys.argv[1]
    args = sys.argv[2:]
    extra = args[args.index("--") + 1:] if "--" in args else []
    envs = dict(a.split("=", 1) for a in (args[:args.index("--")] if "--" in args else args))
    box = envs.pop("BOX", os.environ.get("BOX", ""))  # distrobox container to start the server in; empty = none
    env_str = " ".join(f"{k}={v}" for k, v in envs.items())
    out_path = os.path.join(HERE, f"{label}.out")
    start = os.path.join(os.path.dirname(HERE), "scripts", "start-server.sh")
    cmd = f"{env_str} {start} {' '.join(extra)} --log-file {os.path.join(HERE, label)}.log"
    t0 = time.time()
    with open(out_path, "w") as out:
        argv = ["distrobox", "enter", box, "--", "bash", "-c", cmd] if box else ["bash", "-c", cmd]
        proc = subprocess.Popen(argv,
                                stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    res = {"label": label, "env": envs, "extra": extra}
    try:
        if not wait_ready(proc):
            res["error"] = "server did not start"
            raise RuntimeError(res["error"])
        res["load_s"] = round(time.time() - t0, 1)
        res["mem_after_load"] = sample_mem()
        chat([{"role": "user", "content": "Hi"}], 8)  # warm up

        pp = []
        for _ in range(2):
            d = chat([{"role": "user", "content": long_prompt()}], 1, cache=False)
            pp.append((d["timings"]["prompt_per_second"], d["timings"]["prompt_n"]))
        res["pp_tps"] = round(max(p[0] for p in pp), 1)
        res["pp_tokens"] = pp[0][1]

        tg, acc, nb, nt = [], [], 0, 0
        for k, p in enumerate(TG_PROMPTS):
            b0 = net_bytes()
            d = chat([{"role": "user", "content": p}], 600, seed=11 + k)
            nb += net_bytes() - b0
            tm = d["timings"]
            nt += tm["predicted_n"]
            tg.append(tm["predicted_per_second"])
            if tm.get("draft_n"):
                acc.append(tm.get("draft_n_accepted", 0) / tm["draft_n"])
        res["tg_tps"] = [round(x, 1) for x in tg]
        res["tg_mean"] = round(sum(tg) / len(tg), 1)
        res["net_KB_per_tok"] = round(nb / max(nt, 1) / 1024, 1)
        if acc:
            res["accept"] = round(sum(acc) / len(acc), 3)

        # follow-up turn: time before generation starts for a short new message
        msgs = [{"role": "user", "content": "In two sentences, what is a Bode plot?"}]
        d = chat(msgs, 400, seed=5)
        m = d["choices"][0]["message"]
        msgs += [{"role": "assistant", "content": m.get("content") or "",
                  "reasoning_content": m.get("reasoning_content") or ""},
                 {"role": "user", "content": "And what does the phase plot show?"}]
        d = chat(msgs, 1, seed=5)
        res["followup_prompt_ms"] = round(d["timings"]["prompt_ms"])
        res["followup_prompt_n"] = d["timings"]["prompt_n"]
        res["mem_end"] = sample_mem()
    except Exception as e:  # noqa: BLE001
        res.setdefault("error", repr(e))
    finally:
        pid = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
        for p in pid:
            os.kill(int(p), signal.SIGINT)
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            for p in pid:
                os.kill(int(p), signal.SIGKILL)
        text = re.sub(r"\x1b\[[0-9;]*m", "", open(out_path, errors="ignore").read())
        mem = {}
        for line in text.splitlines():
            m = re.search(r"-\s+(RPC0|Vulkan0)[^|]*\|\s*(\d+)\s*=\s*(\d+)\s*\+\s*\(\s*(\d+)", line)
            if m:
                mem[m.group(1)] = {"total": int(m.group(2)), "free": int(m.group(3)), "used": int(m.group(4))}
            m = re.search(r"-\s+Host\s*\|\s*(\d+)", line)
            if m:
                mem["Host"] = {"used": int(m.group(1))}
        res["mem_MiB"] = mem
    print(json.dumps(res))
    with open(os.path.join(HERE, "results.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
