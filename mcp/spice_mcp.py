#!/usr/bin/env python3
"""SPICE MCP server: runs circuit simulations with ngspice in batch mode and returns numeric results.

The model supplies the circuit, one analysis and the signals to probe; this server writes the
ngspice control block itself, so netlists never carry control commands (which could run shell code).
Tunables (environment variables): SPICE_MCP_TIMEOUT, SPICE_MCP_MEM_MB.
"""
import math
import os
import re
import resource
import subprocess
import tempfile

from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware

TIMEOUT = int(os.environ.get("SPICE_MCP_TIMEOUT", "30"))
MEM_MB = int(os.environ.get("SPICE_MCP_MEM_MB", "1024"))
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spice_models")
MAX_OUT = 6000

mcp = FastMCP("SPICE")

# llama-server adds its own keys (conversation_id, cwd, ...) to the arguments of every tool call.
# FastMCP rejects unknown arguments, so remove them before validation.
_SERVER_KEYS = {"conversation_id", "cwd", "runtime", "resp_type"}


class _StripServerKeys(Middleware):
    async def on_call_tool(self, context, call_next):
        args = context.message.arguments or {}
        if _SERVER_KEYS & args.keys():
            clean = {k: v for k, v in args.items() if k not in _SERVER_KEYS}
            context = context.copy(message=context.message.model_copy(update={"arguments": clean}))
        return await call_next(context)


mcp.add_middleware(_StripServerKeys())

_PREFIX = {-15: "f", -12: "p", -9: "n", -6: "u", -3: "m", 0: "", 3: "k", 6: "M", 9: "G"}


def _eng(x, unit=""):
    if x is None or not math.isfinite(x):
        return str(x)
    if unit in ("dB", "deg"):
        return f"{x:.4g} {unit}"
    if x == 0:
        return f"0 {unit}".strip()
    e = max(-15, min(9, int(math.floor(math.log10(abs(x)) / 3) * 3)))
    return f"{x / 10**e:.4g} {_PREFIX[e]}{unit}".strip()


def _clean_netlist(netlist):
    """Drop control blocks, analyses and .end from the model's netlist; check .include/.lib paths."""
    out, notes, in_control = [], [], False
    for raw in netlist.replace("\r", "").split("\n"):
        line = raw.strip()
        low = line.lower()
        if low.startswith(".control"):
            in_control = True
            notes.append("removed a .control block (this tool writes the control commands)")
            continue
        if in_control:
            in_control = not low.startswith(".endc")
            continue
        if re.match(r"\.(op|ac|dc|tran|noise|tf|disto|pz|sens|end|print|plot|probe|save|meas|measure)\b", low):
            if low != ".end":
                notes.append(f"removed '{line}' (give the analysis and probes as tool arguments)")
            continue
        if re.match(r"\.(include|inc|lib)\b", low):
            parts = line.split(None, 2)
            name = parts[1].strip("'\"") if len(parts) > 1 else ""
            path = os.path.join(MODELS, os.path.basename(name))
            if os.path.basename(name) != name or not os.path.isfile(path):
                raise ValueError(f"{line!r}: only model files in the tool's spice_models folder can be "
                                 f"included, by bare file name. Available: {', '.join(sorted(os.listdir(MODELS)))}")
            line = f".include {path}" if low.startswith((".include", ".inc")) else f".lib {path} {parts[2] if len(parts) > 2 else ''}"
        out.append(line)
    return "\n".join(out), notes


def _limits():
    limit = MEM_MB * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT, TIMEOUT + 1))
    except (ValueError, OSError):
        pass


def _read_wrdata(path, n_probes):
    """wrdata writes (x, y) column pairs per vector; complex values take an extra column."""
    rows = []
    with open(path) as f:
        for line in f:
            vals = [float(v) for v in line.split()]
            if not vals:
                continue
            step = len(vals) // n_probes
            rows.append((vals[0], [vals[k * step + 1] for k in range(n_probes)]))
    return rows


def _crossing(xs, ys, level, log_x):
    for k in range(1, len(ys)):
        if (ys[k - 1] - level) * (ys[k] - level) <= 0 and ys[k] != ys[k - 1]:
            x0, x1 = (math.log10(xs[k - 1]), math.log10(xs[k])) if log_x else (xs[k - 1], xs[k])
            x = x0 + (level - ys[k - 1]) * (x1 - x0) / (ys[k] - ys[k - 1])
            return 10**x if log_x else x
    return None


@mcp.tool
def simulate_circuit(netlist: str, analysis: str, probes: list[str] | None = None,
                     measures: list[str] | None = None, points: int = 21) -> str:
    """Simulate a circuit with ngspice and return numeric results. Use it to verify circuit
    calculations: bias points, gain, frequency response, cutoff frequencies, transients, ringing.

    netlist: SPICE element lines only (sources, R, C, L, D, Q, M, X, .model, .subckt, .param, .ic,
      .include <file>). Do NOT include analysis lines, .control blocks or .end. Node 0 is ground.
      Units: 3.3k, 47n, 10u, 1meg (M means milli). AC sweeps need a source with 'AC 1', e.g.
      'V1 in 0 DC 0 AC 1'; a step for transients: 'V1 in 0 PULSE(0 5 0 1n 1n 1 2)'.
      Built-in models: diodes D1N4148 D1N4007 DZ5V1 LED_RED; BJTs 2N3904 2N3906 2N2222;
      MOSFETs NMOS_GEN PMOS_GEN (Vth 2 V); op-amp subcircuit OPAMP_IDEAL (pins: +in -in out;
      100 dB gain, GBW 1 MHz, no supply rails), e.g. 'X1 inp inn out OPAMP_IDEAL'.
    analysis: one ngspice analysis command without the dot:
      'op' | 'ac dec 20 10 1meg' | 'tran 1u 5m' | 'dc V1 0 5 0.05'.
    probes: signals to report, e.g. ['v(out)', 'i(V1)', 'v(a,b)']. For 'ac', v()/i() probes are
      reported as magnitude in dB and phase in degrees automatically. For 'op', omit to get all
      node voltages and source currents.
    measures: optional ngspice measure commands, e.g. ['meas ac f3db when vdb(out)=-3',
      'meas tran tr trig v(out) val=0.5 rise=1 targ v(out) val=4.5 rise=1'].
    points: rows in the returned table (default 21, max 60); summary values use every simulated point.
    """
    try:
        body, notes = _clean_netlist(netlist)
    except ValueError as e:
        return f"Error: {e}"
    analysis = " ".join(analysis.strip().lstrip(".").split())
    kind = analysis.split(" ")[0].lower() if analysis else ""
    if kind not in ("op", "ac", "dc", "tran"):
        return "Error: analysis must start with op, ac, dc or tran, e.g. 'ac dec 20 10 1meg'."
    probes = [p.strip() for p in (probes or []) if p.strip()]
    measures = [m.strip() for m in (measures or []) if m.strip()]
    for m in measures:
        if not re.match(r"meas(ure)?\s+(ac|dc|tran|op)\s", m, re.I) or re.search(r"\bshell\b|[;`]", m):
            return f"Error: invalid measure {m!r}; use e.g. 'meas ac f3db when vdb(out)=-3'."
    points = max(2, min(int(points), 60))

    # ac: plain v()/i() probes become dB magnitude and continuous phase in degrees
    columns = []
    for p in probes:
        if not re.fullmatch(r"[A-Za-z0-9_()#,.+\-*/ ]+", p):
            return f"Error: invalid probe {p!r}."
        if kind == "ac" and re.fullmatch(r"[vi]\([^()]+\)", p, re.I):
            columns += [(f"db({p})", f"|{p}| (dB)", "dB"), (f"180/pi*cph({p})", f"phase {p} (deg)", "deg")]
        else:
            unit = "V" if p.lower().startswith("v") else "A" if p.lower().startswith("i") else ""
            columns.append((p, p, unit))

    with tempfile.TemporaryDirectory(prefix="spice-") as tmp:
        ctl = [analysis]
        if kind == "op":
            ctl.append("print " + (" ".join(c[0] for c in columns) if columns else "all"))
        elif columns:
            ctl.append("wrdata data.txt " + " ".join(c[0] for c in columns))
        ctl += measures
        deck = (f"* simulation\n.include {os.path.join(MODELS, 'basic.lib')}\n{body}\n"
                f".control\nset wr_singlescale\nset noaskquit\n" + "\n".join(ctl) + "\n.endc\n.end\n")
        with open(os.path.join(tmp, "deck.cir"), "w") as f:
            f.write(deck)
        try:
            proc = subprocess.run(["ngspice", "-b", "deck.cir"], cwd=tmp, capture_output=True, text=True,
                                  timeout=TIMEOUT, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return f"Error: simulation ran longer than {TIMEOUT}s. Use a coarser step or shorter time span."
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        errors = [l.strip() for l in log.splitlines()
                  if re.search(r"\berror\b|fatal|unknown (sub)?circuit|singular matrix|no such vector|"
                               r"could not find|timestep too small|unrecognized|undefined", l, re.I)]
        data = os.path.join(tmp, "data.txt")
        rows = _read_wrdata(data, len(columns)) if columns and kind != "op" and os.path.exists(data) else []

    out = [f"ngspice: {analysis}"] + [f"Note: {n}" for n in notes]
    if errors:
        out.append("Simulator messages:\n" + "\n".join(dict.fromkeys(errors))[:1500])

    if kind == "op":
        vals = [l.strip() for l in log.splitlines() if re.match(r"\s*[\w()#,.+\-*/ ]+\s=\s[-+0-9.eE]+\s*$", l)]
        meas_names = {m.split()[2].lower() for m in measures}
        vals = [v for v in vals if v.split("=")[0].strip().lower() not in meas_names]
        if vals:
            out.append("Operating point:\n" + "\n".join(
                f"  {v.split('=')[0].strip()} = {_eng(float(v.split('=')[1]), 'A' if 'branch' in v or v.lower().startswith('i(') else 'V')}"
                for v in vals))
    elif rows:
        xname, xunit = {"ac": ("f", "Hz"), "tran": ("t", "s"), "dc": (analysis.split()[1] if len(analysis.split()) > 1 else "sweep", "")}[kind]
        xs = [r[0] for r in rows]
        log_x = kind == "ac"
        summary = []
        for k, (_, label, unit) in enumerate(columns):
            ys = [r[1][k] for r in rows]
            i_max, i_min = max(range(len(ys)), key=ys.__getitem__), min(range(len(ys)), key=ys.__getitem__)
            line = (f"  {label}: start {_eng(ys[0], unit)}, end {_eng(ys[-1], unit)}, "
                    f"max {_eng(ys[i_max], unit)} at {xname}={_eng(xs[i_max], xunit)}, "
                    f"min {_eng(ys[i_min], unit)} at {xname}={_eng(xs[i_min], xunit)}")
            if unit == "dB":
                ref = ys[0]
                f3 = _crossing(xs, ys, ref - 3.0103, log_x)
                if f3:
                    line += f"; -3 dB from start at {_eng(f3, 'Hz')}"
            if kind == "tran" and unit == "V" and abs(ys[-1] - ys[0]) > 1e-9:
                over = (ys[i_max] - ys[-1]) / (ys[-1] - ys[0]) * 100 if ys[-1] > ys[0] else (ys[-1] - ys[i_min]) / (ys[0] - ys[-1]) * 100
                if over > 0.5:
                    line += f"; overshoot {over:.1f}% of the step"
            summary.append(line)
        out.append("Summary (all simulated points):\n" + "\n".join(summary))
        if log_x:
            lo, hi = math.log10(xs[0]), math.log10(xs[-1])
            targets = [10 ** (lo + (hi - lo) * j / (points - 1)) for j in range(points)]
        else:
            targets = [xs[0] + (xs[-1] - xs[0]) * j / (points - 1) for j in range(points)]
        picks = sorted({min(range(len(xs)), key=lambda i: abs(xs[i] - t)) for t in targets})
        head = f"{xname} ({xunit})".strip() if xunit else xname
        table = [" | ".join([head] + [c[1] for c in columns])]
        for i in picks:
            table.append(" | ".join([f"{xs[i]:.4g}"] + [f"{rows[i][1][k]:.5g}" for k in range(len(columns))]))
        out.append(f"Table ({len(picks)} of {len(rows)} points):\n" + "\n".join(table))
    elif kind != "op" and columns and not errors:
        out.append("No data was produced; check node names and the analysis command.")

    meas_lines = [l.strip() for l in log.splitlines()
                  if measures and re.match(r"\s*(" + "|".join(re.escape(m.split()[2]) for m in measures) + r")\s*=", l, re.I)]
    if meas_lines:
        out.append("Measurements:\n" + "\n".join("  " + l for l in meas_lines))
    elif measures and not errors:
        out.append("Measurements: none produced (the condition may never occur in the simulated range).")

    text = "\n\n".join(out)
    return text if len(text) <= MAX_OUT else text[:MAX_OUT] + "\n[output truncated; request fewer points or probes]"


if __name__ == "__main__":
    mcp.run(show_banner=False)
