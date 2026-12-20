#!/usr/bin/env python3
"""EE-Python MCP server: isolated, time- and memory-limited Python for electrical engineering.

Run it directly (python ee_mcp.py), not via `fastmcp run`, so the worker processes start correctly.
Tunables (environment variables): EE_MCP_TIMEOUT, EE_MCP_TIMEOUT_MAX, EE_MCP_MEM_MB, EE_MCP_MAX_CHARS.
"""
import os

# Keep BLAS single-threaded: avoids fighting llama-server for cores and keeps memory use predictable.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import ast
import cmath
import contextlib
import io
import math
import multiprocessing as mp
import resource
import traceback
import warnings

import numpy as np
import sympy as sp

try:
    import scipy
    from scipy import integrate, optimize, signal
except ImportError:
    scipy = integrate = optimize = signal = None

from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware

TIMEOUT_DEFAULT = int(os.environ.get("EE_MCP_TIMEOUT", "30"))
TIMEOUT_MAX = int(os.environ.get("EE_MCP_TIMEOUT_MAX", "120"))
MEM_MB = int(os.environ.get("EE_MCP_MEM_MB", "2048"))
MAX_CHARS = int(os.environ.get("EE_MCP_MAX_CHARS", "8000"))

# ----------------------------------------------------------------------------- EE helpers

a = cmath.exp(2j * math.pi / 3)  # 1∠120°
A_seq = np.array([[1, 1, 1], [1, a**2, a], [1, a, a**2]], dtype=complex)  # [Va,Vb,Vc] = A_seq @ [V0,V1,V2]
A_inv = np.linalg.inv(A_seq)

eps0 = 8.8541878128e-12  # F/m
mu0 = 1.25663706212e-6   # H/m
c0 = 299_792_458.0       # m/s
q = 1.602176634e-19      # C
kB = 1.380649e-23        # J/K

s = sp.Symbol("s")
t = sp.Symbol("t", positive=True)


def phasor(mag, deg):
    """Polar to rectangular: phasor(120, -30) -> complex."""
    return mag * np.exp(1j * np.deg2rad(deg))


def polar(z, digits=6):
    """Rectangular to readable polar string, e.g. '120 ∠ -30.00°'. Works on arrays too."""
    if np.ndim(z) > 0:
        return [polar(v, digits) for v in np.ravel(z)]
    z = complex(z)
    return f"{abs(z):.{digits}g} ∠ {math.degrees(cmath.phase(z)):.2f}°"


_PREFIX = {-24: "y", -21: "z", -18: "a", -15: "f", -12: "p", -9: "n", -6: "u", -3: "m",
           0: "", 3: "k", 6: "M", 9: "G", 12: "T", 15: "P"}


def eng(x, unit="", sig=4):
    """Engineering notation: eng(4.7e-9, 'F') -> '4.7 nF'. Complex values print as polar."""
    try:
        z = complex(x)
    except TypeError:
        return str(x)
    if z.imag != 0:
        return f"{eng(abs(z), unit, sig)} ∠ {math.degrees(cmath.phase(z)):.2f}°"
    v = z.real
    if v == 0 or not math.isfinite(v):
        return f"{v:g} {unit}".strip()
    exp3 = max(-24, min(15, int(math.floor(math.log10(abs(v)) / 3) * 3)))
    mant = f"{v / 10**exp3:.{sig}g}"
    if abs(float(mant)) >= 1000 and exp3 < 15:  # rounding pushed 999.96 up to 1000
        exp3 += 3
        mant = f"{v / 10**exp3:.{sig}g}"
    return f"{mant} {_PREFIX[exp3]}{unit}".strip()


def par(*Z):
    """Parallel combination: par(Z1, Z2, ...) or par([Z1, Z2, ...]). Works symbolically too."""
    if len(Z) == 1 and np.ndim(Z[0]) > 0:
        Z = tuple(Z[0])
    if any(isinstance(z, (int, float, complex, np.number)) and z == 0 for z in Z):
        return 0
    return 1 / sum(1 / z for z in Z)


def _denoise(v):
    """Zero out floating-point residue (e.g. 1e-16 zero-sequence in a balanced set)."""
    v = np.asarray(v, dtype=complex)
    scale = np.max(np.abs(v)) if v.size else 0.0
    v[np.abs(v) < 1e-12 * scale] = 0
    return tuple(v)


def seq(Va, Vb, Vc):
    """Phase -> sequence components: returns (V0, V1, V2)."""
    return _denoise(A_inv @ np.array([Va, Vb, Vc], dtype=complex))


def abc(V0, V1, V2):
    """Sequence -> phase quantities: returns (Va, Vb, Vc)."""
    return _denoise(A_seq @ np.array([V0, V1, V2], dtype=complex))


def delta_to_wye(Zab, Zbc, Zca):
    """Δ -> Y: returns (Za, Zb, Zc)."""
    S = Zab + Zbc + Zca
    return Zab * Zca / S, Zab * Zbc / S, Zbc * Zca / S


def wye_to_delta(Za, Zb, Zc):
    """Y -> Δ: returns (Zab, Zbc, Zca)."""
    P = Za * Zb + Zb * Zc + Zc * Za
    return P / Zc, P / Za, P / Zb


def zbase(kV_LL, MVA):
    """Base impedance in ohms from line-to-line kV and three-phase MVA."""
    return kV_LL**2 / MVA


def pu_change(z_pu, kV_old, MVA_old, kV_new, MVA_new):
    """Convert a per-unit impedance to a new voltage/power base."""
    return z_pu * (kV_old / kV_new) ** 2 * (MVA_new / MVA_old)


def db10(p):
    return 10 * np.log10(np.abs(p))


def db20(v):
    return 20 * np.log10(np.abs(v))


def idb10(d):
    return 10 ** (np.asarray(d) / 10)


def idb20(d):
    return 10 ** (np.asarray(d) / 20)


_E = {
    6: [1.0, 1.5, 2.2, 3.3, 4.7, 6.8],
    12: [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2],
    24: [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
         3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1],
}
for _n in (48, 96):
    _E[_n] = [round(10 ** (i / _n), 2) for i in range(_n)]


def nearest_e(value, series=24):
    """Nearest standard E-series value (6, 12, 24, 48, 96): nearest_e(4.9e3) -> 5100.0"""
    if series not in _E:
        raise ValueError(f"series must be one of {sorted(_E)}")
    if value <= 0:
        raise ValueError("value must be positive")
    d = math.floor(math.log10(value))
    cands = [b * 10**k for k in (d - 1, d, d + 1) for b in _E[series]]
    best = min(cands, key=lambda c: abs(math.log10(c / value)))
    return float(f"{best:.3g}")


def _sym_named(expr, name, default):
    return next((x for x in sp.sympify(expr).free_symbols if x.name == name), default)


def lt(f):
    """Laplace transform of f(t) -> F(s)."""
    return sp.laplace_transform(f, _sym_named(f, "t", t), s, noconds=True)


def ilt(F):
    """Inverse Laplace transform of F(s) -> f(t), for t > 0."""
    return sp.inverse_laplace_transform(F, _sym_named(F, "s", s), t)


HELPERS = {
    "math": math, "cmath": cmath, "np": np, "sp": sp,
    "scipy": scipy, "signal": signal, "optimize": optimize, "integrate": integrate,
    "j": 1j, "a": a, "A_seq": A_seq, "A_inv": A_inv, "pi": math.pi,
    "eps0": eps0, "mu0": mu0, "c0": c0, "q": q, "kB": kB, "s": s, "t": t,
    "phasor": phasor, "polar": polar, "eng": eng, "par": par, "seq": seq, "abc": abc,
    "delta_to_wye": delta_to_wye, "wye_to_delta": wye_to_delta,
    "zbase": zbase, "pu_change": pu_change,
    "db10": db10, "db20": db20, "idb10": idb10, "idb20": idb20,
    "nearest_e": nearest_e, "lt": lt, "ilt": ilt,
}

# ----------------------------------------------------------------------------- execution


def _show(v):
    if isinstance(v, (complex, np.complexfloating)):
        print(f"{complex(v):.6g}  =  {polar(v)}")
    else:
        print(v)


def _format_error(e, code):
    lines = code.splitlines()

    def src(n):
        return lines[n - 1].strip() if n and 0 < n <= len(lines) else ""

    if isinstance(e, SyntaxError):
        return f"SyntaxError on line {e.lineno}: {e.msg}\n    {src(e.lineno)}"
    frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "<ee>"]
    where = "\n".join(f"  line {f.lineno}: {src(f.lineno)}" for f in frames[-3:])
    name = "AssertionError (check failed)" if isinstance(e, AssertionError) else type(e).__name__
    return f"Traceback (your code):\n{where}\n{name}: {e}".rstrip(": ")


def _clip(text):
    if len(text) <= MAX_CHARS:
        return text
    head, tail = text[: MAX_CHARS * 2 // 3], text[-MAX_CHARS // 3:]
    cut = len(text) - len(head) - len(tail)
    return f"{head}\n... [{cut} characters truncated; print less] ...\n{tail}"


def _worker(code, conn, cpu_s):
    # The parent's stdout is the MCP protocol channel; never let C-level or os.system output reach it.
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    try:
        limit = MEM_MB * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
    except (ValueError, OSError):
        pass

    out, err = io.StringIO(), io.StringIO()
    ns = dict(HELPERS)
    ns["__name__"] = "__ee__"
    error = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), warnings.catch_warnings():
        warnings.simplefilter("default")
        try:
            tree = ast.parse(code, "<ee>", "exec")
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, "<ee>", "exec"), ns)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<ee>", "eval"), ns)
                if value is not None:
                    _show(value)
        except BaseException as e:  # noqa: BLE001 - report everything, including SystemExit
            error = _format_error(e, code)

    parts = []
    if out.getvalue().strip():
        parts.append(out.getvalue().strip())
    if err.getvalue().strip():
        parts.append("[stderr/warnings]\n" + err.getvalue().strip())
    if error:
        parts.append(error)
    if not parts:
        parts.append("(No output. The last line's value is shown automatically; otherwise use print().)")
    conn.send(_clip("\n\n".join(parts)))
    conn.close()


_CTX = mp.get_context("forkserver")
# The fork server doesn't inherit sys.path, so make this file's folder importable for it.
_HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (_HERE, os.environ.get("PYTHONPATH")) if p)
# The fork server imports this module (numpy, sympy, scipy, fastmcp) once; each call forks from it,
# so the heavy imports cost nothing per call.
_CTX.set_forkserver_preload([os.path.splitext(os.path.basename(__file__))[0]])  # import this file once


def execute(code: str, timeout_s: int = TIMEOUT_DEFAULT) -> str:
    timeout_s = max(1, min(int(timeout_s), TIMEOUT_MAX))
    rx, tx = _CTX.Pipe(duplex=False)
    proc = _CTX.Process(target=_worker, args=(code, tx, timeout_s + 2), daemon=True)
    proc.start()
    tx.close()
    try:
        if rx.poll(timeout_s):
            return rx.recv()
        return (f"TimeoutError: code ran longer than {timeout_s}s and was stopped. "
                f"Try a numeric method instead of symbolic, a smaller sweep, or a larger timeout_s "
                f"(max {TIMEOUT_MAX}).")
    except EOFError:
        proc.join(1)
        return (f"Worker process died (exit code {proc.exitcode}). It most likely exceeded the "
                f"{MEM_MB} MB memory or CPU limit. Reduce array sizes or symbolic complexity.")
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(1)
        rx.close()


# ----------------------------------------------------------------------------- MCP tool

mcp = FastMCP("EE-Python")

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


@mcp.tool
def run_python(code: str, timeout_s: int = TIMEOUT_DEFAULT) -> str:
    """Run Python 3 for electrical-engineering calculations and verification.

    Each call runs in a fresh, isolated process: nothing persists between calls, so define every
    variable you need in the same call. The value of the last line is printed automatically
    (complex numbers also as polar); use print() for anything else. Use assert to check results
    (KCL/KVL sums ≈ 0, power balance, ratings, limits) — a failed assert is reported clearly.

    Pre-loaded: math, cmath, np, sp (sympy), scipy, signal, optimize, integrate, j=1j, pi.
    Helpers: phasor(mag, deg) -> complex; polar(z) -> 'mag ∠ deg°'; eng(x, 'unit') -> '4.7 nF';
    par(*Z) parallel impedance; seq(Va,Vb,Vc) -> (V0,V1,V2); abc(V0,V1,V2) -> (Va,Vb,Vc);
    a = 1∠120°, A_seq, A_inv; delta_to_wye(Zab,Zbc,Zca); wye_to_delta(Za,Zb,Zc);
    zbase(kV_LL, MVA); pu_change(z_pu, kV_old, MVA_old, kV_new, MVA_new);
    db10, db20, idb10, idb20; nearest_e(value, series=24) standard E6–E96 part values;
    sympy symbols s and t (t > 0) with lt(f) Laplace and ilt(F) inverse Laplace;
    constants eps0, mu0, c0, q, kB (SI).

    timeout_s: seconds before the run is stopped (default 30, max 120).
    """
    return execute(code, timeout_s)


if __name__ == "__main__":
    mcp.run(show_banner=False)
