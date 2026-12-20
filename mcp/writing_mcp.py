#!/usr/bin/env python3
"""Writing MCP server: returns the user's writing-style guide and examples on demand.

The guide lives in writing/style.md and writing/examples.md next to this file; edit them freely.
"""
import os

from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "writing")

mcp = FastMCP("Writing")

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


def _read(name):
    try:
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


@mcp.tool
def get_writing_style(include_examples: bool = True) -> str:
    """Get the user's personal writing-style guide (rules, voice, structure, LaTeX citation format)
    with verbatim examples of the user's own writing.

    Call this BEFORE drafting, rewriting, or editing any essay, reflection, report, email, or other
    prose that the user will submit or send as their own, then follow the guide exactly. Not needed
    for ordinary answers to questions.

    include_examples: also return excerpts of the user's own essays (default true; false saves tokens
    when the guide was already loaded earlier in this conversation).
    """
    parts = [_read("style.md")]
    if include_examples:
        parts.append(_read("examples.md"))
    text = "\n\n".join(p for p in parts if p)
    return text or "Error: the style guide files are missing from " + HERE


if __name__ == "__main__":
    mcp.run(show_banner=False)
