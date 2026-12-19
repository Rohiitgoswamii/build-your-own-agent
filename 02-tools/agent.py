"""
Chapter 2 - Tools
=================

A chatbot talks. An agent *acts*.

The trick: we describe some Python functions to the model. When it wants to
use one, it stops and replies with a `tool_use` block instead of an answer.
We run the function, send the result back, and loop - until the model
answers without asking for a tool.

That loop is the whole secret of every AI agent.

Run it:
    python 02-tools/agent.py
"""

import ast
import json
import operator
import os
from datetime import datetime

MODEL = "claude-opus-5-5"
MAX_STEPS = 50  # safety net so a confused agent can't loop (and bill) forever


# --- 1. The tools: plain Python functions ------------------------------------

def get_time():
    return datetime.now().strftime("%A %Y-%m-%d %H:%M:%S")


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg}


def calculator(expression):
    """Evaluate arithmetic safely (never call eval() on model output!)."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / ** % are allowed")
    return str(ev(ast.parse(expression, mode="eval").body))


def list_dir(path="."):
    return "\n".join(sorted(os.listdir(path)))


def read_file(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()[:20000]


# --- 2. Describe the tools to the model --------------------------------------
# The model never sees your code, only these names, descriptions and schemas.
# Good descriptions matter more than clever code.

def tool(fn, description, properties=None, required=()):
    """Bundle a function with the JSON schema the model will see."""
    return {"fn": fn, "schema": {
        "name": fn.__name__,
        "description": description,
        "input_schema": {"type": "object", "properties": properties or {},
                         "required": list(required)},
    }}


TOOLS = {t["schema"]["name"]: t for t in [
    tool(get_time, "Get the current local date and time."),
    tool(calculator, "Evaluate an arithmetic expression, e.g. '(3+4)*2**10'.",
         {"expression": {"type": "string"}}, ["expression"]),
    tool(list_dir, "List the files in a directory.",
         {"path": {"type": "string", "description": "Directory path, default '.'"}}),
    tool(read_file, "Read a text file and return its contents.",
         {"path": {"type": "string"}}, ["path"]),
]}


def tool_schemas(tools):
    return [t["schema"] for t in tools.values()]


# --- 3. The agent loop --------------------------------------------------------

def ask_claude(client, messages, tools):
    return client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        tools=tool_schemas(tools),
        messages=messages,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )


def run_tool(tools, block):
    """Run one tool call and package the result for the model."""
    try:
        if block.name not in tools:
            raise ValueError(f"unknown tool {block.name}")
        content, is_error = str(tools[block.name]["fn"](**block.input)), False
    except Exception as e:  # errors go back to the model - it can often recover
        content, is_error = f"Error: {e}", True
    return {"type": "tool_result", "tool_use_id": block.id,
            "content": content, "is_error": is_error}


def run_agent(client, messages, tools=TOOLS, log=print):
    for _ in range(MAX_STEPS):
        response = ask_claude(client, messages, tools)
        usage = getattr(response, "usage", None)
        if usage is not None:
            log(f"  [usage] in={usage.input_tokens:,} out={usage.output_tokens:,}")
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            return "[the model declined]"
        if response.stop_reason != "tool_use":
            # No tool requested: the model is done. Return its answer.
            return "".join(b.text for b in response.content if b.type == "text")

        # The model asked for one or more tools. Run them all and send every
        # result back in ONE user message.
        results = []
        for block in response.content:
            if block.type == "tool_use":
                log(f"  -> {block.name}({json.dumps(block.input)})")
                results.append(run_tool(tools, block))
        messages.append({"role": "user", "content": results})

    return "[stopped: reached MAX_STEPS]"


def main():
    import anthropic

    client = anthropic.Anthropic()
    messages = []
    print("Chapter 2: tools. Try: 'what is 2**64 and what files are here?'\n")
    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_text in ("exit", "quit"):
            break
        if user_text:
            messages.append({"role": "user", "content": user_text})
            print(f"\nclaude> {run_agent(client, messages)}\n")


if __name__ == "__main__":
    main()
