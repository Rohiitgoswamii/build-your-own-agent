# Chapter 2: Tools

> **Goal:** turn the chatbot into an agent. This is the most important chapter in the repo.

## The idea

We tell the model: "here are some functions you may ask me to call." When it wants one, it doesn't answer. It replies with a **tool call** and stops:

```text
stop_reason: "tool_use"
content: [ {type: "tool_use", id: "toolu_1", name: "calculator", input: {"expression": "2**64"}} ]
```

The model can't run code. **You** run `calculator("2**64")`, then send the result back, tagged with the same id:

```python
{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18446744073709551616"}
```

Then you call the model again. It might ask for another tool, or it might answer. Repeat until it answers:

```python
while True:
    response = ask_claude(client, messages, tools)
    messages.append({"role": "assistant", "content": response.content})
    if response.stop_reason != "tool_use":
        return answer                     # done
    results = [run_tool(b) for b in response.content if b.type == "tool_use"]
    messages.append({"role": "user", "content": results})
```

**That loop is an agent.** Claude Code, Cursor, Codex: they're all this loop with better tools, better prompts and a lot of polish.

## Read the code

Open [`agent.py`](agent.py) and follow the three numbered sections:

1. **The tools** are plain Python functions. Note `calculator` never calls `eval()`: model output is untrusted input.
2. **The descriptions** are all the model ever sees: a name, a description and a JSON Schema. A vague description gives you a confused agent.
3. **The loop.** Three rules that trip people up:
   - The model can ask for **several tools at once**. Run them all and send **all** results back in **one** message.
   - Errors are results too. Send them back with `is_error: True` and the model will often fix its own mistake (wrong path, bad input).
   - `MAX_STEPS` is a safety net so a confused agent can't loop forever. It should almost never trigger.

## Run it

```bash
python 02-tools/agent.py
```

Try: *"What's 2\*\*64, what time is it, and what's in README.md?"* and watch it call three tools.

Watch the `[usage]` line after each model call: sending the growing conversation and tool results back adds input tokens on later calls.

## Try it yourself

1. Add a `write_file` tool. (Chapter 3 shows a safe way.)
2. Ask *"what's 1/0?"* and watch the error go back to the model. What does it do with it?
3. Make a tool description deliberately vague. How does the agent's behaviour change?
4. Log `response.usage` per step. How do tool results affect token usage?

**Next:** [Chapter 3: A Coding Agent →](../03-coding-agent/)
