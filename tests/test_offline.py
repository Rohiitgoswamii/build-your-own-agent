"""
Offline tests: no API key, no network, no cost.

A FakeClient replays scripted model responses, so we can check that every
chapter's loop handles tool calls, results and stopping correctly.

    python -m unittest discover tests
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(chapter, filename="agent.py"):
    path = os.path.join(REPO, chapter, filename)
    spec = importlib.util.spec_from_file_location(f"{chapter}_{filename}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text(t):
    return NS(type="text", text=t)


def tool_use(name, input, id="toolu_1"):
    return NS(type="tool_use", name=name, input=input, id=id)


def reply(*blocks, stop=None):
    if stop is None:
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return NS(content=list(blocks), stop_reason=stop)


class FakeClient:
    """Mimics client.beta.messages.create() with scripted responses."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        # Snapshot the messages: the agent keeps appending to the same list.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def quiet(*_):
    pass


class TestChapter1(unittest.TestCase):
    def test_history_is_resent_every_turn(self):
        m = load("01-the-loop")
        client = FakeClient(reply(text("Hi Ana!")), reply(text("Your name is Ana.")))
        messages = []
        self.assertEqual(m.chat_turn(client, messages, "I'm Ana"), "Hi Ana!")
        self.assertEqual(m.chat_turn(client, messages, "Who am I?"), "Your name is Ana.")
        self.assertEqual(len(client.calls[1]["messages"]), 3)  # user, assistant, user
        self.assertEqual(client.calls[0]["model"], "claude-opus-5-5")

    def test_refusal(self):
        m = load("01-the-loop")
        client = FakeClient(reply(stop="refusal"))
        self.assertIn("declined", m.chat_turn(client, [], "..."))


class TestChapter2(unittest.TestCase):
    def test_tool_loop(self):
        m = load("02-tools")
        client = FakeClient(
            reply(tool_use("calculator", {"expression": "2**10 + 1"})),
            reply(text("It is 1025.")),
        )
        messages = [{"role": "user", "content": "2**10+1?"}]
        self.assertEqual(m.run_agent(client, messages, log=quiet), "It is 1025.")
        result = client.calls[1]["messages"][-1]["content"][0]
        self.assertEqual(result["tool_use_id"], "toolu_1")
        self.assertEqual(result["content"], "1025")
        self.assertFalse(result["is_error"])

    def test_logs_usage_for_each_model_response_that_has_it(self):
        m = load("02-tools")
        first = reply(tool_use("calculator", {"expression": "6*7"}))
        first.usage = NS(input_tokens=1234, output_tokens=56)
        without_usage = reply(tool_use("get_time", {}, "toolu_2"))
        last = reply(text("42"))
        last.usage = NS(input_tokens=1500, output_tokens=0)
        client = FakeClient(first, without_usage, last)
        logs = []
        self.assertEqual(m.run_agent(client, [], log=logs.append), "42")
        self.assertEqual(logs, [
            "  [usage] in=1,234 out=56",
            '  -> calculator({"expression": "6*7"})',
            "  -> get_time({})",
            "  [usage] in=1,500 out=0",
        ])

    def test_parallel_tools_and_errors_go_back_together(self):
        m = load("02-tools")
        client = FakeClient(
            reply(tool_use("calculator", {"expression": "__import__('os')"}, "a"),
                  tool_use("no_such_tool", {}, "b"),
                  tool_use("get_time", {}, "c")),
            reply(text("done")),
        )
        m.run_agent(client, [{"role": "user", "content": "x"}], log=quiet)
        results = client.calls[1]["messages"][-1]["content"]
        self.assertEqual([r["tool_use_id"] for r in results], ["a", "b", "c"])
        self.assertEqual([r["is_error"] for r in results], [True, True, False])

    def test_schemas(self):
        m = load("02-tools")
        names = [s["name"] for s in m.tool_schemas(m.TOOLS)]
        self.assertEqual(names, ["get_time", "calculator", "list_dir", "read_file"])


class TestChapter3(unittest.TestCase):
    def setUp(self):
        self.m = load("03-coding-agent")
        self.tmp = tempfile.TemporaryDirectory()
        self.m.ROOT = os.path.realpath(self.tmp.name)
        self.m.approve = lambda action: True

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_edit_run(self):
        m = self.m
        client = FakeClient(
            reply(tool_use("write_file", {"path": "hello.py", "content": "print('hi')\n"})),
            reply(tool_use("edit_file", {"path": "hello.py", "old_text": "'hi'",
                                         "new_text": "'hello'"})),
            reply(tool_use("run_command", {"command": f'"{sys.executable}" hello.py'})),
            reply(text("Works.")),
        )
        self.assertEqual(m.run_agent(client, [{"role": "user", "content": "go"}], log=quiet),
                         "Works.")
        last = client.calls[3]["messages"][-1]["content"][0]
        self.assertIn("exit code 0", last["content"])
        self.assertIn("hello", last["content"])

    def test_cannot_escape_project(self):
        with self.assertRaises(PermissionError):
            self.m.read_file("../../etc/passwd")
        with self.assertRaises(PermissionError):
            self.m.list_files("../*")

    def test_declined_action_is_reported_to_model(self):
        m = self.m
        m.approve = lambda action: False
        client = FakeClient(
            reply(tool_use("write_file", {"path": "x.txt", "content": "x"})),
            reply(text("OK, I won't.")),
        )
        m.run_agent(client, [{"role": "user", "content": "go"}], log=quiet)
        result = client.calls[1]["messages"][-1]["content"][0]
        self.assertTrue(result["is_error"])
        self.assertIn("declined", result["content"])
        self.assertFalse(os.path.exists(os.path.join(m.ROOT, "x.txt")))

    def test_edit_requires_unique_match(self):
        path = os.path.join(self.m.ROOT, "a.txt")
        with open(path, "w") as f:
            f.write("x x")
        with self.assertRaises(ValueError):
            self.m.edit_file("a.txt", "x", "y")


class TestChapter4(unittest.TestCase):
    def test_memory_survives_sessions(self):
        m = load("04-memory")
        with tempfile.TemporaryDirectory() as tmp:
            m.MEMORY_FILE = os.path.join(tmp, "memory.md")
            client = FakeClient(
                reply(tool_use("remember", {"fact": "Prefers Python over Go"})),
                reply(text("Noted!")),
            )
            m.run_agent(client, m.build_system_prompt(),
                        [{"role": "user", "content": "I love Python"}], log=quiet)
            # A brand-new session starts with the memory in its system prompt.
            self.assertIn("Prefers Python over Go", m.build_system_prompt())
            self.assertEqual(m.forget("python"), "Forgot 1 memories.")
            self.assertEqual(m.load_memories(), [])


class TestChapter5(unittest.TestCase):
    def test_bm25_ranks_relevant_chunk_first(self):
        m = load("05-rag")
        chunks = [
            {"source": "a.md:1", "text": "Cats sleep most of the day."},
            {"source": "b.md:1", "text": "The BM25 ranking function scores documents."},
            {"source": "c.md:1", "text": "Dogs like walks. Dogs like the park."},
        ]
        hits = m.BM25(chunks).search("how does bm25 ranking work")
        self.assertEqual(hits[0]["source"], "b.md:1")
        self.assertEqual(m.BM25(chunks).search("zebra"), [])

    def test_loads_this_repo_and_answers_with_search(self):
        m = load("05-rag")
        chunks = m.load_chunks(REPO)
        self.assertGreater(len(chunks), 10)
        search = m.make_search_tool(m.BM25(chunks))
        self.assertIn("[", search("agent loop tool_use stop_reason"))
        client = FakeClient(reply(tool_use("search_docs", {"query": "BM25"})),
                            reply(text("See [05-rag/README.md:1].")))
        out = m.run_agent(client, [{"role": "user", "content": "?"}], search, log=quiet)
        self.assertIn("05-rag", out)


class TestChapter6(unittest.TestCase):
    def test_real_mcp_handshake_and_tool_call(self):
        m = load("06-mcp")
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["NOTES_FILE"] = os.path.join(tmp, "notes.json")
            mcp = m.MCPClient([sys.executable, os.path.join(REPO, "06-mcp", "mcp_server.py")])
            try:
                self.assertEqual(mcp.server_name, "notes-from-scratch")
                tools = mcp.list_tools()
                self.assertEqual({t["name"] for t in tools}, {"add_note", "search_notes"})
                client = FakeClient(
                    reply(tool_use("add_note", {"title": "Launch", "body": "Jan 2027"})),
                    reply(tool_use("search_notes", {"query": "launch"}, "toolu_2")),
                    reply(text("Your launch is in Jan 2027.")),
                )
                out = m.run_agent(client, [{"role": "user", "content": "x"}], mcp, tools,
                                  log=quiet)
                self.assertEqual(out, "Your launch is in Jan 2027.")
                found = client.calls[2]["messages"][-1]["content"][0]["content"]
                self.assertIn("Launch: Jan 2027", found)
                with self.assertRaisesRegex(RuntimeError, "Unknown tool"):
                    mcp.call_tool("nope", {})
            finally:
                mcp.close()
                os.environ.pop("NOTES_FILE", None)


if __name__ == "__main__":
    unittest.main()
