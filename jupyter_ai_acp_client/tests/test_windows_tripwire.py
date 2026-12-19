"""Windows tripwire for the upstream syncs.

Mg runs this package on Windows, where `jupyter_server` switches the event loop to
`WindowsSelectorEventLoopPolicy` (`jupyter_server/utils.py: maybe_patch_ioloop()`).
A `SelectorEventLoop` cannot create a subprocess with pipes, and `os.getpgid()` /
`os.killpg()` are Unix-only, so this fork replaced all three: the agent runs behind a
`subprocess.Popen` and a reader thread, and Step 3 of `_shutdown()` kills the process
tree with `psutil`.

The replacement is invisible until a chat is closed, and the shutdown path logs its
exceptions rather than raising them, so a sync that lets upstream's version back in
breaks the shutdown of every ACP persona quietly.  The merge of v0.4.0 hit exactly
this in two hunks of `base_acp_persona.py`, which is why it is checked here and not
left to review.

The calls are read from the syntax tree, not from the text: the file says
`os.killpg()` in a comment that explains why it is not called, and a text search
would answer that comment.
"""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
TESTS = PKG / "tests"

# Unix-only, and on Windows absent (os.getpgid, os.killpg) or a no-op
# (signal.SIGKILL, SIGTERM passed to a handle that only os.kill understands).
UNIX_ONLY = {"os.getpgid", "os.killpg", "signal.SIGKILL", "signal.SIGTERM", "signal.SIGINT"}


def _sources():
    for path in sorted(PKG.rglob("*.py")):
        if TESTS in path.parents:
            continue
        yield path


def _dotted_calls(tree):
    """Every `a.b(...)` call in the tree, as `a.b`, plus bare `a.b` attribute reads."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            parts = []
            cur = node
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
                found.add(".".join(reversed(parts)))
    return found


def _node(source, name, kind):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, kind) and getattr(node, "name", None) == name:
            return node
    raise AssertionError(f"no {kind.__name__} named {name!r}")


def test_the_package_calls_no_unix_only_process_api():
    for path in _sources():
        calls = _dotted_calls(ast.parse(path.read_text(encoding="utf-8")))
        bad = sorted(calls & UNIX_ONLY)
        assert not bad, (
            f"{path.relative_to(PKG.parent)} calls {', '.join(bad)}, which Windows "
            "does not have. The fork's replacements (psutil, the Popen bridge) are "
            "what make the shutdown work here; take them back if a sync brought this."
        )


def test_the_agent_subprocess_has_the_windows_branch():
    src = (PKG / "base_acp_persona.py").read_text(encoding="utf-8")
    func = _node(src, "_init_agent_subprocess", ast.AsyncFunctionDef)
    body = ast.get_source_segment(src, func) or ""
    assert "win32" in body, (
        "_init_agent_subprocess() lost its Windows branch: the plain "
        "asyncio.create_subprocess_exec() raises NotImplementedError on a "
        "SelectorEventLoop, which is what jupyter_server runs here."
    )
    assert "_PortableProcess" in body, "_PortableProcess() is what stands in for the asyncio process"
    assert "_stdout_bridge" in body, (
        "the reader thread that feeds the queue is the bridge; without it the "
        "stdin/stdout streams the connection is built on never deliver anything"
    )


def test_the_wrapper_gives_the_client_the_attributes_it_uses():
    # default_acp_client._init_connection() builds the connection from
    # proc.stdin / proc.stdout, and the shutdown path uses pid, returncode,
    # wait(), terminate() and kill(). A shim missing one of these fails in
    # the agent handshake, which reads as the agent having died at startup.
    src = (PKG / "base_acp_persona.py").read_text(encoding="utf-8")
    cls = _node(src, "_PortableProcess", ast.ClassDef)
    have = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for attr in ("stdin", "stdout", "pid"):
        assigned = any(
            isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" and t.attr == attr
                for t in n.targets
            )
            for n in ast.walk(cls)
        )
        assert assigned, f"_PortableProcess does not set .{attr}"
    for method in ("wait", "terminate", "kill"):
        assert method in have, f"_PortableProcess does not define {method}()"
    assert "returncode" in have, "_PortableProcess does not define returncode"


def test_the_terminal_manager_creates_a_windows_process_group():
    src = (PKG / "terminal_manager.py").read_text(encoding="utf-8")
    func = _node(src, "_create_terminal_process", ast.AsyncFunctionDef)
    body = ast.get_source_segment(src, func) or ""
    assert "win32" in body and "CREATE_NEW_PROCESS_GROUP" in body, (
        "_create_terminal_process() lost the Windows path. The process group flag "
        "is what keeps a Ctrl+C in the console from reaching the agent."
    )


def test_the_shutdown_uses_psutil_for_the_process_tree():
    src = (PKG / "base_acp_persona.py").read_text(encoding="utf-8")
    func = _node(src, "_shutdown", ast.AsyncFunctionDef)
    body = ast.get_source_segment(src, func) or ""
    assert "psutil" in body, (
        "_shutdown() Step 3 no longer walks the process tree with psutil: a goose "
        "subprocess leaves children, and killing only the parent leaks them."
    )
