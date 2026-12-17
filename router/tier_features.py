"""Feature extraction for the TwinRouterBench static study.

Only information that is visible to an online stepwise router is used.  The
static rows additionally expose ``total_steps`` and ``benchmark``; those are kept
as explicitly marked diagnostic features and are never part of the primary
"online" feature set.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
QUESTION_BANK = INPUTS / "question_bank.jsonl"


def load_rows(path: Path = QUESTION_BANK) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif text is not None:
                    parts.append(str(text))
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def message_text(msg: dict[str, Any]) -> str:
    parts = [flatten_content(msg.get("content"))]
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", tc) if isinstance(tc, dict) else tc
        if isinstance(fn, dict):
            parts.append(str(fn.get("name", "")))
            args = fn.get("arguments", "")
            if isinstance(args, dict):
                parts.append(json.dumps(args, ensure_ascii=False))
            elif args:
                parts.append(str(args))
    return "\n".join(parts)


def tool_commands(messages: list[dict[str, Any]]) -> list[str]:
    cmds: list[str] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", tc) if isinstance(tc, dict) else tc
            if not isinstance(fn, dict):
                continue
            raw = fn.get("arguments", "")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                args = {}
            cmd = args.get("command") if isinstance(args, dict) else None
            if isinstance(cmd, str) and cmd.strip():
                cmds.append(cmd)
    return cmds


def tool_outputs(messages: list[dict[str, Any]]) -> list[str]:
    return [flatten_content(m.get("content")) for m in messages if m.get("role") == "tool"]


_RETCODE_RE = re.compile(r"<returncode>\s*(-?\d+)\s*</returncode>")

_EDIT_PATTERNS = [
    re.compile(r"\bapply_patch\b"),
    re.compile(r"\bstr_replace"),
    re.compile(r"write_text\s*\("),
    re.compile(r"open\([^\n]*['\"]w"),
    re.compile(r"\bsed\s+-i"),
    re.compile(r"\bperl\s+-[A-Za-z]*i"),
    re.compile(r"\bgit\s+apply\b"),
    re.compile(r"\bpatch\s+-p"),
    re.compile(r"cat\s*<<.*?>\s*\S+"),
    re.compile(r"\bcat\s+>\s*\S+"),
    re.compile(r"\becho\b[^\n]*>\s*\S+\.py"),
    re.compile(r"\btee\s+\S+\.py"),
    re.compile(r"Path\([^\n]*\)\.write"),
]
_TEST_RE = re.compile(
    r"(?:\bpytest\b|\bunittest\b|\bruntests\.py\b|\bmanage\.py\s+test\b|"
    r"\bnosetests\b|\btox\b|\bcoverage\s+run\b|\b-t\s+test|\btest_[A-Za-z0-9_]+\.py\b)"
)
_INSPECT_RE = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:cat|sed|head|tail|less|grep|rg|find|ls|tree|awk|nl|wc|file|stat)\b"
)
_VCS_RE = re.compile(r"\bgit\s+(?:diff|status|log|show|sw|stash|checkout|branch|apply)\b")
_INSTALL_RE = re.compile(r"\b(?:pip|pip3|uv|conda|apt-get|apt|npm|yarn|pnpm)\s+(?:install|add)\b")
_REPRO_RE = re.compile(r"\b(?:python|python3|pytest)\b")
_ARTIFACT_RE = re.compile(r"(?:git\s+diff[^\n]*>\s*\S+|patch\.txt|\.patch\b|\.diff\b)")


def command_categories(cmd: str) -> set[str]:
    cats: set[str] = set()
    if any(p.search(cmd) for p in _EDIT_PATTERNS):
        cats.add("edit")
    if _TEST_RE.search(cmd):
        cats.add("test")
    if _INSPECT_RE.search(cmd):
        cats.add("inspect")
    if _VCS_RE.search(cmd):
        cats.add("vcs")
    if _INSTALL_RE.search(cmd):
        cats.add("install")
    if _ARTIFACT_RE.search(cmd):
        cats.add("artifact")
    if "edit" not in cats and _REPRO_RE.search(cmd):
        cats.add("repro")
    if not cats:
        cats.add("other")
    return cats


_ERROR_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:[A-Za-z_][\w.]*\.)?([A-Za-z_]\w*(?:Error|Exception|Warning))\b[^\n]*"
    r"|(?:^|\n)\s*(FAILED|ERROR)\s+[^\n]+"
)
_TEST_RESULT_RE = re.compile(
    r"(?:\b(\d+)\s+passed\b|\b(\d+)\s+failed\b|\bFAILED\s+[\w./:-]+|\b\d+\s+errors?\b)",
    re.IGNORECASE,
)


def _fingerprint(text: str) -> str:
    """Normalise the most recent error-like line in a tool output."""
    matches = []
    for m in _ERROR_LINE_RE.finditer(text or ""):
        line = m.group(0).strip()
        line = re.sub(r"/[^\s:'\"]+", "<path>", line)
        line = re.sub(r"\d+", "#", line)
        line = re.sub(r"\s+", " ", line)
        matches.append(line[:200])
    if matches:
        return "ERR:" + matches[-1]
    m = re.search(r"(?:passed|failed|error|FAILED|ERROR)[^\n]{0,120}", text or "")
    if m:
        return "MSG:" + re.sub(r"\d+", "#", m.group(0).strip())[:200]
    return "NONE"


def extract_features(row: dict[str, Any]) -> dict[str, Any]:
    messages = row.get("messages") or []
    by_role: dict[str, list[dict[str, Any]]] = {}
    for msg in messages:
        by_role.setdefault(str(msg.get("role")), []).append(msg)

    assistants = by_role.get("assistant", [])
    tools = by_role.get("tool", [])
    users = by_role.get("user", [])
    last_assistant = assistants[-1] if assistants else {}
    last_tool = tools[-1] if tools else {}
    last_user = users[-1] if users else {}

    cmds = tool_commands(messages)
    outs = tool_outputs(messages)
    cmd_cats = [command_categories(c) for c in cmds]
    cmds_by_cat: Counter[str] = Counter()
    for cs in cmd_cats:
        cmds_by_cat.update(cs)
    last_cmd = cmds[-1] if cmds else ""
    last_cmd_cats = cmd_cats[-1] if cmd_cats else set()

    user_text = flatten_content(last_user.get("content"))
    assistant_text = flatten_content(last_assistant.get("content"))
    tool_text = flatten_content(last_tool.get("content"))
    tool_raw = protocol_output_text(tool_text)

    rc_match = _RETCODE_RE.search(tool_text)
    rc = int(rc_match.group(1)) if rc_match else (-1 if not tools else 0)

    # Error fingerprints over the tool outputs visible at this point.
    fps = [_fingerprint(protocol_output_text(o)) for o in outs]
    non_none = [f for f in fps if f != "NONE"]
    last_fp = non_none[-1] if non_none else "NONE"
    fp_counts = Counter(non_none)

    # Position of the most recent edit / test in the visible command history.
    def last_pos(pred) -> int:
        for idx in range(len(cmd_cats) - 1, -1, -1):
            if pred(cmd_cats[idx]):
                return idx
        return -1

    edit_pos = last_pos(lambda c: "edit" in c)
    test_pos = last_pos(lambda c: "test" in c)
    n_cmds = len(cmds)
    steps_since_edit = (n_cmds - 1 - edit_pos) if edit_pos >= 0 else n_cmds
    steps_since_test = (n_cmds - 1 - test_pos) if test_pos >= 0 else n_cmds

    any_edit = "edit" in cmds_by_cat
    any_test = "test" in cmds_by_cat
    output_has_diff = "diff --git" in tool_text
    output_has_updated = bool(re.search(r"updated\s+\S+", tool_text))
    output_failed = bool(re.search(r"\b(?:FAILED|failed|ERROR|Error|Traceback)\b", tool_text))
    output_passed = bool(re.search(r"\b\d+\s+passed\b|\bOK\b|all tests passed", tool_text, re.I))
    output_assert = bool(re.search(r"\bAssertionError\b|\bassert\b", tool_text))
    output_traceback = "Traceback (most recent call last)" in tool_text
    output_test_summary = bool(_TEST_RESULT_RE.search(tool_text))

    last_edit_then_test = any_edit and any_test and test_pos > edit_pos
    repeats = fp_counts.get(last_fp, 0) if last_fp != "NONE" else 0

    chars = [len(message_text(m)) for m in messages]
    tool_chars = len(tool_text)
    assistant_chars = len(assistant_text)
    user_chars = len(user_text)

    f: dict[str, Any] = {}
    # --- shallow sequence position (online step index is available, total_steps is not)
    f["step_index"] = int(row.get("step_index", 0))
    f["total_steps"] = int(row.get("total_steps", 0))
    f["step_frac"] = (
        f["step_index"] / f["total_steps"] if f["total_steps"] else 0.0
    )
    f["n_messages"] = len(messages)
    f["n_assistant"] = len(assistants)
    f["n_tool"] = len(tools)
    f["n_user"] = len(users)
    f["n_system"] = len(by_role.get("system", []))
    f["n_tool_calls"] = len(cmds)
    f["n_assistant_with_calls"] = sum(
        1 for m in assistants if m.get("tool_calls")
    )
    f["total_chars"] = sum(chars)
    f["max_message_chars"] = max(chars) if chars else 0
    f["mean_message_chars"] = sum(chars) / len(chars) if chars else 0.0

    # --- current observation
    f["last_role_is_tool"] = int(bool(messages) and messages[-1].get("role") == "tool")
    f["last_role_is_assistant"] = int(
        bool(messages) and messages[-1].get("role") == "assistant"
    )
    f["last_tool_rc"] = rc
    f["last_tool_nonzero"] = int(rc != 0)
    f["last_tool_chars"] = tool_chars
    f["assistant_chars"] = assistant_chars
    f["user_chars"] = user_chars
    f["last_command_chars"] = len(last_cmd)
    f["last_tool_has_traceback"] = int(output_traceback)
    f["last_tool_has_error"] = int(output_failed)
    f["last_tool_has_assertion"] = int(output_assert)
    f["last_tool_has_passed"] = int(output_passed)
    f["last_tool_has_diff"] = int(output_has_diff)
    f["last_tool_has_updated"] = int(output_has_updated)
    f["last_tool_has_test_summary"] = int(output_test_summary)
    f["last_tool_empty"] = int(tool_chars == 0)
    f["last_fp_repeat_count"] = repeats
    f["last_fp_is_new"] = int(last_fp != "NONE" and repeats == 1)
    f["n_distinct_error_fps"] = len(fp_counts)

    # --- command history / state machine
    for cat in ["edit", "test", "inspect", "repro", "vcs", "install", "artifact", "other"]:
        f[f"cum_{cat}"] = cmds_by_cat.get(cat, 0)
        f[f"last_cmd_{cat}"] = int(cat in last_cmd_cats)
    f["any_edit"] = int(any_edit)
    f["any_test"] = int(any_test)
    f["any_diff"] = int(any("diff --git" in o for o in outs))
    f["output_updated_seen"] = int(any(re.search(r"updated\s+\S+", o) for o in outs))
    f["edit_then_test"] = int(last_edit_then_test)
    f["steps_since_edit"] = steps_since_edit
    f["steps_since_test"] = steps_since_test
    f["last_cmd_is_edit"] = int("edit" in last_cmd_cats)
    f["last_cmd_is_test"] = int("test" in last_cmd_cats)
    f["last_cmd_is_inspect"] = int("inspect" in last_cmd_cats)

    # --- assistant intent indicators
    al = assistant_text.lower()
    for key in ["fix", "change", "edit", "test", "verify", "patch", "diff", "submit"]:
        f[f"assistant_mentions_{key}"] = int(key in al)

    # --- prompt-level static features
    f["user_has_pr_url"] = int(bool(re.search(r"https?://\S+", user_text)))
    f["user_chars_log"] = user_chars
    f["user_has_code"] = int("```" in user_text or "def " in user_text)
    f["user_has_test"] = int("test" in user_text.lower())
    f["user_question_marks"] = user_text.count("?")

    # --- textual state for the text branch
    recent_messages = []
    for m in messages[-4:]:
        recent_messages.append(f"[{m.get('role')}]\n{message_text(m)}")
    text = "\n".join(recent_messages)
    # Keep the task prompt once; it is otherwise repeated in history.
    text = f"[TASK]\n{user_text[:8000]}\n[RECENT]\n{text[-12000:]}"
    f["_text"] = text
    f["_last_user"] = user_text[:8000]
    return f


def protocol_output_text(tool_text: str) -> str:
    """Strip the mini-swe-agent <returncode>/<output> wrapper, roughly."""
    m = re.search(r"<output>\s*(.*?)\s*</output>", tool_text or "", re.S)
    return m.group(1) if m else (tool_text or "")


# Feature groups used by the experiments.
STATE_FEATURES = [
    "n_tool_calls",
    "n_assistant_with_calls",
    "last_role_is_tool",
    "last_role_is_assistant",
    "last_tool_rc",
    "last_tool_nonzero",
    "last_tool_chars",
    "assistant_chars",
    "last_command_chars",
    "last_tool_has_traceback",
    "last_tool_has_error",
    "last_tool_has_assertion",
    "last_tool_has_passed",
    "last_tool_has_diff",
    "last_tool_has_updated",
    "last_tool_has_test_summary",
    "last_tool_empty",
    "last_fp_repeat_count",
    "last_fp_is_new",
    "n_distinct_error_fps",
    "any_edit",
    "any_test",
    "any_diff",
    "output_updated_seen",
    "edit_then_test",
    "steps_since_edit",
    "steps_since_test",
    "last_cmd_is_edit",
    "last_cmd_is_test",
    "last_cmd_is_inspect",
    "cum_edit",
    "cum_test",
    "cum_inspect",
    "cum_repro",
    "cum_vcs",
    "cum_install",
    "cum_artifact",
    "cum_other",
    "last_cmd_edit",
    "last_cmd_test",
    "last_cmd_inspect",
    "last_cmd_repro",
    "last_cmd_vcs",
    "last_cmd_install",
    "last_cmd_artifact",
    "last_cmd_other",
    "assistant_mentions_fix",
    "assistant_mentions_change",
    "assistant_mentions_edit",
    "assistant_mentions_test",
    "assistant_mentions_verify",
    "assistant_mentions_patch",
    "assistant_mentions_diff",
    "assistant_mentions_submit",
    "user_has_pr_url",
    "user_has_code",
    "user_has_test",
    "user_question_marks",
]
DEPTH_FEATURES = [
    "step_index",
    "total_steps",
    "step_frac",
    "n_messages",
    "n_assistant",
    "n_tool",
    "n_user",
    "n_system",
    "total_chars",
    "max_message_chars",
    "mean_message_chars",
    "user_chars",
]
PAPER_STYLE_FEATURES = [
    "n_messages",
    "n_tool_calls",
    "n_tool",
    "n_assistant",
    "last_tool_has_traceback",
    "user_chars",
    "user_has_code",
    "user_has_test",
    "user_has_pr_url",
]
ALL_NUMERIC = STATE_FEATURES + DEPTH_FEATURES
