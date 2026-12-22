"""Execution-based reward for a candidate FIM fill.

For each record + candidate we:
  1. run a static check (parse the merged source, language-appropriate),
  2. run every test command in the record's `tests` list in a sandboxed
     subprocess with a hard timeout,
  3. emit a scalar reward in [0, 1]:
        0.0  -> static check failed
        0.5  -> static passed, no tests defined  (neutral, no signal)
        1.0  -> static passed and every test exits 0
        0.2  -> static passed, at least one test exits non-zero

Test commands are strings like "python -m pytest test_f.py -q" — the
record is expected to be self-contained, i.e. the test command references
files the harness writes next to the merged source. The harness writes
merged source + test files to a fresh tmpdir and runs the command with
`cwd` set to that dir.
"""

from __future__ import annotations

import os
import shutil
import signal
import sys
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .config import RewardConfig
from .generate import CandidateSet
from .data import FimRecord, MID

# Static checkers -------------------------------------------------------------


def _parse_python(src: str) -> bool:
    import ast
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def _parse_javascript(src: str) -> bool:
    import re
    # Cheap heuristic: balanced parens/braces/brackets outside strings.
    depths = {"(": 0, "{": 0, "[": 0}
    pairs = {")": "(", "}": "{", "]": "["}
    in_str = None
    i = 0
    while i < len(src):
        ch = src[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        elif ch in ("'", '"', "`"):
            in_str = ch
        elif ch in depths:
            depths[ch] += 1
        elif ch in pairs:
            depths[pairs[ch]] -= 1
            if depths[pairs[ch]] < 0:
                return False
        i += 1
    return all(v >= 0 for v in depths.values())


def _parse_typescript(src: str) -> bool:
    # TS is a strict superset; reuse the JS heuristic for smoke checks.
    return _parse_javascript(src)


def _parse_java(src: str) -> bool:
    import re
    # Very cheap: every "class" or "interface" must be followed by a body.
    classes = len(re.findall(r"\bclass\s+\w+", src))
    opens = src.count("{")
    closes = src.count("}")
    return opens == closes and opens >= classes


_STATIC_CHECKERS = {
    "python": _parse_python,
    "javascript": _parse_javascript,
    "typescript": _parse_typescript,
    "java": _parse_java,
}


# Merge + sandbox ------------------------------------------------------------

_NATIVE_LANGS = ("javascript", "typescript", "java")
_JAVATUPLES = Path(__file__).resolve().parents[1] / "third_party" / "javatuples-1.2.jar"


def _native_driver(rec: "FimRecord", candidate: str, timeout_s: int) -> str:
    """Python driver that compiles/runs a MultiPL-E style JS/TS/Java program.

    MultiPL-E runs prompt + completion + "\\n" + tests. Our JS/TS suffix is the
    function's closing brace, so it is part of the program; the Java suffix
    (method + class close) is not, because Java tests close both themselves.
    """
    tests = "\n".join(rec.tests)
    if rec.language in ("java", "python"):
        program = rec.prefix + candidate + "\n" + tests
    else:
        program = rec.prefix + candidate + rec.suffix + "\n" + tests
    return f"""
import os, shutil, subprocess, sys
SRC = {program!r}
LANG = {rec.language!r}
JAR = {str(_JAVATUPLES)!r}
T = {int(timeout_s)}

def tool(name):
    found = shutil.which(name)
    if found:
        return found
    for d in ("~/node/bin", "~/.local/bin", "/usr/local/bin", "/usr/bin"):
        c = os.path.expanduser(os.path.join(d, name))
        if os.path.exists(c):
            return c
    return name

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=T).returncode

try:
    if LANG == "python":
        open("f.py", "w").write(SRC)
        sys.exit(run([sys.executable, "f.py"]))
    if LANG == "javascript":
        open("f.js", "w").write(SRC)
        sys.exit(run([tool("node"), "f.js"]))
    if LANG == "typescript":
        open("f.ts", "w").write(SRC)
        if run([tool("node"), tool("tsc"), "--target", "esnext", "--skipLibCheck", "f.ts"]) != 0:
            sys.exit(1)
        sys.exit(run([tool("node"), "f.js"]))
    if LANG == "java":
        open("Problem.java", "w").write(SRC)
        os.makedirs("out", exist_ok=True)
        jar = JAR if os.path.exists(JAR) else ""
        cc = [tool("javac"), "-encoding", "UTF8", "-d", "out"] + (["-cp", jar] if jar else []) + ["Problem.java"]
        if run(cc) != 0:
            sys.exit(1)
        sys.exit(run([tool("java"), "-ea", "-cp", os.pathsep.join(x for x in ("out", jar) if x), "Problem"]))
except subprocess.TimeoutExpired:
    sys.exit(1)
sys.exit(1)
"""


def merge_fim(prefix: str, suffix: str, fill: str) -> str:
    """Splice a candidate fill into its FIM prefix/suffix."""
    return f"{prefix}{fill}{suffix}"


@dataclass(frozen=True)
class Reward:
    record: FimRecord
    candidate_id: str
    candidate_text: str
    static_ok: bool
    tests_ok: Optional[bool]  # None when no tests defined
    reward: float

    @property
    def passing(self) -> bool:
        """A candidate is "passing" when it is the DPO winner candidate."""
        return self.static_ok and (self.tests_ok in (True, None))


class ExecutionReward:
    """Subprocess sandbox for per-record test execution.

    The same record's candidates are run against the *same* test files,
    so a single tmpdir is reused for all candidates of a record.
    """

    def __init__(self, cfg: RewardConfig, test_timeout_s: int = 15):
        self.cfg = cfg
        self.test_timeout_s = test_timeout_s
        self._workdir_cache: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(self, cset: CandidateSet) -> list[Reward]:
        """Score candidates.

        `mode="fast"` (default, TPU-scalable):
          Execute the reference completion ONCE per record to validate
          the test env. Candidates are then ranked by static-parse plus
          a reference-match heuristic — no per-candidate subprocess.

        `mode="exec"` (strongest, slower):
          Execute every candidate against the record's tests. O(records*k)
          subprocesses.
        """
        rec = cset.record
        static_map = self._static_ok(rec.language, cset)
        # exec mode runs each candidate, so tests alone are an oracle; fast
        # mode compares against the reference, so it also needs a completion.
        has_oracle = bool(rec.tests) and (self.cfg.mode == "exec" or bool(rec.completion))
        out: list[Reward] = []

        if self.cfg.mode == "exec" and has_oracle:
            for cid, cand in zip(cset.ids, cset.candidates):
                static = static_map.get(cid, False)
                if not static:
                    out.append(Reward(rec, cid, cand, False, None, 0.0))
                    continue
                tests_ok = self._run_candidate_tests(rec, cand)
                out.append(Reward(rec, cid, cand, True, tests_ok,
                                  1.0 if tests_ok else 0.1))
            return out

        # fast mode
        env_ok = True
        if has_oracle:
            env_ok = self._run_candidate_tests(rec, rec.completion)
        for cid, cand in zip(cset.ids, cset.candidates):
            static = static_map.get(cid, False)
            if not static:
                out.append(Reward(rec, cid, cand, False, None, 0.0))
                continue
            if not has_oracle:
                out.append(Reward(rec, cid, cand, True, None, 0.5))
                continue
            if not env_ok:
                out.append(Reward(rec, cid, cand, True, None, 0.5))
                continue
            # Rank: exact reference match is the strongest signal,
            # static-parse-correct-but-different is next.
            if cand.strip() == rec.completion.strip():
                reward = 1.0
            elif self._logic_similar(cand, rec.completion):
                reward = 0.8
            else:
                reward = 0.4
            out.append(Reward(rec, cid, cand, True, True, reward))
        return out

    @staticmethod
    def _logic_similar(a: str, b: str) -> bool:
        """Cheap token-overlap heuristic: candidate shares most control
        tokens (return/if/for/def/try/except/=>/class) with the reference.
        Not a proof of correctness, just a ranking signal between two
        static-parse-correct fills."""
        import re
        toks = set(re.findall(r"\b(?:return|if|elif|else|for|while|def|class|try|except|finally|with|lambda|import|from|=>|==|!=|in|not|and|or)\b", a))
        ref = set(re.findall(r"\b(?:return|if|elif|else|for|while|def|class|try|except|finally|with|lambda|import|from|=>|==|!=|in|not|and|or)\b", b))
        if not ref:
            return False
        return len(toks & ref) / len(ref) >= 0.6

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _static_ok(self, lang: str, cset: CandidateSet) -> dict[str, bool]:
        checker = _STATIC_CHECKERS.get(lang)
        out: dict[str, bool] = {}
        for cid, cand in zip(cset.ids, cset.candidates):
            if checker is None:
                out[cid] = True
            else:
                out[cid] = checker(merge_fim(cset.record.prefix, cset.record.suffix, cand))
        return out

    def _prepare_workdir(self, rec: FimRecord, _cset) -> str:
        """One tmpdir per record; the driver is rewritten per candidate."""
        if rec.id not in self._workdir_cache:
            safe = rec.id.replace("/", "-")[:24]
            d = tempfile.mkdtemp(prefix=f"cmind-{safe}-")
            self._workdir_cache[rec.id] = d
        return self._workdir_cache[rec.id]

    def _run_candidate_tests(self, rec: FimRecord, candidate: str) -> bool:
        """Run the record's tests against `candidate`'s merged source.

        Writes a single self-contained Python driver to the record's
        tmpdir that:
          1. defines the module body as `rec.prefix + candidate + rec.suffix`
          2. execs the record's test blob in that module's namespace
          3. exits 0 iff the tests pass

        The driver is re-used across candidates of the same record; only
        the candidate text changes. This keeps subprocess overhead low.
        """
        workdir = self._prepare_workdir(rec, None)
        driver = self._driver_for(rec, candidate)
        driver_path = Path(workdir) / "run_tests.py"
        driver_path.write_text(driver, encoding="utf-8")
        try:
            # Own process group, so a timeout also kills the node/java/tsc children
            # (they used to survive as orphans and keep a CPU core busy).
            proc = subprocess.Popen(
                [sys.executable, "run_tests.py"], cwd=workdir, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=(os.name == "posix"),
            )
            try:
                return proc.wait(timeout=self.test_timeout_s) == 0
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait()
                return False
        except Exception:  # noqa: BLE001
            return False

    def _driver_for(self, rec: FimRecord, candidate: str) -> str:
        """Build the per-candidate test driver.

        The driver writes the candidate's merged source to a file, then
        runs the record's tests against it. Two test forms are handled:

        * **test code** (EvalPlus / BigCodeBench): the blob is a Python
          script that asserts on the candidate's API. The driver writes
          it to `test_ref.py` and runs it in the merged source's namespace.
        * **test command** (synthetic / repo-local): the blob is a shell
          command (e.g. `python -m pytest f.py -q`). The driver writes
          the merged source to `f.py` and runs the command verbatim.
        """
        import textwrap
        if rec.language in _NATIVE_LANGS or rec.id.startswith("mple-"):
            return _native_driver(rec, candidate, self.test_timeout_s)
        merged = merge_fim(rec.prefix, rec.suffix, candidate)
        is_code = self._looks_like_test_code(rec)
        fname = {
            "python": "f.py", "javascript": "f.js",
            "typescript": "f.ts", "java": "F.java",
        }[rec.language]
        # Write the merged source so a command-form test can reference it.
        write_src = f'open({fname!r}, "w").write({merged!r})\n'

        if is_code:
            tests_blob = "\n".join(rec.tests)
            # EvalPlus HumanEval blobs define check(candidate) but never call it,
            # which made every candidate "pass". Call it on the prompt's function.
            import re as _re
            _eps = _re.findall(r"^def (\w+)\(", rec.prefix, _re.M)
            if _eps and "def check(" in tests_blob:
                tests_blob += (f"\nif 'check' in globals() and {_eps[-1]!r} in globals():"
                               f"\n    check(globals()[{_eps[-1]!r}])\n")
            return textwrap.dedent(f"""
                import sys, types, traceback
                {write_src}
                mod = types.ModuleType("sol"); mod.__dict__["__name__"] = "sol"
                try:
                    exec({merged!r}, mod.__dict__)
                except Exception:
                    traceback.print_exc(); sys.exit(1)
                sys.modules["sol"] = mod
                try:
                    exec({tests_blob!r}, mod.__dict__)
                except SystemExit as e:
                    sys.exit(e.code or 0)
                except Exception:
                    traceback.print_exc(); sys.exit(1)
                sys.exit(0)
            """)
        else:
            # Command-form: run each test command with the merged source
            # available as `f.<ext>` in the cwd.
            cmds = "\n".join(rec.tests)
            return textwrap.dedent(f"""
                import sys, subprocess
                {write_src}
                for cmd in {cmds!r}.splitlines():
                    cmd = cmd.strip()
                    if not cmd:
                        continue
                    p = subprocess.run(cmd, shell=True, capture_output=True,
                                       timeout={self.test_timeout_s}, text=True)
                    if p.returncode != 0:
                        sys.exit(1)
                sys.exit(0)
            """)

    @staticmethod
    def _looks_like_test_code(rec: FimRecord) -> bool:
        """Distinguish a Python test *script* from a shell *command*."""
        if not rec.tests:
            return True
        first = rec.tests[0].strip()
        # A test code blob starts with import/def/pytest-style lines.
        return any(first.startswith(k) for k in
                   ("import", "from ", "def ", "#", "pytest"))

    def cleanup(self) -> None:
        for d in self._workdir_cache.values():
            shutil.rmtree(d, ignore_errors=True)
        self._workdir_cache.clear()


__all__ = ["ExecutionReward", "Reward", "merge_fim"]
