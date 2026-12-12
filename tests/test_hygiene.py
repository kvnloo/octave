"""Repo-wide leak audit: octave must stay domain-agnostic and free of private material.

Patterns are assembled from fragments so this file does not match its own rules.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = "".join

PATTERNS = {
    "absolute home path": J(["/Us", "ers/", "|/ho", "me/[a-z]"]),
    "email address": r"[\w.+-]+@[\w-]+\.[a-z]{2,}",
    "token or key": J([r"gh[pousr]", r"_[A-Za-z0-9]{10,}|s", r"k-[A-Za-z0-9]{16,}|AK", r"IA[0-9A-Z]{12,}|xo", r"x[bap]-|",
                       "-----BE", "GIN [A-Z ]*PRIV", "ATE"]),
    "private network": J([r"tail", r"scale|\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b|\.ts\.net"]),
    "private host": J([r"\b(bo", r"at|gro", r"ot)\b"]),
    "competition domain": J([r"cover", r"ing[ _-]design|\bC\(\s*v\s*,\s*k\s*,\s*t\s*\)|live_", r"cr\b|submit_", r"queue|leader",
                             r"board|sci-", r"fi\b|sci", r"fi|cairn[ _-]comm", r"ons"]),
    "private people": J([r"(?i:harsh", r"a)|\bJo", r"hn\b"]),
    "private project names": J([r"cairn", r"-eng|engr", r"am\b|volt", r"ron\b|cyb", r"er\b|vas", r"ko\b|\bk", r"vn"]),
    "private program": J([r"\bP", r"LE\b"]),
}


def tracked_files():
    for p in ROOT.rglob("*"):
        parts = set(p.relative_to(ROOT).parts)
        if p.is_file() and not parts & {".git", "__pycache__", ".pytest_cache", "node_modules"} and p.suffix != ".pyc":
            yield p


class HygieneTests(unittest.TestCase):
    def test_no_private_or_domain_material(self):
        compiled = {k: re.compile(v, re.IGNORECASE if k not in ("private people", "private program") else 0)
                    for k, v in PATTERNS.items()}
        hits = []
        for f in tracked_files():
            if f.name == "LICENSE":
                continue
            try:
                text = f.read_text()
            except UnicodeDecodeError:
                continue
            for n, line in enumerate(text.splitlines(), 1):
                for name, rx in compiled.items():
                    if rx.search(line):
                        hits.append(f"{f.relative_to(ROOT)}:{n}: {name}")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_stdlib_only(self):
        import ast
        import sys
        allowed = set(sys.stdlib_module_names) | {"octave"}
        bad = []
        for f in (ROOT / "octave").glob("*.py"):
            for node in ast.walk(ast.parse(f.read_text())):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods = [node.module.split(".")[0]]
                bad += [f"{f.name}: {m}" for m in mods if m not in allowed]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
