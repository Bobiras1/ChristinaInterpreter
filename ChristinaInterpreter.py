# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
Christina Language - Tiny, Friendly, AI-flavored Interpreter (in Python)

Design goals
- Flexible and easy: syntax is Python-like with a few sugar keywords.
- Minimal parser: transpile Christina -> Python safely, then execute.
- Small builtin 'ai' helper with sentiment, keywords, and similarity.
- Single-file, no third-party installs required.

Quick start
-----------
# You can now run a .chris file directly as the first argument:
$ python christina_interpreter.py hello.chris
# or specify the run subcommand:
$ python christina_interpreter.py run examples/hello.chris
$ python christina_interpreter.py repl
$ python christina_interpreter.py write_examples  # writes example .chris files

Language overview (Christina)
-----------------------------
Comments:               # this is a comment
Print:                  say "Hello"
Variables:              let x = 42
If/elif/else:           if x > 10: ... elif x == 10: ... else: ... end
While:                  while x > 0: ... end
For-in:                 for i in range(3): ... end
Functions:              func greet(name): say "Hi " + name; end
Return:                 return value
Blocks:                 Close any block with a single 'end' line.
Expressions:            Use Python-style expressions (math, lists, dicts, calls, etc.)
AI helpers:             ai.sentiment(text) -> {label, score}
                        ai.extract_keywords(text, k=5) -> ["keyword", ...]
                        ai.similarity(a, b) -> cosine similarity (0..1)

Examples are written by write_examples or see the bottom of this file.
"""
from __future__ import annotations
import sys
import math
import re
import os
import traceback
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

# --------------------------
# Christina -> Python transpiler
# --------------------------

BLOCK_HEADERS = (
    ('if ', 'if '),
    ('elif ', 'elif '),
    ('else:', 'else:'),
    ('while ', 'while '),
    ('for ', 'for '),
    ('func ', 'def '),
)

@dataclass
class TranspileResult:
    code: str
    indent_stack: List[str]

class ChristinaTranspiler:
    def __init__(self):
        self.indent = 0
        self.python_lines: List[str] = []
        self.stack: List[str] = []  # track opened block types for validation

    def _emit(self, line: str):
        self.python_lines.append(('    ' * self.indent) + line)

    def _close_block(self):
        if not self.stack:
            raise SyntaxError("Unexpected 'end' with no open block")
        self.stack.pop()
        if self.indent == 0:
            raise SyntaxError("Internal indent underflow")
        self.indent -= 1

    def _translate_line(self, raw: str) -> None:
        line = raw.rstrip()
        if not line or line.lstrip().startswith('#'):
            # keep comments and blank lines for nicer tracebacks
            self._emit('# ' + line if line else '')
            return

        # Trim leading spaces (we control indentation explicitly via 'end')
        line = line.lstrip()

        # Standalone 'end' closes one block
        if line == 'end':
            self._close_block()
            return

        # say -> print(...)
        if line.startswith('say '):
            expr = line[4:].strip()
            self._emit(f"print({expr})")
            return

        # let x = expr -> x = expr
        if line.startswith('let '):
            after = line[4:]
            self._emit(after)
            return

        # func name(args):  (header opens a block)
        if line.startswith('func '):
            header = 'def ' + line[5:].strip()
            if not header.endswith(':'):
                if header.endswith(')'):
                    header += ':'
                else:
                    raise SyntaxError("Function header must look like: func name(args):")
            self._emit(header)
            self.stack.append('block')
            self.indent += 1
            return

        # if/elif/else/while/for headers (open blocks). Ensure trailing ':'
        for prefix, py_prefix in BLOCK_HEADERS:
            if line.startswith(prefix) and prefix != 'func ':
                header = py_prefix + line[len(prefix):]
                if not header.endswith(':'):
                    header += ':'
                self._emit(header)
                self.stack.append('block')
                self.indent += 1
                return

        # Otherwise, pass the line straight through (Python-style statement)
        self._emit(line)

    def transpile(self, source: str) -> TranspileResult:
        self.indent = 0
        self.python_lines = []
        self.stack = []
        for raw in source.splitlines():
            self._translate_line(raw)
        if self.stack:
            raise SyntaxError("Missing 'end' to close one or more blocks")
        return TranspileResult('\n'.join(self.python_lines), self.stack)

# --------------------------
# Tiny AI helper (no external deps)
# --------------------------

class ChristinaAI:
    _POS = set(
        "love loved likes like awesome great good fantastic amazing wonderful happy joy "
        "excellent superb nice cool win wins winning bright delightful inspiring calm"
    .split())
    _NEG = set(
        "hate hated hates bad awful horrible terrible worse worst sad angry upset "
        "broken fail fails failing fear scary traffic noisy boring dull dark"
    .split())
    _STOP = set(
        "a an the i you we they he she it of in on for to with and or but at by from up "
        "about into over after before under again further then once here there when where "
        "why how all any both each few more most other some such no nor not only own same "
        "so than too very can will just don don't should now is are was were be been being"
    .split())

    def tokenize(self, text: str) -> List[str]:
        words = re.findall(r"[A-Za-z']+", text.lower())
        return [w for w in words if w]

    def bow(self, text: str) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for w in self.tokenize(text):
            if w in self._STOP:
                continue
            counts[w] = counts.get(w, 0) + 1
        return counts

    def extract_keywords(self, text: str, k: int = 5) -> List[str]:
        bag = self.bow(text)
        return [w for w, _ in sorted(bag.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def _sentiment_score(self, text: str) -> float:
        words = set(self.tokenize(text))
        pos = len(words & self._POS)
        neg = len(words & self._NEG)
        if pos == 0 and neg == 0:
            return 0.0
        return (pos - neg) / max(1, (pos + neg))

    def sentiment(self, text: str) -> Dict[str, Any]:
        score = self._sentiment_score(text)
        label = 'neutral'
        if score > 0.15:
            label = 'positive'
        elif score < -0.15:
            label = 'negative'
        return {'label': label, 'score': round(score, 3)}

    def similarity(self, a: str, b: str) -> float:
        A, B = self.bow(a), self.bow(b)
        keys = sorted(set(A) | set(B))
        va = [A.get(k, 0.0) for k in keys]
        vb = [B.get(k, 0.0) for k in keys]
        def dot(x, y): return sum(xi*yi for xi, yi in zip(x, y))
        def norm(x): return math.sqrt(dot(x, x)) or 1.0
        return round(dot(va, vb) / (norm(va) * norm(vb)), 3)

# --------------------------
# Runtime: safe environment and executor
# --------------------------

def make_safe_env() -> Dict[str, Any]:
    # Minimal safe builtins
    SAFE_BUILTINS = {
        'print': print,
        'len': len,
        'range': range,
        'sum': sum,
        'min': min,
        'max': max,
        'abs': abs,
        'round': round,
        'enumerate': enumerate,
        'list': list,
        'dict': dict,
        'set': set,
        'sorted': sorted,
        'math': math,
        'input': input,
    }
    env: Dict[str, Any] = {
        '__builtins__': SAFE_BUILTINS,
        'ai': ChristinaAI(),
    }
    return env


def run_christina(source: str, filename: str = '<string>'):
    transpiler = ChristinaTranspiler()
    py = transpiler.transpile(source)
    py_code = py.code
    env = make_safe_env()
    try:
        compiled = compile(py_code, filename, 'exec')
        exec(compiled, env, env)
    except Exception:
        print('\n- Christina runtime error -')
        print(f'File {filename}')
        print('Original Christina code (for reference):\n')
        numbered = ['%4d | %s' % (i+1, line) for i, line in enumerate(source.splitlines())]
        print('\n'.join(numbered))
        print('\nGenerated Python (debug):\n')
        numbered_py = ['%4d | %s' % (i+1, line) for i, line in enumerate(py_code.splitlines())]
        print('\n'.join(numbered_py))
        print('\nPython traceback:')
        traceback.print_exc()
        return 1
    return 0

# --------------------------
# CLI / REPL / Examples
# --------------------------

EXAMPLES: Dict[str, str] = {
    'hello.chris': (
        """
        # Hello, Christina!
        say "Hello, Christina!"
        """
    ),
    'variables.chris': (
        """
        # Variables and expressions
        let name = "Christina"
        let n = 3 * (2 + 4)
        say "Hi, " + name
        say "n = " + str(n)
        """
    ),
    'control.chris': (
        """
        # Control flow
        let total = 0
        for i in range(5):
            let total = total + i
            say i
        end
        say "sum(0..4) = " + str(total)

        let x = 7
        if x > 5:
            say "x is big"
        elif x == 5:
            say "x is five"
        else:
            say "x is small"
        end
        """
    ),
    'functions.chris': (
        """
        # Functions
        func greet(name):
            say "Hello, " + name
        end

        func fib(n):
            if n < 2:
                return n
            end
            return fib(n-1) + fib(n-2)
        end

        greet("Ada")
        say fib(8)
        """
    ),
    'ai_basics.chris': (
        """
        # Tiny AI helpers
        let t = "I love sunny days but hate traffic"
        say ai.sentiment(t)
        say ai.extract_keywords(t, 4)
        say ai.similarity("cats are great pets", "I like cats")
        """
    ),
    'mini_chat.chris': (
        """
        # A super tiny rule-based chatter
        func bot(utterance):
            let s = ai.sentiment(utterance)
            if s['label'] == 'positive':
                return "Yay! That sounds great."
            elif s['label'] == 'negative':
                return "Sorry to hear that. I'm here for you."
            else:
                return "Tell me more."
            end
        end

        for i in range(3):
            let user = input("you> ")
            say "bot> " + bot(user)
        end
        """
    ),
}


def write_examples(dir_path: str = 'examples'):
    os.makedirs(dir_path, exist_ok=True)
    for name, src in EXAMPLES.items():
        with open(f"{dir_path}/{name}", 'w', encoding='utf-8') as f:
            f.write(src + "\n")
    print(f"Wrote {len(EXAMPLES)} example programs to '{dir_path}/'.")


def repl():
    """Enhanced REPL:
    - Enter Christina code directly (close blocks with 'end').
    - Type a filesystem path ending with .chris to load/run that file.
    - Use commands:
        run <path>    -> run a .chris file
        :load <path>  -> load a .chris file into the REPL buffer
        :help         -> show short help
        exit          -> quit
    """
    print("Christina REPL - type 'exit' to quit. Close blocks with 'end'. Type ':help' for commands.")
    buf: List[str] = []
    open_blocks = 0
    while True:
        prompt = '... ' if open_blocks > 0 else 'christina> '
        try:
            line = input(prompt)
        except EOFError:
            print()
            break
        stripped = line.strip()
        if not stripped:
            continue
        # REPL commands
        if stripped == 'exit':
            break
        if stripped == ':help':
            print("Commands: run <file.chris>, :load <file.chris>, <file.chris> (run directly), exit")
            continue
        if stripped.startswith('run '):
            path = stripped[4:].strip()
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    src = f.read()
                run_christina(src, filename=path)
            else:
                print(f"File not found: {path}")
            continue
        if stripped.startswith(':load '):
            path = stripped[6:].strip()
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    src = f.read()
                buf = src.splitlines()
                open_blocks = 0
                print(f"Loaded {path} into REPL buffer (executing)...")
                run_christina('\n'.join(buf), filename=path)
                buf = []
            else:
                print(f"File not found: {path}")
            continue
        # If user typed a filename like 'hello.chris', run it if it exists
        if stripped.endswith('.chris') and os.path.exists(stripped):
            with open(stripped, 'r', encoding='utf-8') as f:
                src = f.read()
            run_christina(src, filename=stripped)
            continue

        # block handling
        if stripped == 'end':
            buf.append('end')
            open_blocks = max(0, open_blocks - 1)
        else:
            # naive block opener detection
            if re.match(r"^(if |elif |else:|while |for |func ).*", stripped):
                open_blocks += 1
            buf.append(line)
        # When no open blocks, attempt to run the buffer
        if open_blocks == 0 and buf:
            code = '\n'.join(buf)
            run_christina(code, filename='<repl>')
            buf.clear()


def main(argv: List[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        print("\nUsage:\n  python christina_interpreter.py repl\n  python christina_interpreter.py run <file.chris>\n  python christina_interpreter.py write_examples [dir]\n")
        return 0
    # Allow either: direct filename as first arg, or commands 'run', 'repl', 'write_examples'
    arg1 = argv[1]
    if arg1.endswith('.chris'):
        path = arg1
        if not os.path.exists(path):
            # also try examples/<name> for convenience
            alt = os.path.join('examples', os.path.basename(path))
            if os.path.exists(alt):
                path = alt
            else:
                print(f"File not found: {arg1}")
                print("Tip: run 'python christina_interpreter.py write_examples' to generate sample programs.")
                return 2
        with open(path, 'r', encoding='utf-8') as f:
            src = f.read()
        return run_christina(src, filename=path)

    cmd = arg1
    if cmd == 'repl':
        repl()
        return 0
    if cmd == 'write_examples':
        target = argv[2] if len(argv) > 2 else 'examples'
        write_examples(target)
        return 0
    if cmd == 'run':
        if len(argv) < 3:
            print("Please provide a .chris source file.")
            return 2
        path = argv[2]
        if not os.path.exists(path):
            print(f"File not found: {path}")
            return 2
        with open(path, 'r', encoding='utf-8') as f:
            src = f.read()
        return run_christina(src, filename=path)
    print(f"Unknown command: {cmd}")
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
