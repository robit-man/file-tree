#!/usr/bin/env python3
"""
Codebase → JSON exporter for the Code Canopy visualizer.

Usage (from repo root, where index.html lives):
    python codebase_to_json.py
    python codebase_to_json.py --root . --output codebase.json

What it does:
 1. Creates/uses a local virtualenv at ./.cbvenv
 2. Re-executes itself inside that venv
 3. Auto-installs chardet + pygments into .cbvenv
 4. Walks the codebase (skipping .git, node_modules, .cbvenv, etc.)
 5. Emits a comprehensive codebase.json with:
      - Directory tree
      - Files (size, extension, optional content)
      - Per-file anatomy (functions, classes, variables, imports, complexity)
      - Aggregated metrics per directory/file

The JSON schema is designed to be "entirely consumable" by visualizers:
  - Directories: type="dir", children[], metrics{}
  - Files: type="file", content (optional), anatomy{}, metrics{}
"""

import os
import sys
import json
import re
import ast
import argparse
import subprocess
import venv
from pathlib import Path

# ---------------------------------------------------------------------------
# Virtualenv bootstrap
# ---------------------------------------------------------------------------

VENV_NAME = ".cbvenv"
VENV_DIR = Path(__file__).resolve().parent / VENV_NAME
VENV_SENTINEL_ENV = "CBVENV_ACTIVE"

# Minimal deps: encoding detection + language guessing
REQUIRED_PACKAGES = [
    "chardet>=5.0",
    "pygments>=2.10",
]


def ensure_venv():
    """Create .cbvenv and re-exec this script inside it if needed."""
    if os.environ.get(VENV_SENTINEL_ENV) == "1":
        # Already inside the venv
        return

    if not VENV_DIR.exists():
        print(f"[cbv] Creating virtualenv at {VENV_DIR}", file=sys.stderr)
        venv.create(VENV_DIR, with_pip=True)

    if os.name == "nt":
        python_bin = VENV_DIR / "Scripts" / "python.exe"
    else:
        python_bin = VENV_DIR / "bin" / "python"

    if not python_bin.exists():
        raise RuntimeError(f"Could not find python in venv at {python_bin}")

    # Re-exec this script inside the venv with a sentinel
    env = os.environ.copy()
    env[VENV_SENTINEL_ENV] = "1"
    cmd = [str(python_bin), str(Path(__file__).resolve())] + sys.argv[1:]
    print(f"[cbv] Re-executing inside {VENV_NAME}: {' '.join(cmd)}", file=sys.stderr)
    os.execve(str(python_bin), cmd, env)


ensure_venv()  # may not return on first run


def ensure_deps():
    """Install required packages into the venv if missing."""
    import importlib

    missing_specs = []
    for spec in REQUIRED_PACKAGES:
        pkg_name = spec.split("==")[0].split(">=")[0]
        try:
            importlib.import_module(pkg_name)
        except ImportError:
            missing_specs.append(spec)

    if missing_specs:
        print(
            "[cbv] Installing dependencies into .cbvenv:",
            ", ".join(missing_specs),
            file=sys.stderr,
        )
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", *missing_specs],
        )


ensure_deps()

# Now it's safe to import third-party packages
import chardet  # type: ignore
from pygments.lexers import guess_lexer_for_filename  # type: ignore
from pygments.util import ClassNotFound  # type: ignore

# ---------------------------------------------------------------------------
# Configuration / heuristics
# ---------------------------------------------------------------------------

IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".idea",
    ".vscode",
    "__pycache__",
    ".pytest_cache",
    VENV_NAME,
}

BINARY_EXTENSIONS = {
    "png", "jpg", "jpeg", "gif", "svg", "ico",
    "mp4", "webm", "mov", "avi", "mp3", "ogg", "wav",
    "woff", "woff2", "ttf", "eot", "pdf", "zip", "gz", "tgz", "bz2",
}

# Maximum bytes of content we embed inline in JSON per file
MAX_CONTENT_BYTES = 2_000_000  # 2 MiB


# ---------------------------------------------------------------------------
# File anatomy extraction
# ---------------------------------------------------------------------------

def guess_language(filename: str, text: str) -> str:
    """Use extension + Pygments heuristics to guess the language name."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext == "py":
        return "python"
    if ext in {"js", "jsx", "ts", "tsx", "mjs", "cjs"}:
        return "javascript"
    if ext in {"html", "htm"}:
        return "html"
    if ext in {"css", "scss", "less"}:
        return "css"
    if ext in {"json"}:
        return "json"
    if ext in {"yml", "yaml"}:
        return "yaml"
    if ext in {"md", "markdown"}:
        return "markdown"

    try:
        lexer = guess_lexer_for_filename(filename, text)
        return lexer.name.lower()
    except ClassNotFound:
        return "text"


def analyze_python(text: str):
    """Return anatomy for a Python file using the stdlib AST."""
    elements = []
    imports = []

    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None

    if tree is not None:
        class Visitor(ast.NodeVisitor):
            def visit_FunctionDef(self, node):
                elements.append({
                    "kind": "function",
                    "name": node.name,
                    "line": node.lineno,
                })
                self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node):
                elements.append({
                    "kind": "function",
                    "name": node.name,
                    "line": node.lineno,
                })
                self.generic_visit(node)

            def visit_ClassDef(self, node):
                elements.append({
                    "kind": "class",
                    "name": node.name,
                    "line": node.lineno,
                })
                self.generic_visit(node)

            def visit_Assign(self, node):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        elements.append({
                            "kind": "variable",
                            "name": t.id,
                            "line": t.lineno,
                        })
                self.generic_visit(node)

            def visit_Import(self, node):
                for alias in node.names:
                    imports.append({
                        "module": alias.name,
                        "name": alias.asname or alias.name,
                        "line": node.lineno,
                        "raw": f"import {alias.name}",
                    })
                self.generic_visit(node)

            def visit_ImportFrom(self, node):
                module = node.module or ""
                for alias in node.names:
                    full = f"{module}.{alias.name}" if module else alias.name
                    imports.append({
                        "module": module or alias.name,
                        "name": alias.name,
                        "line": node.lineno,
                        "raw": f"from {module} import {alias.name}",
                        "full": full,
                    })
                self.generic_visit(node)

        Visitor().visit(tree)

        # Approximate complexity from branching nodes
        complexity_nodes = (
            ast.If, ast.For, ast.While, ast.Try, ast.With,
            ast.BoolOp, ast.IfExp, ast.And, ast.Or
        )
        approx_complexity = sum(
            1 for n in ast.walk(tree) if isinstance(n, complexity_nodes)
        )
    else:
        approx_complexity = 0

    # Fallback heuristic if AST failed
    if not elements and not imports:
        # Very simple regex fallback
        for i, line in enumerate(lines, start=1):
            if re.match(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)", line):
                name = re.findall(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)", line)[0]
                elements.append({"kind": "class", "name": name, "line": i})
            if re.match(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", line):
                name = re.findall(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", line)[0]
                elements.append({"kind": "function", "name": name, "line": i})

    # Summary lists
    funs = [e["name"] for e in elements if e["kind"] == "function"]
    classes = [e["name"] for e in elements if e["kind"] == "class"]
    vars_ = [e["name"] for e in elements if e["kind"] == "variable"]
    import_names = [imp.get("module") or imp.get("name") for imp in imports]

    branch_keywords = len(
        re.findall(r"\b(if|for|while|try|except|with|elif|and|or)\b", text)
    )
    complexity_score = (
        len(classes) * 5
        + len(funs) * 3
        + len(vars_)
        + len(imports) * 2
        + approx_complexity
        + len(lines) / 18.0
    )

    return {
        "language": "python",
        "lineCount": len(lines),
        "elements": elements,
        "imports": imports,
        "summary": {
            "functions": funs,
            "classes": classes,
            "variables": vars_,
            "imports": import_names,
        },
        "complexity": complexity_score,
    }


def analyze_js_like(text: str):
    """Very lightweight JS/TS anatomy via regex heuristics."""
    elements = []
    imports = []
    lines = text.splitlines()

    # Gather per-line for better line numbers
    fn_decl_re = re.compile(r"\bfunction\s+([A-Za-z0-9_$]+)\s*\(")
    arrow_fn_re = re.compile(
        r"\b(const|let|var)\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s+)?\([^)]*\)\s*=>"
    )
    class_re = re.compile(r"\bclass\s+([A-Za-z0-9_$]+)")
    var_re = re.compile(r"\b(const|let|var)\s+([A-Za-z0-9_$]+)\s*=")
    import_re = re.compile(r"\bimport\s+[^'\"`]*['\"`]([^'\"`]+)['\"`]")
    require_re = re.compile(r"\brequire\(\s*['\"`]([^'\"`]+)['\"`]\s*\)")

    for i, line in enumerate(lines, start=1):
        m = fn_decl_re.search(line)
        if m:
            elements.append({"kind": "function", "name": m.group(1), "line": i})
        m = arrow_fn_re.search(line)
        if m:
            elements.append({"kind": "function", "name": m.group(2), "line": i})
        m = class_re.search(line)
        if m:
            elements.append({"kind": "class", "name": m.group(1), "line": i})
        for m in var_re.finditer(line):
            elements.append({"kind": "variable", "name": m.group(2), "line": i})
        for m in import_re.finditer(line):
            imports.append({
                "module": m.group(1),
                "name": m.group(1),
                "line": i,
                "raw": line.strip(),
            })
        for m in require_re.finditer(line):
            imports.append({
                "module": m.group(1),
                "name": m.group(1),
                "line": i,
                "raw": line.strip(),
            })

    # Summary lists
    funs = [e["name"] for e in elements if e["kind"] == "function"]
    classes = [e["name"] for e in elements if e["kind"] == "class"]
    vars_ = [e["name"] for e in elements if e["kind"] == "variable"]
    import_names = [imp["module"] for imp in imports]

    branch_keywords = len(
        re.findall(
            r"\b(if|for|while|switch|case|catch|try|else|&&|\|\|)\b",
            text,
        )
    )
    complexity_score = (
        len(classes) * 5
        + len(funs) * 3
        + len(vars_)
        + len(imports) * 2
        + branch_keywords
        + len(lines) / 15.0
    )

    return {
        "language": "javascript",
        "lineCount": len(lines),
        "elements": elements,
        "imports": imports,
        "summary": {
            "functions": funs,
            "classes": classes,
            "variables": vars_,
            "imports": import_names,
        },
        "complexity": complexity_score,
    }


def analyze_generic(filename: str, text: str):
    """Fallback for any other language; mostly counts & keywords."""
    language = guess_language(filename, text)
    lines = text.splitlines()
    # Very rough "branch" feel
    branch_keywords = len(
        re.findall(
            r"\b(if|for|while|case|switch|try|catch|class|function|def)\b",
            text,
        )
    )
    complexity_score = branch_keywords + len(lines) / 25.0
    return {
        "language": language,
        "lineCount": len(lines),
        "elements": [],
        "imports": [],
        "summary": {
            "functions": [],
            "classes": [],
            "variables": [],
            "imports": [],
        },
        "complexity": complexity_score,
    }


def extract_file_anatomy(filename: str, ext: str, text: str):
    """Dispatch to the appropriate analyzer."""
    ext = ext.lower()
    if ext == "py":
        return analyze_python(text)
    if ext in {"js", "jsx", "ts", "tsx", "mjs", "cjs"}:
        return analyze_js_like(text)
    return analyze_generic(filename, text)


# ---------------------------------------------------------------------------
# Tree building & metrics
# ---------------------------------------------------------------------------

def read_text_with_encoding(path: Path):
    """Read bytes, decode with chardet, return (text or None, size)."""
    try:
        data = path.read_bytes()
    except OSError:
        return None, 0

    size = len(data)
    if size == 0:
        return "", 0

    # If obvious binary extension, don't attempt to decode
    ext = path.suffix.lstrip(".").lower()
    if ext in BINARY_EXTENSIONS:
        return None, size

    detection = chardet.detect(data) or {}
    enc = detection.get("encoding") or "utf-8"
    try:
        text = data.decode(enc, errors="replace")
    except LookupError:
        text = data.decode("utf-8", errors="replace")
    return text, size


def build_file_node(root_dir: Path, file_path: Path, rel_path: Path):
    """Create a JSON-ready dict describing a file node."""
    text, size = read_text_with_encoding(file_path)
    ext = file_path.suffix.lstrip(".").lower()
    rel_str = str(rel_path).replace(os.sep, "/")
    json_path = "./" if rel_str == "." else f"./{rel_str}"

    node = {
        "name": file_path.name,
        "path": json_path,
        "type": "file",
        "extension": ext,
        "language": None,
        "size": size,
        "content": None,  # may be filled
        "anatomy": None,
        "metrics": None,
    }

    if text is None:
        # Binary or unreadable; keep it as a leaf with size only
        node["language"] = "binary"
        node["anatomy"] = {
            "language": "binary",
            "lineCount": 0,
            "elements": [],
            "imports": [],
            "summary": {
                "functions": [],
                "classes": [],
                "variables": [],
                "imports": [],
            },
            "complexity": 1.0,
        }
        node["metrics"] = {
            "lineCount": 0,
            "functions": 0,
            "classes": 0,
            "variables": 0,
            "imports": 0,
            "symbolCount": 0,
            "complexity": 1.0,
        }
        return node

    # Text file: analyze anatomy
    anatomy = extract_file_anatomy(file_path.name, ext, text)
    node["language"] = anatomy.get("language") or "text"
    node["anatomy"] = anatomy

    summary = anatomy.get("summary") or {}
    line_count = int(anatomy.get("lineCount") or 0)
    funs = summary.get("functions") or []
    classes = summary.get("classes") or []
    vars_ = summary.get("variables") or []
    imports = summary.get("imports") or []
    elements = anatomy.get("elements") or []
    complexity = float(anatomy.get("complexity") or 1.0)

    node["metrics"] = {
        "lineCount": line_count,
        "functions": len(funs),
        "classes": len(classes),
        "variables": len(vars_),
        "imports": len(imports),
        "symbolCount": len(elements),
        "complexity": complexity,
    }

    # Embed content only if it's not huge
    if size <= MAX_CONTENT_BYTES:
        node["content"] = text
    else:
        node["content"] = None

    return node


def build_tree(root_dir: Path):
    """
    Walk the directory tree starting at root_dir and build a hierarchical
    structure of {name, path, type, children, ...}.
    """
    def recurse(dir_path: Path, rel_path: Path):
        children = []

        # Partition into dirs/files, sort for deterministic outputs
        dir_entries = []
        file_entries = []
        for entry in dir_path.iterdir():
            # Skip symlinks to avoid loops
            try:
                is_dir = entry.is_dir()
                is_file = entry.is_file()
            except OSError:
                continue

            if is_dir and entry.name in IGNORE_DIRS:
                continue
            if entry.is_symlink():
                continue

            if is_dir:
                dir_entries.append(entry)
            elif is_file:
                file_entries.append(entry)

        dir_entries.sort(key=lambda p: p.name.lower())
        file_entries.sort(key=lambda p: p.name.lower())

        # Directories first, then files
        for entry in dir_entries:
            child_rel = rel_path / entry.name
            child_node = recurse(entry, child_rel)
            if child_node is not None:
                children.append(child_node)

        for entry in file_entries:
            child_rel = rel_path / entry.name
            child_node = build_file_node(root_dir, entry, child_rel)
            if child_node is not None:
                children.append(child_node)

        rel_str = str(rel_path).replace(os.sep, "/")
        json_path = "./" if rel_str == "." else f"./{rel_str}"
        node_name = root_dir.name if rel_path == Path(".") else dir_path.name

        dir_node = {
            "name": node_name,
            "path": json_path,
            "type": "dir",
            "children": children,
            # size + metrics will be filled in later
        }
        return dir_node

    return recurse(root_dir, Path("."))


def compute_metrics(node):
    """
    Recursively compute aggregate metrics for directories and ensure each file
    node has a consistent metrics block.
    Returns the metrics dict for this node.
    """
    if node["type"] == "file":
        metrics = node.get("metrics") or {}
        size = int(node.get("size") or 0)
        symbol_count = int(metrics.get("symbolCount") or 0)
        complexity = float(metrics.get("complexity") or 1.0)
        node["metrics"] = {
            "totalSize": size,
            "fileCount": 1,
            "dirCount": 0,
            "descendantCount": 0,
            "symbolCount": symbol_count,
            "complexity": complexity,
            # Keep per-file fine-grained metrics too:
            "lineCount": metrics.get("lineCount", 0),
            "functions": metrics.get("functions", 0),
            "classes": metrics.get("classes", 0),
            "variables": metrics.get("variables", 0),
            "imports": metrics.get("imports", 0),
        }
        # Ensure "size" key exists
        node["size"] = size
        return node["metrics"]

    # Directory node
    total_size = 0
    file_count = 0
    dir_count = 1  # include this directory
    descendant_count = 0
    symbol_count = 0
    complexity = 0.0

    for child in node.get("children", []):
        child_metrics = compute_metrics(child)
        total_size += child_metrics.get("totalSize", 0)
        file_count += child_metrics.get("fileCount", 0)
        dir_count += child_metrics.get("dirCount", 0)
        # Each child counts as a descendant
        descendant_count += 1 + child_metrics.get("descendantCount", 0)
        symbol_count += child_metrics.get("symbolCount", 0)
        complexity += child_metrics.get("complexity", 0.0)

    node["size"] = total_size
    node["metrics"] = {
        "totalSize": total_size,
        "fileCount": file_count,
        "dirCount": dir_count,
        "descendantCount": descendant_count,
        "symbolCount": symbol_count,
        "complexity": complexity if complexity > 0 else 1.0,
    }
    return node["metrics"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export a codebase tree + anatomy to codebase.json",
    )
    parser.add_argument(
        "--root",
        "-r",
        default=str(Path(__file__).resolve().parent),
        help="Root directory of the codebase (default: directory containing this script)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="codebase.json",
        help="Output JSON file path (default: codebase.json in the root)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON with indentation (default: compact-ish)",
    )

    args = parser.parse_args(argv)
    root_dir = Path(args.root).resolve()
    if not root_dir.is_dir():
        print(f"error: root {root_dir} is not a directory", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = root_dir / out_path

    print(f"[cbv] Root directory : {root_dir}", file=sys.stderr)
    print(f"[cbv] Output JSON    : {out_path}", file=sys.stderr)

    tree = build_tree(root_dir)
    compute_metrics(tree)

    # Ensure parent dir exists
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Dump JSON
    with out_path.open("w", encoding="utf-8") as f:
        if args.pretty:
            json.dump(tree, f, ensure_ascii=False, indent=2)
        else:
            json.dump(tree, f, ensure_ascii=False, separators=(",", ":"))

    print("[cbv] Done.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
