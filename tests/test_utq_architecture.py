# SPDX-License-Identifier: Apache-2.0
"""Permanent zero-exception CI architecture, layering, LOC ceiling, and single-owner AST gates for UTQ."""
from __future__ import annotations

import ast
import collections
import hashlib
import pathlib
import re
import sys
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY_PKG = UTQ_ROOT / "python" / "utq"
UTQ_MLX_KERNELS = UTQ_ROOT / "kernels" / "mlx"
UTQ_TESTS_DIR = UTQ_ROOT / "tests"
UTQ_PYPROJECT = UTQ_ROOT / "pyproject.toml"

PROD_LOC_LIMIT = 600
MLX_SHADER_LOC_LIMIT = 600
NEW_TEST_LOC_LIMIT = 800
INLINE_SHADER_LINE_LIMIT = 40
DUP_AST_WINDOW_STMTS = 12

_PLUGINS = frozenset({"hf", "vllm", "mlx"})
_UPPER_UTQ_ROOTS = frozenset({
    "vision",
    "allocate",
    "hf",
    "vllm",
    "mlx",
    "cli",
    "eval",
    "calibrate",
    "pipeline",
    "embed_head",
    "card",
    "encode",
    "pv_tuning",
    "sequential",
})
_ADAPTERS_FORBIDDEN_UTQ_ROOTS = _UPPER_UTQ_ROOTS | frozenset({"decode", "_cli_util"})

# No plugin cross-imports are permitted (`hf_quantizer` is folded into `hf`).
_ALLOWED_PLUGIN_CROSS_IMPORTS: frozenset[tuple[str, str]] = frozenset()

# Allowed lazy third-party imports inside function bodies of specific _core modules.
_CORE_LAZY_THIRD_PARTY: dict[str, frozenset[str]] = {
    "_core/cuda_binders.py": frozenset({"torch"}),
    "_core/cuda_dequant.py": frozenset({"torch"}),
    "_core/cuda_fp8.py": frozenset({"torch"}),
    "_core/cuda_ops.py": frozenset({"torch"}),
    "_core/shard.py": frozenset({"torch", "numpy", "safetensors"}),
    "_core/hub.py": frozenset({"huggingface_hub"}),
}

_PY39_STDLIB_FALLBACK = frozenset({
    "__future__", "abc", "argparse", "array", "ast", "asyncio", "atexit", "base64", "bisect",
    "builtins", "calendar", "collections", "concurrent", "configparser", "contextlib",
    "copy", "csv", "ctypes", "dataclasses", "datetime", "decimal", "difflib", "enum",
    "errno", "fcntl", "fnmatch", "fractions", "functools", "gc", "getpass", "glob",
    "gzip", "hashlib", "heapq", "hmac", "html", "http", "importlib", "inspect", "io",
    "ipaddress", "itertools", "json", "keyword", "linecache", "locale", "logging",
    "lzma", "math", "mimetypes", "mmap", "multiprocessing", "numbers", "operator",
    "os", "pathlib", "pickle", "pkgutil", "platform", "plistlib", "posix", "posixpath",
    "pprint", "queue", "random", "re", "resource", "runpy", "secrets", "select",
    "selectors", "shlex", "shutil", "signal", "site", "socket", "sqlite3", "ssl", "stat",
    "statistics", "string", "struct", "subprocess", "sys", "sysconfig", "tarfile",
    "tempfile", "textwrap", "threading", "time", "timeit", "tokenize", "traceback",
    "types", "typing", "unicodedata", "unittest", "urllib", "uuid", "warnings",
    "weakref", "xml", "zipfile", "zlib",
})
_STDLIB_ROOTS = frozenset(getattr(sys, "stdlib_module_names", _PY39_STDLIB_FALLBACK)) | {"__future__"}

# Eager non-capturing bounds check in UTQEmbedding.forward (guarded by `if not is_capturing:`).
_ALLOWED_HOT_SYNC_SITES: frozenset[tuple[str, str]] = frozenset({
    ("hf/embedding.py", "UTQEmbedding.forward"),
})

_SHADER_MARKERS = (
    "metal_stdlib",
    "kernel void",
    "[[thread",
    "device const",
    "threadgroup ",
    "simdgroup_",
    "__global__",
)

_PRIV_PATH_RX = re.compile(
    r"(?:/Users/|/home/|/srv/)[A-Za-z0-9._-]+/|"
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b|"
    r"\b[A-Za-z0-9][A-Za-z0-9_-]*\.(?:lan|local)\b",
    re.IGNORECASE,
)
_FORBIDDEN_PRIORITY_RX = re.compile(r"\bP[0-2]-\d+\b")


def _iter_prod_files() -> list[tuple[str, pathlib.Path]]:
    out: list[tuple[str, pathlib.Path]] = []
    for p in sorted(UTQ_PY_PKG.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        out.append((p.relative_to(UTQ_PY_PKG).as_posix(), p))
    return out


def _top_component(rel: str) -> str:
    head = rel.split("/", 1)[0]
    return head[:-3] if head.endswith(".py") else head


def _resolve_import_target(rel: str, node: ast.AST) -> list[tuple[str, int]]:
    """Return list of `(resolved_module_dotted_name, lineno)` for an Import or ImportFrom node."""
    mod_parts = rel[:-3].split("/")
    pkg_parts = ["utq"] + mod_parts[:-1]
    out: list[tuple[str, int]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            out.append((alias.name, node.lineno))
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0:
            if node.module:
                out.append((node.module, node.lineno))
                if node.module == "utq":
                    for alias in node.names:
                        if alias.name != "*":
                            out.append((f"utq.{alias.name}", node.lineno))
        else:
            up = node.level - 1
            base = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
            if node.module:
                resolved = base + node.module.split(".")
                out.append((".".join(resolved), node.lineno))
                if resolved == ["utq"]:
                    for alias in node.names:
                        if alias.name != "*":
                            out.append((f"utq.{alias.name}", node.lineno))
            else:
                for alias in node.names:
                    out.append((".".join(base + [alias.name]), node.lineno))
    return out


def _collect_top_level_and_nested_imports(tree: ast.Module) -> tuple[list[ast.AST], list[ast.AST]]:
    """Separate module-level imports from imports inside function/method bodies."""
    top_level: list[ast.AST] = []
    nested: list[ast.AST] = []

    def visit(node: ast.AST, in_func: bool) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            (nested if in_func else top_level).append(node)
            return
        next_in_func = in_func or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.iter_child_nodes(node):
            visit(child, next_in_func)

    visit(tree, False)
    return top_level, nested


def _is_utq_env_reader(tree: ast.Module) -> bool:
    """True when a module reads os.environ / os.getenv (or imports them) AND references a UTQ_* variable."""
    uses_os_env = False
    has_utq_var = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
            and node.attr in ("environ", "getenv")
        ):
            uses_os_env = True
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module == "os"
            and any(alias.name in ("environ", "getenv") for alias in node.names)
        ):
            uses_os_env = True
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("UTQ_")
            and node.value.isupper()
        ):
            has_utq_var = True
    return uses_os_env and has_utq_var


def _has_path_containment_impl(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_validate_safe_rel_path",
            "validate_safe_rel_path",
            "resolve_contained_path",
            "assert_path_within",
            "is_regular_file_or_symlink",
        }:
            return True
        if isinstance(node, ast.Attribute) and node.attr in (
            "is_symlink",
            "lstat",
            "S_ISLNK",
            "islink",
            "realpath",
        ):
            return True
        if isinstance(node, ast.Name) and node.id in ("S_ISLNK", "islink", "realpath"):
            return True
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module in ("os", "os.path", "posixpath", "stat")
            and any(alias.name in ("lstat", "S_ISLNK", "islink", "realpath") for alias in node.names)
        ):
            return True
    return False


def _has_overlay_impl(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "base_manifest_sha256",
            "complete_base_manifest_sha256",
            "verify_overlay_base_manifest",
            "resolve_overlay_base_dir",
            "list_overlay_base_shards",
            "open_overlay_base",
        }:
            return True
    return False


def _has_model_spec_impl(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "detect_moe_activation",
            "resolve_moe_activation",
            "is_visual_key",
            "_is_visual_key",
            "is_replaced_by_utq",
        }:
            return True
    return False


def _has_cuda_ops_registration(tree: ast.Module, src: str) -> bool:
    if "torch.library.Library" in src:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("register_fake", "impl_abstract"):
            return True
        if isinstance(node, ast.Name) and node.id in ("register_fake", "impl_abstract"):
            return True
    return False


def _has_native_build_impl(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "find_nvcc",
            "ensure_libutq_enc",
            "ensure_libutq_metal_enc",
            "ensure_libutq_cuda_runtime",
            "resolve_cuda_runtime",
            "resolve_metal_runtime",
        }:
            return True
        if isinstance(node, ast.Constant) and node.value == "xcrun":
            return True
    return False


class TestUtqArchitecture(unittest.TestCase):
    def test_production_file_loc_ceiling(self) -> None:
        violations: list[str] = []
        for rel, path in _iter_prod_files():
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            if n_lines > PROD_LOC_LIMIT:
                violations.append(f"{rel}: {n_lines} LOC exceeds hard ceiling {PROD_LOC_LIMIT}")
        self.assertEqual(violations, [], "Production LOC ceiling violations:\n" + "\n".join(violations))

    def test_mlx_shader_loc_ceiling(self) -> None:
        self.assertTrue(UTQ_MLX_KERNELS.is_dir(), f"Missing MLX shader directory {UTQ_MLX_KERNELS}")
        shaders = sorted(UTQ_MLX_KERNELS.glob("*.metal"))
        self.assertGreater(len(shaders), 0, "Expected externalized MLX .metal shaders")
        violations: list[str] = []
        for path in shaders:
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            if n_lines > MLX_SHADER_LOC_LIMIT:
                violations.append(f"kernels/mlx/{path.name}: {n_lines} LOC exceeds hard ceiling {MLX_SHADER_LOC_LIMIT}")
        self.assertEqual(violations, [], "MLX shader LOC ceiling violations:\n" + "\n".join(violations))

    def test_new_test_file_loc_ceiling(self) -> None:
        violations: list[str] = []
        for p in sorted(UTQ_TESTS_DIR.rglob("*.py")):
            n_lines = len(p.read_text(encoding="utf-8").splitlines())
            if n_lines > NEW_TEST_LOC_LIMIT:
                violations.append(f"tests/{p.name}: {n_lines} LOC exceeds cap {NEW_TEST_LOC_LIMIT}")
        self.assertEqual(violations, [], "Test LOC ceiling violations:\n" + "\n".join(violations))

    def test_layer_dag(self) -> None:
        violations: list[str] = []

        for rel, path in _iter_prod_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            top_imports, nested_imports = _collect_top_level_and_nested_imports(tree)
            comp = _top_component(rel)

            # 1. utq/_core/* rules
            if comp == "_core":
                allowed_lazy_3p = _CORE_LAZY_THIRD_PARTY.get(rel, frozenset())
                for node in top_imports:
                    for mod, lno in _resolve_import_target(rel, node):
                        root = mod.split(".", 1)[0]
                        if root == "utq":
                            sub = mod.split(".")[1] if "." in mod else ""
                            if sub == "_native" and rel in ("_core/enc_common.py", "_core/cuda_ops.py"):
                                continue
                            if sub != "_core":
                                violations.append(f"{rel}:{lno} [_core DAG] forbidden import {mod!r}")
                        elif root not in _STDLIB_ROOTS:
                            violations.append(
                                f"{rel}:{lno} [_core top-level 3P] forbidden top-level import {mod!r}"
                            )
                for node in nested_imports:
                    for mod, lno in _resolve_import_target(rel, node):
                        root = mod.split(".", 1)[0]
                        if root == "utq":
                            sub = mod.split(".")[1] if "." in mod else ""
                            if sub == "_native" and rel in ("_core/enc_common.py", "_core/cuda_ops.py"):
                                continue
                            if sub != "_core":
                                violations.append(f"{rel}:{lno} [_core DAG] forbidden import {mod!r}")
                        elif root not in _STDLIB_ROOTS and root not in allowed_lazy_3p:
                            violations.append(
                                f"{rel}:{lno} [_core lazy 3P] disallowed import {mod!r} in {rel}"
                            )

            # 2. Packing and discovery each depend only on stdlib, core and themselves.
            elif comp in ("pack", "discover"):
                for node in top_imports + nested_imports:
                    for mod, lno in _resolve_import_target(rel, node):
                        root = mod.split(".", 1)[0]
                        if root == "utq":
                            sub = mod.split(".")[1] if "." in mod else ""
                            if sub not in ("_core", comp):
                                violations.append(f"{rel}:{lno} [{comp} DAG] forbidden import {mod!r}")
                        elif root not in _STDLIB_ROOTS:
                            violations.append(f"{rel}:{lno} [{comp} stdlib] disallowed import {mod!r}")

            # 3. utq/allocate/* rules: stdlib + utq._core.* + utq.pack + utq.allocate.* only
            elif comp == "allocate":
                for node in top_imports + nested_imports:
                    for mod, lno in _resolve_import_target(rel, node):
                        root = mod.split(".", 1)[0]
                        if root == "utq":
                            sub = mod.split(".")[1] if "." in mod else ""
                            if sub not in ("_core", "pack", "allocate"):
                                violations.append(f"{rel}:{lno} [allocate DAG] forbidden import {mod!r}")
                        elif root not in _STDLIB_ROOTS:
                            violations.append(f"{rel}:{lno} [allocate stdlib] disallowed import {mod!r}")

            # 4. adapters/* must not import upper layers, decode, or _cli_util
            elif comp == "adapters":
                for node in top_imports + nested_imports:
                    for mod, lno in _resolve_import_target(rel, node):
                        parts = mod.split(".")
                        if parts[0] == "utq" and len(parts) >= 2 and parts[1] in _ADAPTERS_FORBIDDEN_UTQ_ROOTS:
                            violations.append(
                                f"{rel}:{lno} [adapters DAG] forbidden import {mod!r}"
                            )

            # 5. encode/math_ops.py must not import upper layers
            elif rel == "encode/math_ops.py":
                for node in top_imports + nested_imports:
                    for mod, lno in _resolve_import_target(rel, node):
                        parts = mod.split(".")
                        if parts[0] == "utq" and len(parts) >= 2 and parts[1] in _UPPER_UTQ_ROOTS and parts[1] != "encode":
                            violations.append(
                                f"{rel}:{lno} [math_ops DAG] forbidden upper-layer import {mod!r}"
                            )

            # 6. Plugins never cross-import each other (except allowed permanent DAG edges)
            elif comp in _PLUGINS:
                for node in top_imports + nested_imports:
                    for mod, lno in _resolve_import_target(rel, node):
                        parts = mod.split(".")
                        if parts[0] == "utq" and len(parts) >= 2:
                            target = parts[1]
                            if target in _PLUGINS and target != comp:
                                if (comp, target) in _ALLOWED_PLUGIN_CROSS_IMPORTS:
                                    continue
                                violations.append(
                                    f"{rel}:{lno} [plugin isolation] {comp} must not import {target}"
                                )

        self.assertEqual(violations, [], "Layer DAG violations:\n" + "\n".join(violations))

    def _assert_single_owner(
        self,
        lock_name: str,
        actual_hits: set[str],
        canonical_owners: set[str],
    ) -> None:
        unexpected = sorted(actual_hits - canonical_owners)
        self.assertEqual(
            unexpected,
            [],
            f"[{lock_name}] unauthorized owner(s): {unexpected} (owner={sorted(canonical_owners)})",
        )

    def test_single_owner_ast_locks(self) -> None:
        env_hits: set[str] = set()
        path_hits: set[str] = set()
        overlay_hits: set[str] = set()
        spec_hits: set[str] = set()
        cuda_ops_hits: set[str] = set()
        native_build_hits: set[str] = set()

        for rel, path in _iter_prod_files():
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            if _is_utq_env_reader(tree):
                env_hits.add(rel)
            if _has_path_containment_impl(tree):
                path_hits.add(rel)
            if _has_overlay_impl(tree):
                overlay_hits.add(rel)
            if _has_model_spec_impl(tree):
                spec_hits.add(rel)
            if _has_cuda_ops_registration(tree, src):
                cuda_ops_hits.add(rel)
            if _has_native_build_impl(tree):
                native_build_hits.add(rel)

        self._assert_single_owner("env", env_hits, {"_core/env.py"})
        self._assert_single_owner("paths", path_hits, {"_core/paths.py"})
        self._assert_single_owner("overlay", overlay_hits, {"_core/overlay.py"})
        self._assert_single_owner("model_specs", spec_hits, {"_core/model_specs.py"})
        self._assert_single_owner("cuda_ops", cuda_ops_hits, {"_core/cuda_ops.py"})
        self._assert_single_owner("native_build", native_build_hits, {"_native.py", "_core/enc_common.py"})

    def test_monkeypatch_quarantine(self) -> None:
        violations: list[str] = []
        for rel, path in _iter_prod_files():
            if _top_component(rel) in _PLUGINS:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr":
                    violations.append(f"{rel}:{node.lineno} setattr outside plugin module")
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if (
                            isinstance(tgt, ast.Subscript)
                            and isinstance(tgt.value, ast.Attribute)
                            and isinstance(tgt.value.value, ast.Name)
                            and tgt.value.value.id == "sys"
                            and tgt.value.attr == "modules"
                        ):
                            violations.append(f"{rel}:{node.lineno} sys.modules mutation outside plugin module")
        self.assertEqual(violations, [], "Monkeypatch quarantine violations:\n" + "\n".join(violations))

    def test_hot_path_sync_ban(self) -> None:
        violations: list[str] = []

        def _visit(rel: str, node: ast.AST, cls_stack: tuple[str, ...]) -> None:
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    _visit(rel, child, cls_stack + (node.name,))
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = ".".join(cls_stack + (node.name,))
                is_hot = node.name in ("forward", "apply") or (
                    node.name.startswith("_utq_")
                    and any(tok in node.name for tok in ("cuda", "forward", "embed", "moe"))
                )
                if is_hot:
                    if (rel, qual) not in _ALLOWED_HOT_SYNC_SITES:
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                                if sub.func.attr in ("item", "cpu", "synchronize"):
                                    violations.append(
                                        f"{rel}:{sub.lineno} forbidden hot-path sync .{sub.func.attr}() in {qual}"
                                    )
                    return
                for child in node.body:
                    _visit(rel, child, cls_stack)
                return
            for child in ast.iter_child_nodes(node):
                _visit(rel, child, cls_stack)

        for rel, path in _iter_prod_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            _visit(rel, tree, ())
        self.assertEqual(violations, [], "Hot-path sync ban violations:\n" + "\n".join(violations))

    def test_inline_shader_ban(self) -> None:
        hits: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for rel, path in _iter_prod_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    val = node.value
                    n_lines = val.count("\n") + 1
                    if n_lines > INLINE_SHADER_LINE_LIMIT and any(m in val for m in _SHADER_MARKERS):
                        hits[rel].append((node.lineno, n_lines))

        self.assertEqual(
            dict(hits),
            {},
            f"Unauthorized inline shader (> {INLINE_SHADER_LINE_LIMIT} L): {dict(hits)}",
        )

    def test_duplicate_ast_hash_guard(self) -> None:
        seen: dict[str, list[tuple[str, int, int]]] = collections.defaultdict(list)
        for rel, path in _iter_prod_files():
            src = path.read_text(encoding="utf-8")
            lines = src.splitlines()
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                for attr in ("body", "orelse", "finalbody"):
                    stmts = getattr(node, attr, None)
                    if not isinstance(stmts, list) or len(stmts) < DUP_AST_WINDOW_STMTS:
                        continue
                    if (
                        stmts
                        and isinstance(stmts[0], ast.Expr)
                        and isinstance(stmts[0].value, ast.Constant)
                        and isinstance(stmts[0].value.value, str)
                    ):
                        stmts = stmts[1:]
                    if len(stmts) < DUP_AST_WINDOW_STMTS:
                        continue
                    for idx in range(len(stmts) - DUP_AST_WINDOW_STMTS + 1):
                        win = stmts[idx : idx + DUP_AST_WINDOW_STMTS]
                        l0 = win[0].lineno
                        l1 = getattr(win[-1], "end_lineno", win[-1].lineno)
                        if any(
                            "utq-arch:allow-dup" in lines[ln - 1]
                            for ln in range(max(1, l0 - 1), min(len(lines), l1) + 1)
                        ):
                            continue
                        dump = "\n".join(ast.dump(s, annotate_fields=True, include_attributes=False) for s in win)
                        sig = hashlib.sha256(dump.encode("utf-8")).hexdigest()[:16]
                        seen[sig].append((rel, l0, l1))

        dup_groups: dict[tuple[str, ...], list[tuple[str, int, int]]] = {}
        for occs in seen.values():
            if len(occs) < 2:
                continue
            key = tuple(sorted({o[0] for o in occs}))
            dup_groups.setdefault(key, []).extend(occs)

        self.assertEqual(
            {k: v[:4] for k, v in dup_groups.items()},
            {},
            f"Duplicate AST blocks (>= {DUP_AST_WINDOW_STMTS} stmts) detected: "
            f"{ {k: v[:4] for k, v in dup_groups.items()} }",
        )

    def test_pyproject_registers_all_subpackages(self) -> None:
        text = UTQ_PYPROJECT.read_text(encoding="utf-8")
        pkg_dirs: list[str] = []
        for init_py in sorted(UTQ_PY_PKG.rglob("__init__.py")):
            if "__pycache__" in init_py.parts:
                continue
            rel_dir = init_py.parent.relative_to(UTQ_PY_PKG)
            dotted = "utq" if str(rel_dir) == "." else "utq." + ".".join(rel_dir.parts)
            pkg_dirs.append(dotted)

        m_pkgs = re.search(r"packages\s*=\s*\[(.*?)\]", text, re.DOTALL)
        self.assertIsNotNone(m_pkgs, "pyproject.toml missing [tool.setuptools] packages = [...]")
        assert m_pkgs is not None
        declared_pkgs = set(re.findall(r'"([^"]+)"', m_pkgs.group(1)))

        m_pdir = re.search(r"\[tool\.setuptools\.package-dir\](.*?)(?:\n\[|\Z)", text, re.DOTALL)
        self.assertIsNotNone(m_pdir, "pyproject.toml missing [tool.setuptools.package-dir]")
        assert m_pdir is not None
        pdir_block = m_pdir.group(1)

        missing: list[str] = []
        for dotted in pkg_dirs:
            if dotted not in declared_pkgs:
                missing.append(f"{dotted} missing from [tool.setuptools] packages")
            rel_path = "python/" + dotted.replace(".", "/")
            if f'"{rel_path}"' not in pdir_block:
                missing.append(f"{dotted} -> {rel_path!r} missing from [tool.setuptools.package-dir]")
        self.assertEqual(missing, [], "pyproject.toml package registration gaps:\n" + "\n".join(missing))

    def test_ast_bypass_detectors_catch_indirect_imports_and_symlinks(self) -> None:
        # 1. Single-part `from utq import decode/hf/pipeline` expands to utq.<subpkg>
        t_imp = ast.parse("from utq import decode, hf, pipeline\n")
        resolved = [m for m, _ in _resolve_import_target("adapters/hf_generic.py", t_imp.body[0])]
        for expected in ("utq.decode", "utq.hf", "utq.pipeline"):
            self.assertIn(expected, resolved)

        # 2. `from os import environ` / `from os import getenv as g` + UTQ_* triggers env lock
        self.assertTrue(_is_utq_env_reader(ast.parse("from os import environ as E\nx = E.get('UTQ_TEST')\n")))
        self.assertTrue(_is_utq_env_reader(ast.parse("from os import getenv\nx = getenv('UTQ_TEST')\n")))
        self.assertFalse(_is_utq_env_reader(ast.parse("from os import environ\nx = environ.get('HOME')\n")))

        # 3. `os.path.islink`, `os.path.realpath`, `from os.path import realpath` trigger paths lock
        for snippet in (
            "import os\nos.path.islink('a')\n",
            "import os\nos.path.realpath('a')\n",
            "from os.path import islink as il\nil('a')\n",
            "from os.path import realpath as rp\nrp('a')\n",
        ):
            self.assertTrue(_has_path_containment_impl(ast.parse(snippet)), f"Expected path lock hit on: {snippet!r}")

    def test_public_hygiene_zero_private_literals(self) -> None:
        violations: list[str] = []
        skip_parts = {
            "__pycache__",
            "dist",
            "build",
            "_libs",
            ".git",
            ".venv",
            "venv",
            ".ruff_cache",
            ".mypy_cache",
            ".pytest_cache",
            ".tox",
            ".nox",
            ".eggs",
            "node_modules",
        }
        for p in sorted(UTQ_ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(UTQ_ROOT).parts
            if any(part in skip_parts or part.endswith(".egg-info") for part in rel_parts):
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = p.relative_to(UTQ_ROOT).as_posix()
            if rel in ("scripts/lint.sh", "tests/test_utq_architecture.py"):
                continue
            for lno, line in enumerate(text.splitlines(), 1):
                if "utq-lint:allow" in line:
                    continue
                m = _PRIV_PATH_RX.search(line)
                if m:
                    violations.append(f"{rel}:{lno}: private path/IP/mDNS literal {m.group(0)!r}")
                m_pri = _FORBIDDEN_PRIORITY_RX.search(line)
                if m_pri:
                    violations.append(f"{rel}:{lno}: forbidden priority label {m_pri.group(0)!r}")
        self.assertEqual(violations, [], "Public hygiene violations:\n" + "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
