# SPDX-License-Identifier: Apache-2.0
"""Check conversion artifacts and publish an explicit set of verified files."""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import ipaddress
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .._checkpoint import checkpoint_path, repo_id
from .._cli_util import CliUsageError, add_debug_flag
from .._core.paths import (
    _walk_check_no_symlinks, assert_contained_file, read_safetensors_header, unique_object, write_json_atomic,
)
from ..pack import (
    UTQ_RECIPE_SCHEMA, decode_f16_b64, decode_u8_b64, decode_u32_b64, validate_recipe_doc, verify_utq_dir,
)
from ..pack.constants import UTQ_COMPLETE_META_FILES
from .plan_replay import contains_private_text, sanitize_public_value

_RECIPE = "utq_recipe.json"
_IGNORED_LOCAL_STATE = frozenset({"utq_mix_state.json"})
_SCHEMA = "utq.convert_recipe.v1"
_REQUIRED = {"utq_config.json", "model.safetensors.index.json", "utq_plan.json"}
_METADATA = _REQUIRED.union(UTQ_COMPLETE_META_FILES, {"pv_tuning_manifest.json"})
_NOTICE = re.compile(r"(?:LICENSE|NOTICE|MODEL_LICENSE)(?:[._-][\w.-]+)?", re.I)
_REMOTE_URL_RX = re.compile(r"\b(?:https?|s3|hf)://(?![/?#])(?:\[[^\]\s]+\]|[^\s<>\"',;|()\[\]{}])+", re.I)
_CREDENTIAL_URL_RX = re.compile(r"\b[a-z][a-z0-9+.-]*://([^\s<>\"']+)", re.I)
_CREDENTIAL_PARAMS = {
    "access_token", "token", "sig", "signature", "x-amz-credential", "x-amz-signature",
    "x-amz-security-token", "api_key", "apikey", "key", "secret", "password", "passwd",
    "auth", "authorization", "sas", "sv", "se", "sp",
    "x-goog-signature", "x-goog-credential", "private_token", "client_secret", "auth_token", "api-key", "hf_token",
    "jwt", "session", "bearer", "oauth_token", "id_token", "refresh_token",
}
_SECRET_KEYS = {
    "password", "passwd", "api_key", "apikey", "access_token", "auth_token", "hf_token", "private_token",
    "refresh_token", "id_token", "oauth_token", "bearer", "authorization", "secret", "secret_key",
    "private_key", "access_key", "aws_secret_access_key", "client_secret",
}
_EMAIL_RX = re.compile(r"[\w.%+-]{1,64}@[\w.-]+\.[a-zA-Z]{2,}\b")
_BOUND_HINT = " Editing finalized metadata invalidates utq_recipe.json. Clean the source metadata before re-converting."
_TOKENIZER_FILES = {"tokenizer.json", "vocab.json", "tekken.json"}
_ABS_PATH_RX = re.compile(r"(?<![\w.])/[\w.-]+/[\w.-]+")
_PACKED_B64_FILES = {"utq_stats.json", "utq_quant_summary.json", "utq_plan.json", _RECIPE}
_PACKED_B64_DECODERS = {
    "h_err_f16_b64": decode_f16_b64,
    "snr_db_f16_b64": decode_f16_b64,
    "norm2_f16_b64": decode_f16_b64,
    "routing_weight_sq_share_f16_b64": decode_f16_b64,
    "expert_hits_u32_b64": decode_u32_b64,
    "expert_bpw_x2_b64": decode_u8_b64,
    "expert_codebook_id_b64": decode_u8_b64,
}


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CliUsageError(f"Expected UTF-8 text in {path.name}: {exc}") from exc


def _object(root: Path, name: str) -> dict:
    path = assert_contained_file(root, name, "conversion recipe")
    if path is None:
        raise ValueError(f"Missing {name} in checkpoint")
    data = json.loads(_read_text(path), object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {name}")
    return data


def _metadata_hashes(root: Path) -> dict[str, str]:
    hashes = {}
    notices = {p.name for p in root.iterdir() if _NOTICE.fullmatch(p.name)}
    for name in sorted(_METADATA | notices):
        path = assert_contained_file(root, name, "conversion recipe")
        if path is None:
            if name in _REQUIRED:
                raise ValueError(f"Missing {name} in checkpoint")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    return hashes


def check_recipe_destination(root: Path) -> None:
    if (root / _RECIPE).exists() and _object(root, _RECIPE).get("schema") != _SCHEMA:
        raise CliUsageError(f"Refusing to overwrite another recipe in {root}. Choose a different output.")


def _recipe_sha256(recipe: dict) -> str:
    payload = {key: value for key, value in recipe.items() if key != "recipe_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_recipe(root: Path, ctx: dict) -> None:
    """The hashed config binds all shard digests. Keep local paths out of the receipt."""
    check_recipe_destination(root)
    plan = _object(root, "utq_plan.json")
    recipe = {
        "schema": _SCHEMA,
        "provenance": plan.get("provenance"), "source_format": ctx.get("source_format"),
        "calibration": {"route": ctx["route"], "dataset": ctx["dataset_eff"], "max_docs": ctx["max_docs"],
                        "chat_template": ctx["chat_template"], "mix_weights": ctx["mix_weights"]},
    }
    recipe = sanitize_public_value(recipe)
    recipe["metadata_sha256"] = _metadata_hashes(root)
    recipe["recipe_sha256"] = _recipe_sha256(recipe)
    write_json_atomic(root / _RECIPE, recipe)


def check_recipe(root: Path) -> dict:
    recipe = _object(root, _RECIPE)
    if recipe.get("schema_version") == UTQ_RECIPE_SCHEMA:
        from ..index._joint_schema import validate_joint_plan_entry

        rec_sha = recipe.get("recipe_sha256")
        if not isinstance(rec_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", rec_sha):
            raise ValueError("utq_recipe.recipe_sha256 is required for utq.recipe.v1 checkpoints")
        validate_recipe_doc(recipe, allow_local=False, allow_redacted=True)
        validate_joint_plan_entry(recipe.get("joint_plan"), allow_local=False)
        cfg = _object(root, "utq_config.json")
        cfg_rsha = cfg.get("recipe_sha256")
        if cfg_rsha is not None and cfg_rsha != rec_sha:
            raise ValueError(
                f"utq_config.json recipe_sha256 mismatch (config={cfg_rsha!r}, recipe={rec_sha!r})"
            )
        result = verify_utq_dir(root, strict_utq=True, verify_hashes=True)
        if not result.get("ok"):
            raise ValueError(f"Checkpoint verification failed: {result.get('errors')}")
        return cfg
    if recipe.get("schema") != _SCHEMA:
        raise ValueError("Expected a conversion recipe. Use utq mix for index recipes.")
    if recipe.get("recipe_sha256") != _recipe_sha256(recipe):
        raise ValueError(f"Recipe SHA-256 mismatch: {_RECIPE}")
    expected = recipe.get("metadata_sha256")
    actual = _metadata_hashes(root)
    if not isinstance(expected, dict) or expected != actual:
        bad = [k for k in actual if not isinstance(expected, dict) or expected.get(k) != actual[k]]
        raise ValueError(f"Recipe SHA-256 mismatch: {', '.join(bad) or 'metadata file set'}{_BOUND_HINT}")
    if recipe.get("provenance") != _object(root, "utq_plan.json").get("provenance"):
        raise ValueError("Recipe provenance disagrees with utq_plan.json")
    # The verifier checks directory coverage and streams every shard against the bound config.
    result = verify_utq_dir(root, strict_utq=True, verify_hashes=True)
    if not result.get("ok"):
        raise ValueError(f"Checkpoint verification failed: {result.get('errors')}")
    return _object(root, "utq_config.json")


def _cmd_reproduce(args: argparse.Namespace) -> int:
    root = checkpoint_path(args.model)
    config = check_recipe(root)
    rec = _object(root, _RECIPE)
    schema = rec.get("schema") or rec.get("schema_version") or _SCHEMA
    count = len(config["shard_sha256"])
    if args.json:
        print(json.dumps({"ok": True, "shards_checked": count, "scope": "artifact", "schema": schema}))
    else:
        print(f"Verified recipe metadata and {count} shard SHA-256 digests. No re-encoding.")
    return 0


def _has_url_credentials(location: str) -> bool:
    raw_authority = re.split(r"[/?#]", location, maxsplit=1)[0]
    if "@" in raw_authority:
        return True
    decoded = unquote(html.unescape(location))
    authority = re.split(r"[/?#]", decoded, maxsplit=1)[0]
    if "@" in authority:
        return True
    for field in re.split(r"[?&;#]", decoded)[1:]:
        raw_key = field.partition("=")[0].replace("+", " ")
        parts = [p.strip().lower() for p in re.split(r"[\[\].]+", raw_key) if p.strip()]
        if any(p in _CREDENTIAL_PARAMS for p in parts):
            return True
    return False


def _private_host(host: str) -> bool:
    host = unquote(host).rstrip(".").lower()
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host or contains_private_text(host)
    return not address.is_global


def _strip_remote_urls(text: str, name: str) -> str:
    # Punctuation can precede credentials but must not hide adjacent local paths during stripping.
    if any(_has_url_credentials(match[1]) for match in _CREDENTIAL_URL_RX.finditer(text)):
        raise CliUsageError(f"Private path, host or credential in {name}. Remove it before publishing.")

    def check_url(match: re.Match) -> str:
        try:
            url = urlsplit(match.group())
        except ValueError:
            raise CliUsageError(f"Invalid URL in {name}. Check it before publishing.") from None
        if not url.hostname or url.username is not None or _private_host(url.hostname):
            raise CliUsageError(f"Private path, host or credential in {name}. Remove it before publishing.")
        return " "

    return _REMOTE_URL_RX.sub(check_url, text)


def _pos_int(val) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None


def _expected_b64_len(parent: dict, *, header: dict | None = None) -> int | None:
    ne = _pos_int(parent.get("num_experts"))
    shape_e = None
    for sk in ("orig_shape", "shape"):
        sh = parent.get(sk)
        if isinstance(sh, list) and len(sh) == 3:
            cand = _pos_int(sh[0])
            if cand is None or (shape_e is not None and shape_e != cand):
                return None
            shape_e = cand
    if ne is not None and shape_e is not None and ne != shape_e:
        return None
    local_e = ne if ne is not None else shape_e
    if header is not None and isinstance(parent.get("prefix"), str):
        pfx = parent["prefix"]
        tinfo = header.get(f"{pfx}.trellis")
        if tinfo is None:
            tinfo = header.get(f"{pfx}.expert_bpw_x2")
        if isinstance(tinfo, dict) and isinstance(tinfo.get("shape"), list) and tinfo["shape"]:
            hdr_e = _pos_int(tinfo["shape"][0])
            if hdr_e is None or (local_e is not None and local_e != hdr_e):
                return None
            return hdr_e
    return local_e


def _valid_packed_b64(key: str, value: str, parent: dict, *, header: dict | None = None) -> bool:
    decoder = _PACKED_B64_DECODERS.get(key)
    if decoder is None or not value:
        return False
    expected = _expected_b64_len(parent, header=header)
    if expected is None:
        return False
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
        if base64.b64encode(raw).decode("ascii") != value:
            return False
        vals = decoder(value, expected_len=expected)
    except (ValueError, UnicodeEncodeError):
        return False
    if key == "h_err_f16_b64" and any(v < 0.0 for v in vals):
        return False
    return True


def _scan(value, name: str, *, header: dict | None = None, skip_abs_path: bool = False) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _scan(key, name)
            if key.strip().lower() in _SECRET_KEYS and child and not (
                name in _TOKENIZER_FILES and type(child) is int
            ):
                raise CliUsageError(f"Private credential in {name}. Remove it before publishing.")
            if name.endswith(".safetensors") and key == "targets_json" and isinstance(child, str):
                parsed = None
                try:
                    parsed = json.loads(child, object_pairs_hook=unique_object)
                except ValueError:
                    parsed = None
                if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
                    _scan(parsed, name, header=header)
                    continue
            if (
                (name.endswith(".safetensors") or name in _PACKED_B64_FILES)
                and isinstance(child, str)
                and _valid_packed_b64(key, child, value, header=header)
            ):
                _scan(child, name, header=header, skip_abs_path=True)
            else:
                _scan(child, name, header=header)
    elif isinstance(value, list):
        for child in value:
            _scan(child, name, header=header)
    elif isinstance(value, str):
        # BPE vocabularies and merges can contain literal slash sequences such as $/../../.
        check_metadata = name not in _TOKENIZER_FILES and (
            name == "README.md" or name.endswith((".json", ".safetensors"))
        )
        local_text = _strip_remote_urls(value, name) if "://" in value else value
        local_path = check_metadata and not skip_abs_path and _ABS_PATH_RX.search(local_text)
        email = check_metadata and "@" in value and _EMAIL_RX.search(value)
        if contains_private_text(value) or local_path or email or "file:///" in value.lower() or re.search(
            r"(?i)-----BEGIN .*PRIVATE KEY-----", value
        ) or ('"' in value and any(
            key.lower() in _SECRET_KEYS for key in re.findall(r'"(\w+)"\s*:\s*"[^"]+"', value)
        )):
            raise CliUsageError(f"Private path, host or credential in {name}. Remove it before publishing.")


def _scan_metadata_file(path: Path) -> None:
    name = path.name
    if name in {"tokenizer.model", "tiktoken.model"}:
        return
    text = _read_text(path)
    if not text.strip():
        raise CliUsageError(f"Empty file: {name}")
    _scan(json.loads(text, object_pairs_hook=unique_object) if name.endswith(".json") else text, name)


def scan_source_metadata_for_publish(model_dir: Path) -> list[str]:
    """Report publication blockers without preventing local conversion or printing sensitive values."""
    warnings = []
    try:
        entries = sorted(model_dir.iterdir())
    except OSError:
        return ["Cannot inspect source metadata for utq publish. Check source permissions."]
    for item in entries:
        if item.name not in UTQ_COMPLETE_META_FILES and not _NOTICE.fullmatch(item.name):
            continue
        try:
            path = assert_contained_file(model_dir, item.name, "utq publish")
            if path is not None:
                _scan_metadata_file(path)
        except (CliUsageError, ValueError, OSError, RecursionError) as exc:
            reason = str(exc) if isinstance(exc, CliUsageError) else "Check file format and access."
            warnings.append(f"{item.name} may block utq publish. {reason} Clean the source before converting.")
    return warnings


def _file_state(root: Path, names) -> dict:
    state = {}
    for name in names:
        path = root / name
        _walk_check_no_symlinks(path.absolute(), "utq publish")
        stat = path.stat()
        state[name] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return state


def _publication_files(root: Path) -> tuple[list[str], dict]:
    if not root.is_dir():
        raise CliUsageError("Publish requires a local checkpoint directory without symlinks.")
    try:
        _walk_check_no_symlinks(root.absolute(), "utq publish")
        entries = list(root.iterdir())
        for item in entries:
            _walk_check_no_symlinks(item.absolute(), "utq publish")
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    for item in entries:
        if not item.is_file():
            raise CliUsageError(f"Unexpected directory, link or special file: {item.name}")
    entries = [p for p in entries if p.name not in _IGNORED_LOCAL_STATE]
    names = {p.name for p in entries}
    state = _file_state(root, names)
    config = _object(root, "utq_config.json")
    if config.get("packaging_mode") != "complete":
        raise CliUsageError("Publish requires a complete checkpoint.")
    if "README.md" not in names or not any(_NOTICE.fullmatch(n) and "LICENSE" in n.upper() for n in names):
        raise CliUsageError("Include an upstream LICENSE and generate README.md with utq card before publishing.")
    shards = set(config["shard_sha256"])
    allowed = _METADATA | {_RECIPE, "README.md", "utq_quant_summary.json", "utq_stats.json"} | shards
    for item in entries:
        name = item.name
        if name not in allowed and not _NOTICE.fullmatch(name):
            raise CliUsageError(f"Unexpected file in publish directory: {name}")
        if name in shards:
            if not name.endswith(".safetensors"):
                raise CliUsageError(f"Invalid shard name: {name}")
            try:
                header, _, _ = read_safetensors_header(item)
            except UnicodeDecodeError as exc:
                raise CliUsageError(f"Expected a UTF-8 header in {name}: {exc}") from exc
            _scan(header.get("__metadata__", {}), name, header=header)
        else:
            try:
                _scan_metadata_file(item)
            except (CliUsageError, ValueError) as exc:
                hint = _BOUND_HINT if name in _METADATA or _NOTICE.fullmatch(name) else ""
                raise CliUsageError(f"{exc}{hint}") from exc
    check_recipe(root)
    if state != _file_state(root, names):
        raise CliUsageError("Files changed during verification. Check the checkpoint again.")
    return sorted(names), state


def _checked_destination_head(api, dest: str, files, *, private: bool) -> str:
    destination = api.repo_info(repo_id=dest, repo_type="model")
    if private and destination.private is not True:
        raise CliUsageError(f"Cannot confirm private visibility for {dest}")
    head = getattr(destination, "sha", None)
    if not isinstance(head, str) or not head:
        raise CliUsageError(f"Cannot confirm current revision for {dest}")
    existing = api.list_repo_files(repo_id=dest, repo_type="model", revision=head)
    stale = sorted(
        name for name in set(existing) - set(files)
        if name in _METADATA or _NOTICE.fullmatch(Path(name).name)
        or name.lower().endswith((".safetensors", ".json", ".model", ".bin", ".pt", ".pth", ".gguf"))
    )
    if stale:
        raise CliUsageError(f"Remove stale files from {dest} before publishing: {', '.join(stale)}")
    return head


def _upload(root: Path, dest: str, files: list[str], state: dict, *, public: bool) -> str:
    from huggingface_hub import CommitOperationAdd, HfApi

    from ..index.publish import _assert_repo_visibility_safe

    operations = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(root / n)) for n in files]
    recipe_doc = _object(root, _RECIPE)
    expected = {**(recipe_doc.get("metadata_sha256") or {}), **_object(root, "utq_config.json")["shard_sha256"]}
    digests = {op.path_in_repo: op.upload_info.sha256.hex() for op in operations}
    for name, sha in expected.items():
        if digests.get(name) != sha:
            raise CliUsageError(f"Upload SHA-256 mismatch for {name}. Check the checkpoint again.")
    if state != _file_state(root, files):
        raise CliUsageError("Files changed before upload. Check the checkpoint again.")

    api = HfApi()
    _assert_repo_visibility_safe(api, dest, want_private=not public)
    api.create_repo(repo_id=dest, repo_type="model", private=not public, exist_ok=True)
    _assert_repo_visibility_safe(api, dest, want_private=not public, must_exist=True)
    head = _checked_destination_head(api, dest, files, private=not public)
    if state != _file_state(root, files):
        raise CliUsageError("Files changed during destination checks. Check the checkpoint again.")
    commit = api.create_commit(
        repo_id=dest, repo_type="model", commit_message="Publish verified UTQ checkpoint",
        operations=operations, parent_commit=head,
    )
    if state != _file_state(root, files):
        raise RuntimeError(f"Files changed during upload. Verify the published files with utq reproduce {dest}.")
    remote = api.repo_info(repo_id=dest, repo_type="model", revision=commit.oid, files_metadata=True)
    uploaded = {item.rfilename: item for item in remote.siblings or []}
    for name, sha in digests.items():
        item = uploaded.get(name)
        if item is None or item.size != state[name][2] or (item.lfs and item.lfs.sha256 != sha):
            raise RuntimeError(f"Published file mismatch for {name} at {dest}@{commit.oid}")
    if not public and remote.private is not True:
        raise RuntimeError(f"Visibility changed during upload. Check {dest} immediately.")
    return "private" if remote.private else "public"


def _cmd_publish(args: argparse.Namespace) -> int:
    dest = repo_id(args.repo_id)
    root = Path(args.dir).expanduser()
    files, state = _publication_files(root)
    visibility = "public" if args.public else "private"
    if args.confirm:
        visibility = _upload(root, dest, files, state, public=args.public)
    if args.json:
        print(json.dumps({"ok": True, "repo_id": dest, "files": files, "dry_run": not args.confirm,
                          "visibility": visibility}))
    else:
        print(f"{'Published' if args.confirm else 'Dry run'} · {dest} ({visibility})\n" + "\n".join(files))
        if not args.confirm:
            print("Review the file list and destination. Pass --confirm to upload.")
    return 0


def register_publish_parsers(sub: argparse._SubParsersAction) -> None:
    pub = sub.add_parser(
        "publish", allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Check a complete conversion locally. Upload only with explicit confirmation.",
        epilog="Examples:\n  utq publish ./model-utq --repo-id org/Model-UTQ --dry-run --json\n"
               "  utq publish ./model-utq --repo-id org/Model-UTQ --confirm\n"
               "  utq publish ./model-utq --repo-id org/Model-UTQ --public --dry-run",
    )
    pub.add_argument("dir", help="Local conversion directory with card and upstream license")
    pub.add_argument("--repo-id", required=True, help="Destination model repository (org/model)")
    pub.add_argument("--public", action="store_true", help="Allow a public destination (default: private)")
    mode = pub.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Only check and list files (default)")
    mode.add_argument("--confirm", action="store_true", help="Create or update the Hub repository after checks")
    rep = sub.add_parser(
        "reproduce", allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Verify one conversion against its recipe and shard hashes without encoding.",
        epilog="Examples:\n  utq reproduce ./model-utq\n  utq reproduce org/Model-UTQ --json",
    )
    rep.add_argument("model", help="Checkpoint directory or Hub repo ID")
    for parser, func in ((pub, _cmd_publish), (rep, _cmd_reproduce)):
        parser.add_argument("--json", action="store_true", help="Print JSON")
        add_debug_flag(parser)
        parser.set_defaults(func=func)
