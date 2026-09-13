#!/usr/bin/env python3
"""Pre-submission gate for a PTCG AI Battle Challenge agent.

Checks the failures that cost a full loss on Kaggle but are silent locally:
archive layout, deck legality, and the last-module-level-callable rule.

    python3 tools/check_submission.py path/to/submission_dir
    python3 tools/check_submission.py submission.tar.gz

Card-dependent deck checks run only when the `cg` SDK is importable, since the
SDK is uploaded per session and never lives in this repo.
"""

import ast
import hashlib
import json
import sys
import tarfile
from pathlib import Path

MAX_ARCHIVE_BYTES = int(197.7 * 1024 * 1024)
DECK_SIZE = 60
DECK_SAME_NAME_MAX = 4

failures: list[str] = []
notes: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)


def module_level_bindings(source: str) -> list[str]:
    """Names bound at module level, in Python dict insertion order.

    Mirrors `get_last_callable`, which returns the last value in the executed
    module's namespace. Rebinding an existing name keeps its original position,
    so first binding wins.
    """
    order: dict[str, None] = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            order.setdefault(node.name, None)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    order.setdefault(alias.asname or alias.name.split(".")[0], None)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    order.setdefault(target.id, None)
    return list(order)


def guarded_spans(tree: ast.AST) -> list[tuple[int, int]]:
    """Line ranges inside a `try:` that catches NameError (or everything)."""
    spans = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try) or not node.body:
            continue
        catches = False
        for handler in node.handlers:
            if handler.type is None:
                catches = True
            elif isinstance(handler.type, ast.Name) and handler.type.id in ("NameError", "Exception", "BaseException"):
                catches = True
            elif isinstance(handler.type, ast.Tuple) and any(
                isinstance(e, ast.Name) and e.id in ("NameError", "Exception", "BaseException")
                for e in handler.type.elts
            ):
                catches = True
        if catches:
            start = node.body[0].lineno
            end = max(getattr(stmt, "end_lineno", stmt.lineno) for stmt in node.body)
            spans.append((start, end))
    return spans


def check_dunder_file(source: str) -> None:
    """`__file__` is not defined in the sandbox, and touching it is an ERROR.

    `kaggle_environments.get_last_callable` execs main.py with a namespace it
    builds itself, which has no `__file__`. An unguarded reference raises
    NameError inside get_last_callable, which the interpreter reports as ERROR
    for BOTH agents before the first card. Confirmed from a failed validation
    episode, episode 89233678.

    A reference wrapped in `try: ... except NameError:` is fine, and is the
    pattern the agents use.
    """
    tree = ast.parse(source)
    spans = guarded_spans(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Name) and node.id == "__file__"):
            continue
        if any(start <= node.lineno <= end for start, end in spans):
            continue
        fail(
            f"main.py line {node.lineno} uses __file__ outside a try/except NameError. "
            f"The runtime execs main.py without defining __file__, so this raises "
            f"NameError inside get_last_callable and marks both agents ERROR at step 1."
        )


def check_main_source(source: str) -> None:
    bindings = module_level_bindings(source)
    if not bindings:
        fail("main.py binds no module-level names; there is no agent to select.")
        return
    last = bindings[-1]
    notes.append(f"last module-level binding in main.py: {last!r}")
    if last != "agent":
        fail(
            f"last module-level binding is {last!r}, so kaggle_environments will call "
            f"{last!r} as the agent. Move it above the agent definition."
        )


def check_main(main_py: Path) -> None:
    source = main_py.read_text(encoding="utf-8")
    check_dunder_file(source)
    check_main_source(source)


def check_deck(deck_csv: Path) -> list[int]:
    lines = [ln.strip() for ln in deck_csv.read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln]
    if len(lines) != DECK_SIZE:
        fail(f"deck.csv has {len(lines)} card IDs, expected exactly {DECK_SIZE}.")
    ids = []
    for i, ln in enumerate(lines, 1):
        try:
            ids.append(int(ln))
        except ValueError:
            fail(f"deck.csv line {i} is not an integer card ID: {ln!r}")
    return ids


def check_deck_legality(ids: list[int]) -> None:
    """Engine-side deck rules. Requires the uploaded cg SDK."""
    try:
        from cg.api import CardType, all_card_data
    except Exception as exc:  # noqa: BLE001 - SDK absence is the normal case
        notes.append(f"skipped card-dependent deck checks (cg SDK unavailable: {exc})")
        return

    by_id = {c.cardId: c for c in all_card_data()}
    unknown = sorted({i for i in ids if i not in by_id})
    if unknown:
        fail(f"deck.csv references card IDs absent from the engine card table: {unknown}")
        return

    cards = [by_id[i] for i in ids]
    if not any(c.basic for c in cards):
        fail("deck contains no Basic Pokémon.")

    ace_specs = sorted({c.name for c in cards if c.aceSpec})
    if len(ace_specs) > 1 or sum(c.aceSpec for c in cards) > 1:
        fail(f"deck contains more than 1 ACE SPEC card: {ace_specs}")

    counts: dict[str, int] = {}
    exempt: dict[str, bool] = {}
    for c in cards:
        counts[c.name] = counts.get(c.name, 0) + 1
        exempt[c.name] = c.cardType == CardType.BASIC_ENERGY
    for name, n in sorted(counts.items()):
        if n > DECK_SAME_NAME_MAX and not exempt[name]:
            fail(f"deck contains {n} copies of {name!r}; limit is {DECK_SAME_NAME_MAX}.")


def top_level_imports(source: str) -> set[str]:
    names = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


# Third-party packages the Kaggle image provides. Confirmed, not assumed: a public
# submission importing torch scored on the ladder, so it resolves at runtime.
# The cg SDK is NOT on this list — the runtime does not provide it.
SANDBOX_PROVIDED = {"torch", "numpy", "pandas", "scipy", "sklearn"}


def check_imports(source: str, bundled: set[str]) -> None:
    """Every module main.py imports at module level must resolve on Kaggle.

    The runtime provides the standard library plus the Kaggle image's packages,
    and nothing of ours. An unbundled import raises inside get_last_callable,
    which the interpreter reports as ERROR for both agents before the first card.
    """
    known = bundled | set(sys.stdlib_module_names) | SANDBOX_PROVIDED
    for name in sorted(top_level_imports(source) - known):
        fail(
            f"main.py imports {name!r} at module level but the archive does not bundle it. "
            f"The runtime does not provide the cg SDK — build with tools/build_submission.py."
        )


def shipped_encoder_hash(read):
    """Re-hash the shipped encoder (encoder.py, cards.py, rows.py). None if absent."""
    digest = hashlib.sha256()
    for name in ("encoder.py", "cards.py", "rows.py"):
        payload = read(f"bcnet/{name}")
        if payload is None:
            return None
        digest.update(payload)
    return digest.hexdigest()[:16]


def check_opponent_models(read) -> None:
    """Every checkpoint bcnet/opponents/manifest.json names must ship and match.

    An opponent policy loaded against a different encoder scores the opponent
    seat on features it never trained on — a silent way to make every rollout
    line garbage while the archive still plays. `read(name)` returns bytes or
    None. No manifest means self-play, which is fine and skipped. The fingerprint
    half needs torch to open a checkpoint; when torch is absent (as on this repo)
    only presence is checked, and the load-time gate in main.py still applies.
    """
    manifest_bytes = read("bcnet/opponents/manifest.json")
    if manifest_bytes is None:
        return
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        fail(f"bcnet/opponents/manifest.json is not valid JSON: {exc}")
        return
    referenced = list((manifest.get("archetypes") or {}).values())
    if manifest.get("default"):
        referenced.append(manifest["default"])
    referenced = sorted(set(referenced))
    if not referenced:
        notes.append("opponent manifest present but maps no checkpoints (self-play)")
        return

    shipped = shipped_encoder_hash(read)
    try:
        import io
        import torch  # noqa: F401
        have_torch = True
    except Exception:  # noqa: BLE001 - torch absent is the normal case in this repo
        have_torch = False

    for filename in referenced:
        payload = read(f"bcnet/opponents/{filename}")
        if payload is None:
            fail(f"manifest references bcnet/opponents/{filename}, which is not in the archive.")
            continue
        if not have_torch or shipped is None:
            continue
        try:
            checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001
            fail(f"opponent checkpoint bcnet/opponents/{filename} failed to load: {exc}")
            continue
        recorded = checkpoint.get("encoder_fingerprint")
        if recorded != shipped:
            fail(
                f"opponent checkpoint bcnet/opponents/{filename} was trained by {recorded} "
                f"but bcnet/ hashes to {shipped}; it would score the opponent seat on "
                f"features it never trained on. Re-export with tools/bc/export_agent.py."
            )
        elif any(k in checkpoint.get("state_dict", {}) for k in ("card_feat", "attack_feat")):
            fail(
                f"opponent checkpoint bcnet/opponents/{filename} still carries the card-derived "
                "tables in its state_dict; export must strip them."
            )
    notes.append(
        f"opponent policies: {len(referenced)} checkpoint(s) present"
        + ("" if have_torch and shipped else " (fingerprints unverified — torch/encoder absent)")
    )


def check_encoder_fingerprint(read) -> None:
    """Re-hash the shipped encoder and compare it to what was recorded at export.

    `read(name)` returns bytes or None. Agents with no `bcnet/` (the heuristics)
    are skipped.

    This must *recompute*, not compare two recorded numbers. `main.py` used to
    check `fingerprint.json`'s stamp against the checkpoint's, and
    `export_agent.py` writes both from the same value — so it agreed by
    construction and an edited `bcnet/encoder.py` sailed through. Same three
    files, same order as `build_dataset.encoder_fingerprint`.
    """
    stamp_bytes = read("bcnet/fingerprint.json")
    if stamp_bytes is None:
        return
    digest = hashlib.sha256()
    for name in ("encoder.py", "cards.py", "rows.py"):
        payload = read(f"bcnet/{name}")
        if payload is None:
            fail(f"bcnet/fingerprint.json is present but bcnet/{name} is missing.")
            return
        digest.update(payload)
    shipped = digest.hexdigest()[:16]
    recorded = json.loads(stamp_bytes.decode("utf-8"))["encoder_fingerprint"]
    if shipped != recorded:
        fail(
            f"bcnet/ hashes to {shipped} but the checkpoint was trained by {recorded}. "
            f"The encoder was edited after export, so the model would score features it "
            f"was never trained on. Re-export with tools/bc/export_agent.py."
        )
    else:
        notes.append(f"encoder fingerprint {shipped}, matches the checkpoint")


def check_archive(archive: Path) -> None:
    size = archive.stat().st_size
    if size > MAX_ARCHIVE_BYTES:
        fail(f"archive is {size / 1024 / 1024:.1f} MiB, limit is 197.7 MiB.")
    with tarfile.open(archive) as tar:
        members = [m.name for m in tar.getmembers() if m.name not in (".", "./")]
        roots = {Path(name).parts[0] for name in members}
        main_source = None
        handle = tar.extractfile("main.py") if "main.py" in members else None
        if handle is not None:
            main_source = handle.read().decode("utf-8")

        def read_member(name: str):
            if name not in members:
                return None
            member = tar.extractfile(name)
            return member.read() if member is not None else None

        check_encoder_fingerprint(read_member)
        check_opponent_models(read_member)

    for required in ("main.py", "deck.csv"):
        if required not in roots:
            fail(
                f"{required} is not at the archive root. Build with "
                f"`tar -czvf submission.tar.gz *` from inside the submission directory."
            )
    if "cg/api.py" not in members:
        fail(
            "the cg SDK is not bundled (no cg/api.py in the archive). The runtime does "
            "not provide it, so main.py fails at import with ModuleNotFoundError and both "
            "agents are marked ERROR. Build with tools/build_submission.py."
        )
    if main_source is not None:
        # Import names, not file names: a bundled `bc_agent.py` satisfies `import bc_agent`.
        modules = {Path(name).stem if name.endswith(".py") else name for name in roots}
        check_imports(main_source, bundled=modules)
        check_dunder_file(main_source)
        check_main_source(main_source)


def main() -> int:
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    if not target.exists():
        print(f"no such path: {target}", file=sys.stderr)
        return 2

    if target.is_file():
        check_archive(target)
    else:
        main_py = target / "main.py"
        deck_csv = target / "deck.csv"
        if not main_py.is_file():
            fail(f"{main_py} not found; main.py must be at the submission root.")
        else:
            check_main(main_py)
        if not deck_csv.is_file():
            fail(f"{deck_csv} not found; deck.csv is required.")
        else:
            check_deck_legality(check_deck(deck_csv))
        read_local = lambda name: (target / name).read_bytes() if (target / name).is_file() else None
        check_encoder_fingerprint(read_local)
        check_opponent_models(read_local)
        if not (target / "cg" / "api.py").is_file():
            notes.append(
                "no cg/ here (expected — it is never committed). The archive must bundle "
                "it: build with tools/build_submission.py, then check the .tar.gz."
            )

    for note in notes:
        print(f"note: {note}")
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        print(f"\n{len(failures)} problem(s) found in {target}.")
        return 1
    print(f"\n{target} passed all checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
