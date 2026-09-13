#!/usr/bin/env python3
"""Run a built archive the way Kaggle runs it, and play real games with it.

    python3 tools/smoke_archive.py agents/dragapult-finalv2/submission.tar.gz --games 4

`tools/check_submission.py` reads the archive; this one *executes* it, and it
reproduces the sandbox's loading conditions rather than approximating them:

* extracted to a scratch directory, so nothing resolves out of the repo
* the current working directory is somewhere else entirely, so `deck.csv` only
  works through the agent's own fallback path
* `sys.path` gets the extracted directory appended, which is all
  `kaggle_environments.agent.get_last_callable` does
* the module is exec'd with a namespace holding **only** `__name__` — no
  `__file__`, no `__builtins__` of ours, nothing the sandbox does not provide
* the agent is selected as the *last module-level callable*, by value, exactly
  as `get_last_callable` selects it

Episode 89233678 failed on the third and fifth of those while 400 games of
`tools/ab.py` passed, because ab.py injected `__file__` into the namespace and
chdir'd into the agent directory. This script exists so that gap cannot reopen.

The `cg` SDK must come from inside the archive. Run it from a shell with no SDK
on `PYTHONPATH`; the script refuses to start if `cg` is importable without it.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import tarfile
import tempfile
from pathlib import Path


def load_like_kaggle(agent_dir: Path):
    """Mirror kaggle_environments.agent.get_last_callable.

    Returns the agent *and* its module namespace — the namespace is what the
    liveness probe below inspects.
    """
    source = (agent_dir / "main.py").read_text(encoding="utf-8")
    sys.path.append(str(agent_dir))
    namespace: dict = {"__name__": "__main__"}
    exec(compile(source, str(agent_dir / "main.py"), "exec"), namespace)  # noqa: S102
    callables = [v for k, v in namespace.items() if callable(v) and not k.startswith("__")]
    if not callables:
        raise SystemExit("archive binds no module-level callable")
    return callables[-1], namespace


def probe_model_loaded(namespace: dict) -> None:
    """Fail if the net silently disabled itself.

    A learned agent whose checkpoint fails to load plays legal defaults forever.
    That is the right failure policy — it does not crash — but it is invisible:
    every gate stays green while the archive plays at roughly random strength,
    and the ladder takes days to say so at around 600. So the archive has to be
    asked, after it has played, whether its model is actually live.

    Skipped for agents that have no `_load`/`_MODEL`, so this script still
    smokes the heuristic agents.
    """
    if "_load" not in namespace or "_MODEL" not in namespace:
        print("note: no _load/_MODEL in this agent; liveness probe skipped")
        return
    namespace["_load"]()
    if namespace.get("_MODEL") is None:
        raise SystemExit(
            "FAIL model did not load inside the archive. The agent would play legal "
            "defaults for the whole episode and every other gate would still pass. "
            "Check the checkpoint, the encoder fingerprint, and the bcnet/ copy."
        )
    print("OK   the model is loaded and live inside the archive")
    probe_opponent_models(namespace)


def probe_opponent_models(namespace: dict) -> None:
    """Fail if a shipped opponent policy does not load under sandbox conditions.

    Same failure mode as the own model, one layer down: an opponent checkpoint
    whose encoder fingerprint drifted loads to nothing and the rollout silently
    reverts to self-play — the exact behaviour this upgrade exists to remove —
    while every gate stays green. So each archetype the manifest names is asked,
    inside the archive, whether its policy is live.
    """
    manifest_fn = namespace.get("_opponent_manifest")
    policy_fn = namespace.get("_opponent_policy")
    if not callable(manifest_fn) or not callable(policy_fn):
        print("note: no opponent-model layer in this agent; opponent probe skipped")
        return
    manifest = manifest_fn() or {}
    tags = list((manifest.get("archetypes") or {}).keys())
    if manifest.get("default"):
        tags.append("__default_probe__")  # an unmapped name resolves to the default
    if not tags:
        print("note: opponent manifest maps no policies; opponent probe skipped")
        return
    for tag in tags:
        model = policy_fn(tag)[0]   # (model, decoder, deck_tokens)
        label = "default" if tag == "__default_probe__" else tag
        if model is None:
            raise SystemExit(
                f"FAIL opponent policy for {label!r} did not load inside the archive. "
                f"The rollout would silently revert to self-play for this archetype. "
                f"Check bcnet/opponents/ and the manifest."
            )
        print(f"OK   opponent policy for {label!r} is loaded and live")


def report_search_stats(namespace: dict) -> None:
    """Print how often the search fired and how often it ran an opponent policy."""
    stats = namespace.get("_SEARCH_STATS")
    if isinstance(stats, dict) and stats.get("fired"):
        print(
            f"\nsearch: fired={stats.get('fired')} eligible={stats.get('eligible')} "
            f"changed={stats.get('changed')} opp_worlds={stats.get('opp_worlds')} "
            f"errors={stats.get('errors')} {stats.get('seconds', 0.0):.2f}s total"
        )
        loaded = namespace.get("_OPP_MODELS")
        if isinstance(loaded, dict) and loaded:
            live = sorted(k for k, v in loaded.items() if v is not None)
            print(f"search: opponent checkpoints exercised: {live or 'none'}")


def play(agent, games: int, seed: int) -> None:
    from cg.game import battle_finish, battle_select, battle_start

    rng = random.Random(seed)
    deck = agent({"select": None, "logs": [], "current": None,
                  "search_begin_input": None, "remainingOverageTime": 600})
    if not isinstance(deck, list) or len(deck) != 60 or not all(isinstance(i, int) for i in deck):
        raise SystemExit("the deck-selection call did not return 60 int card ids")
    print(f"deck-selection call returned {len(deck)} card ids")

    worst = 0.0
    for game in range(games):
        observation, start = battle_start(deck, deck)
        if observation is None:
            battle_finish()
            raise SystemExit(f"deck rejected: player {start.errorPlayer} type {start.errorType}")
        elapsed = [0.0, 0.0]
        decisions = 0
        import time

        try:
            while observation["current"]["result"] < 0 and decisions < 4000:
                seat = observation["current"]["yourIndex"]
                observation["remainingOverageTime"] = max(0.0, 600.0 - elapsed[seat])
                started = time.perf_counter()
                action = agent(observation)
                elapsed[seat] += time.perf_counter() - started
                select = observation["select"]
                if not isinstance(action, list) or not all(isinstance(i, int) for i in action):
                    raise SystemExit(f"action is not a list of ints: {action!r}")
                if len(set(action)) != len(action):
                    raise SystemExit(f"action has duplicate indices: {action!r}")
                if not select["minCount"] <= len(action) <= select["maxCount"]:
                    raise SystemExit(
                        f"action length {len(action)} outside "
                        f"[{select['minCount']}, {select['maxCount']}]: {action!r}"
                    )
                if any(not 0 <= i < len(select["option"]) for i in action):
                    raise SystemExit(f"action index out of range: {action!r}")
                observation = battle_select(action)
                decisions += 1
        finally:
            battle_finish()
        worst = max(worst, max(elapsed))
        rng.random()
        print(f"  game {game + 1}/{games}  {decisions} decisions  "
              f"worst side {max(elapsed):.2f}s")
    print(f"\nworst per-episode think time: {worst:.2f}s of the 600s bank")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        import cg  # noqa: F401

        raise SystemExit(
            "the cg SDK is importable from this shell, so a missing cg/ inside the "
            "archive would not be detected. Re-run with PYTHONPATH unset."
        )
    except ImportError:
        pass

    with tempfile.TemporaryDirectory() as tmp:
        extracted = Path(tmp) / "agent"
        extracted.mkdir()
        with tarfile.open(args.archive) as tar:
            tar.extractall(extracted)
        # Anywhere but the agent directory. On Kaggle the process cwd is not
        # /kaggle_simulations/agent, which is why the fallback path exists.
        elsewhere = Path(tmp) / "cwd"
        elsewhere.mkdir()
        os.chdir(elsewhere)
        print(f"extracted to {extracted}\ncwd {os.getcwd()}\n")
        agent, namespace = load_like_kaggle(extracted)
        play(agent, args.games, args.seed)
        probe_model_loaded(namespace)
        report_search_stats(namespace)
    print("\nOK   the archive loads and plays under sandbox conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
