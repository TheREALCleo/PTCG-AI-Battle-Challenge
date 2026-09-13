#!/usr/bin/env python3
"""A/B two agents over N games and report whether the difference is real.

    python3 tools/ab.py agents/dragapult-finalv2 --ref agents/bc-grimmsnarl-final \
        --deck decks/current.csv --games 200

Runs self-play through the cg Game API rather than kaggle_environments, so it
needs only the uploaded SDK on sys.path. Seats are alternated: each agent plays
half its games as player 0 and half as player 1, which removes first-player bias
without needing twice as many games.

Reports a Wilson 95% interval on the candidate's win rate. The kill criterion is
the interval, not the point estimate: if it straddles 0.5 the run did not show an
improvement, however good the centre looks.

Also reports each side's worst per-episode think time against the 600-second
budget, because an agent that wins locally and times out on Kaggle is a loss.
"""

import argparse
import ast
import math
import os
import random
import sys
import time
from pathlib import Path

BUDGET_SECONDS = 600.0
NULL_OBS = {"select": None, "logs": [], "current": None, "search_begin_input": None}


def purge_agent_modules(agent_dir: Path, before: set) -> list[str]:
    """Drop modules the agent imported from its own directory.

    Two agents load into one process here, and each ships its own `bcnet`
    package. Python caches by name, so without this the second agent's
    `import bcnet` returns the *first* agent's package: it either raises
    ImportError when the two encoders differ in shape, or — far worse — silently
    runs the reference on the candidate's encoder. Kaggle never sees this
    because it runs one agent per process, so nothing else in the repo catches
    it.

    Purging after exec is safe: `main.py` binds the functions and classes it
    needs into its own namespace at import time, so it keeps working against
    module objects that are no longer in `sys.modules`. The next agent then
    imports its own copies from scratch.

    Only modules whose file lives under this agent's directory are dropped —
    `cg`, `torch` and the standard library stay cached.
    """
    dropped = []
    for name in list(sys.modules):
        if name in before:
            continue
        module = sys.modules.get(name)
        file = getattr(module, "__file__", None)
        if not file:
            continue
        try:
            resolved = Path(file).resolve()
        except OSError:
            continue
        if agent_dir == resolved.parent or agent_dir in resolved.parents:
            del sys.modules[name]
            dropped.append(name)
    return dropped


def require_model_loaded(path: Path, namespace: dict, agent_dir: Path) -> None:
    """Refuse to measure a learned agent whose net failed to load.

    A checkpoint that will not load leaves the guard shell playing legal
    defaults for the whole game. That is the correct failure policy in a live
    episode and a catastrophic one in an A/B: the run completes, prints an
    interval, and the number is about a broken agent. It cost this repo two
    1000-game runs — a dead reference read as 0.997 for the candidate, and the
    same dead agent read as 0.010 when it was the candidate. Both looked like
    results.

    Skipped for agents with no `_load`/`_MODEL`, so the heuristics still run.
    """
    if "_load" not in namespace or "_MODEL" not in namespace:
        return
    cwd = os.getcwd()
    os.chdir(agent_dir)
    try:
        namespace["_load"]()
    finally:
        os.chdir(cwd)
    if namespace.get("_MODEL") is None:
        raise SystemExit(
            f"\n{path}: the model did not load, so this agent would play legal defaults for "
            f"every game and the interval below it would be meaningless. The agent printed "
            f"the reason to stderr above (look for 'bcnet disabled'). Fix the checkpoint "
            f"before measuring anything."
        )


def load_agent(path: Path):
    """Load an agent the way kaggle_environments does: last module-level callable.

    Mirroring this matters — an agent that works here but not in production
    because a helper was defined last is exactly the bug we cannot afford.
    """
    source = path.read_text(encoding="utf-8")
    # No `__file__`. `kaggle_environments.get_last_callable` does not define it,
    # and injecting it here hid a NameError that failed a live validation episode
    # while 400 local games passed. The harness must be as bare as the sandbox.
    namespace: dict = {"__name__": "__main__"}
    here = path.parent.resolve()
    sys.path.insert(0, str(here))
    cwd = os.getcwd()
    before = set(sys.modules)
    # Kaggle runs each agent with its own directory in place. Mirror that, or
    # module-level deck.csv reads resolve against the wrong agent.
    os.chdir(here)
    try:
        exec(compile(source, str(path), "exec"), namespace)
    finally:
        os.chdir(cwd)
        sys.path.pop(0)
        purge_agent_modules(here, before)
    callables = [v for k, v in namespace.items() if callable(v) and not k.startswith("__")]
    if not callables:
        raise SystemExit(f"{path} binds no module-level callable")
    inner = callables[-1]
    require_model_loaded(path, namespace, here)
    fingerprint = namespace.get("_MODEL")
    fingerprint = id(type(fingerprint)) if fingerprint is not None else None

    def in_agent_dir(obs):
        """Every call runs with the agent's directory current, as on Kaggle.

        Agents resolve deck.csv and other data files relative to the working
        directory, so two agents from different folders need this or the second
        one reads the first one's files.
        """
        before = os.getcwd()
        os.chdir(here)
        try:
            return inner(obs)
        finally:
            os.chdir(before)

    in_agent_dir.model_class_id = fingerprint
    return in_agent_dir


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. Handles the small-n case honestly; normal approx does not."""
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - spread) / d, (centre + spread) / d)


def read_deck(path: Path) -> list[int]:
    ids = [int(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(ids) != 60:
        raise SystemExit(f"{path} has {len(ids)} card IDs, expected 60")
    return ids


def deck_for(agent, override: Path | None, label: str) -> list[int]:
    """Ask the agent for its deck the way the interpreter does, unless overridden.

    Deriving the deck from the agent keeps the A/B faithful to what ships, and
    makes a deck change measurable on its own via the override.
    """
    if override is not None:
        return read_deck(override)
    deck = agent(dict(NULL_OBS))
    if not isinstance(deck, list) or len(deck) != 60 or not all(isinstance(i, int) for i in deck):
        raise SystemExit(f"{label} did not return 60 int card IDs for the deck-selection call")
    return deck


def play_game(agents, decks, budgets) -> tuple[int, list[float]]:
    """Run one game. Returns (result, elapsed_per_player).

    result is the winning player index, 2 for a draw, or -1 if a player failed.
    A crash or a blown time budget loses, matching the Kaggle interpreter.
    """
    from cg.game import battle_finish, battle_select, battle_start

    elapsed = [0.0, 0.0]
    obs, start_data = battle_start(decks[0], decks[1])
    if obs is None:
        battle_finish()
        raise SystemExit(
            f"deck rejected by engine: player {start_data.errorPlayer}, "
            f"errorType {start_data.errorType}. Run tools/check_submission.py."
        )
    try:
        while obs["current"]["result"] < 0:
            i = obs["current"]["yourIndex"]
            obs["remainingOverageTime"] = max(0.0, budgets[i] - elapsed[i])
            start = time.perf_counter()
            try:
                action = agents[i](obs)
            except Exception as exc:  # noqa: BLE001 - an agent crash is a loss, not a stop
                print(f"  agent {i} raised {type(exc).__name__}: {exc}", file=sys.stderr)
                return 1 - i, elapsed
            elapsed[i] += time.perf_counter() - start
            if elapsed[i] > budgets[i]:
                print(f"  agent {i} exceeded its {budgets[i]:g}s budget", file=sys.stderr)
                return 1 - i, elapsed
            try:
                obs = battle_select(action)
            except Exception as exc:  # noqa: BLE001 - illegal action is INVALID, a loss
                print(f"  agent {i} returned an illegal action: {exc}", file=sys.stderr)
                return 1 - i, elapsed
        return obs["current"]["result"], elapsed
    finally:
        battle_finish()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate", type=Path, help="agent under test")
    ap.add_argument("--ref", type=Path, required=True, help="fixed reference agent")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--deck", type=Path, help="override the candidate's own deck")
    ap.add_argument("--ref-deck", type=Path, help="override the reference's own deck")
    ap.add_argument("--budget", type=float, default=BUDGET_SECONDS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    cand, ref = load_agent(args.candidate), load_agent(args.ref)
    # Both agents ship their own `bcnet`. If they ended up sharing one, the
    # module purge in load_agent failed and the reference is running the
    # candidate's network code — a number about the wrong thing.
    if (args.candidate.parent.resolve() != args.ref.parent.resolve()
            and cand.model_class_id is not None
            and cand.model_class_id == ref.model_class_id):
        raise SystemExit(
            "both agents are sharing one model class, so one of them is running the "
            "other's bcnet/. Refusing to measure. This is tools/ab.py's module purge "
            "failing, not an agent problem."
        )
    cand_deck = deck_for(cand, args.deck, "candidate")
    ref_deck = deck_for(ref, args.ref_deck, "reference")

    wins = losses = draws = 0
    worst = [0.0, 0.0]  # candidate, reference
    for g in range(args.games):
        cand_seat = g % 2  # alternate seats to cancel first-player bias
        agents = [None, None]
        decks = [None, None]
        agents[cand_seat], decks[cand_seat] = cand, cand_deck
        agents[1 - cand_seat], decks[1 - cand_seat] = ref, ref_deck

        result, elapsed = play_game(agents, decks, [args.budget, args.budget])
        worst[0] = max(worst[0], elapsed[cand_seat])
        worst[1] = max(worst[1], elapsed[1 - cand_seat])
        if result == 2:
            draws += 1
        elif result == cand_seat:
            wins += 1
        else:
            losses += 1
        print(f"\rgame {g + 1}/{args.games}  W{wins} L{losses} D{draws}", end="", file=sys.stderr)
    print(file=sys.stderr)

    n = wins + losses + draws
    score = wins + 0.5 * draws  # draws count as half, matching how the ladder moves mu
    rate = score / n
    lo, hi = wilson(score, n)

    print(f"\ncandidate : {args.candidate}")
    print(f"reference : {args.ref}")
    print(f"games     : {n}  (W {wins} / L {losses} / D {draws})")
    print(f"win rate  : {rate:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"worst episode think time: candidate {worst[0]:.1f}s, reference {worst[1]:.1f}s "
          f"(budget {args.budget:g}s)")

    if max(worst) > args.budget * 0.8:
        print("\nWARNING: an agent used over 80% of its time budget. On Kaggle this is a "
              "TIMEOUT risk, which scores the same as a loss.")

    if lo > 0.5:
        print(f"\nIMPROVEMENT: lower bound {lo:.3f} > 0.5 over {n} games.")
        return 0
    if hi < 0.5:
        print(f"\nREGRESSION: upper bound {hi:.3f} < 0.5 over {n} games.")
        return 1
    print(f"\nNOT SHOWN: interval straddles 0.5 over {n} games. Either run more games "
          f"or treat the change as neutral. Do not claim an improvement.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
