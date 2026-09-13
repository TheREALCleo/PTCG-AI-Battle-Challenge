#!/usr/bin/env python3
"""Summarise a directory of downloaded ladder episode JSONs.

    python3 tools/ladder_report.py <dir> [--team "Your Team Name"]

Kaggle publishes the full episode JSON for every ladder game. This reads a
folder of them and answers the three questions a local A/B cannot:

1. **Did the agent survive?** `statuses` carries `ERROR` / `TIMEOUT` / `INVALID`
   per seat. Each scores -1 and hands the opponent +1, and none of them are
   visible in `tools/ab.py`, which runs the agent through the cg Game API
   rather than through `kaggle_environments`. A packaging or `__file__` bug
   shows up here and nowhere else.
2. **Is mu still climbing?** A ladder score rate is only interpretable against
   exposure. A fresh submission wins while its mu rises to meet the field, so
   the headline rate over a partial window says "still climbing", not "this
   strong". The quartile trend is the part worth reading.
3. **What is the field, now?** Opponent deck lists sit in step 0's `visualize`
   payload. Archetypes are keyed by the evolved Pokemon in the list, and which
   card IDs are Pokemon is learned from the episodes themselves — no SDK and no
   card database needed.

Time-bank use is reported too. `remainingOverageTime` is the authoritative
balance, so the low-water mark over an episode is what the agent actually spent
of its 600 seconds.
"""

import argparse
import collections
import json
import math
import sys
from pathlib import Path

BUDGET_SECONDS = 600.0
OK_STATUS = "DONE"


def wilson(score: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = score / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - spread) / d, (centre + spread) / d)


def load_episodes(directory: Path) -> list[dict]:
    files = sorted(directory.glob("*.json"))
    if not files:
        raise SystemExit(f"{directory}: no *.json episode files")
    episodes = []
    for f in files:
        try:
            episodes.append(json.loads(f.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            print(f"  skipping {f.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if not episodes:
        raise SystemExit(f"{directory}: nothing parsed")
    return episodes


def seat_names(episode: dict) -> list[str]:
    agents = (episode.get("info") or {}).get("Agents") or []
    return [str((a or {}).get("Name")) for a in agents]


def detect_team(episodes: list[dict]) -> str:
    """The team on one seat of (almost) every episode is the downloader's."""
    counts = collections.Counter()
    for ep in episodes:
        for name in set(seat_names(ep)):
            counts[name] += 1
    name, seen = counts.most_common(1)[0]
    if seen < 0.9 * len(episodes):
        raise SystemExit(
            f"no team appears in 90% of {len(episodes)} episodes (best: {name} in {seen}). "
            f"Pass --team explicitly."
        )
    return name


def pokemon_ids(episodes: list[dict]) -> tuple[set[int], set[int]]:
    """Learn which card IDs are Pokemon, and which of those evolve, from the logs.

    Anything that appears as an Active or Bench entry is a Pokemon; anything
    with a non-empty `preEvolution` sits on top of a line. That second set is
    the archetype key: a deck's evolved Pokemon identify it, while its Trainer
    and Energy counts are what competitors tune game to game.
    """
    seen: set[int] = set()
    evolved: set[int] = set()
    for ep in episodes:
        for step in ep.get("steps") or []:
            for side in step or []:
                current = ((side or {}).get("observation") or {}).get("current")
                if not isinstance(current, dict):
                    continue
                for player in current.get("players") or []:
                    if not isinstance(player, dict):
                        continue
                    for area in ("active", "bench"):
                        for mon in player.get(area) or []:
                            if not isinstance(mon, dict) or "id" not in mon:
                                continue
                            seen.add(mon["id"])
                            pre = mon.get("preEvolution") or []
                            if pre:
                                evolved.add(mon["id"])
                            for p in pre:
                                if isinstance(p, dict) and "id" in p:
                                    seen.add(p["id"])
    return seen, evolved


def start_decks(episode: dict) -> list[list[int]] | None:
    """Both 60-card lists, from the visualize payload on step 0."""
    steps = episode.get("steps") or []
    if not steps or not steps[0]:
        return None
    vis = (steps[0][0] or {}).get("visualize") or []
    if not vis:
        return None
    action = (vis[0] or {}).get("action")
    if not isinstance(action, list) or len(action) != 2:
        return None
    if not all(isinstance(d, list) and len(d) == 60 for d in action):
        return None
    return action


def bank_low_water(episode: dict, seat: int) -> float | None:
    """Lowest `remainingOverageTime` this seat ever reported."""
    low = None
    for step in episode.get("steps") or []:
        if seat >= len(step or []):
            continue
        obs = (step[seat] or {}).get("observation") or {}
        rem = obs.get("remainingOverageTime")
        if isinstance(rem, (int, float)):
            low = rem if low is None else min(low, rem)
    return low


def outcome(reward) -> float | None:
    """Score for one seat: 1 win, 0.5 draw, 0 loss. None if the episode has none."""
    if not isinstance(reward, (int, float)):
        return None
    if reward > 0:
        return 1.0
    if reward < 0:
        return 0.0
    return 0.5


def collect(episodes: list[dict], team: str) -> list[dict]:
    """One record per seat we occupied. A self-match contributes two."""
    records = []
    for ep in episodes:
        names = seat_names(ep)
        seats = [i for i, n in enumerate(names) if n == team]
        if not seats:
            continue
        statuses = ep.get("statuses") or []
        rewards = ep.get("rewards") or []
        decks = start_decks(ep)
        eid = (ep.get("info") or {}).get("EpisodeId")
        for seat in seats:
            other = 1 - seat
            records.append(
                {
                    "episode": eid if isinstance(eid, int) else 0,
                    "seat": seat,
                    "opponent": names[other] if other < len(names) else "?",
                    "status": str(statuses[seat]) if seat < len(statuses) else "?",
                    "opp_status": str(statuses[other]) if other < len(statuses) else "?",
                    "score": outcome(rewards[seat] if seat < len(rewards) else None),
                    "steps": len(ep.get("steps") or []),
                    "bank": bank_low_water(ep, seat),
                    "opp_deck": decks[other] if decks else None,
                    "self_match": len(seats) == 2,
                }
            )
    if not records:
        raise SystemExit(f"team {team!r} does not appear in any episode")
    records.sort(key=lambda r: r["episode"])
    return records


def rate_line(label: str, subset: list[dict]) -> str:
    scored = [r["score"] for r in subset if r["score"] is not None]
    if not scored:
        return f"{label}  n=0"
    n = len(scored)
    s = sum(scored)
    lo, hi = wilson(s, n)
    return f"{label}  n={n:<4d} rate {s / n:.3f}  [{lo:.3f}, {hi:.3f}]"


def report_field(records: list[dict], evolved: set[int]) -> None:
    have_deck = [r for r in records if r["opp_deck"] is not None]
    if not have_deck:
        print("\nno deck lists in these episodes (no step-0 visualize payload)")
        return
    buckets: dict[tuple[int, ...], list[dict]] = collections.defaultdict(list)
    for r in have_deck:
        key = tuple(sorted({c for c in r["opp_deck"] if c in evolved}))
        buckets[key].append(r)
    total = len(have_deck)
    print(f"\nfield, by opponent archetype ({total} games, {len(buckets)} archetypes)")
    print("  the key is the set of evolved Pokemon card IDs in the opponent's 60")
    for key, rows in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        if len(rows) < 2:
            continue
        scored = [r["score"] for r in rows if r["score"] is not None]
        share = len(rows) / total
        name = ", ".join(str(c) for c in key) if key else "(no evolutions)"
        if scored:
            lo, hi = wilson(sum(scored), len(scored))
            print(f"  {share:6.1%}  n={len(rows):<4d} ours {sum(scored) / len(scored):.3f} "
                  f"[{lo:.3f}, {hi:.3f}]   {name}")
        else:
            print(f"  {share:6.1%}  n={len(rows):<4d} ours     -                    {name}")
    tail = sum(1 for rows in buckets.values() if len(rows) < 2)
    if tail:
        print(f"  {tail} archetype(s) seen once, not shown")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("directory", type=Path, help="folder of downloaded episode JSONs")
    ap.add_argument("--team", help="your Kaggle team name; inferred if omitted")
    ap.add_argument("--chunks", type=int, default=4, help="trend buckets over time")
    args = ap.parse_args()

    episodes = load_episodes(args.directory)
    team = args.team or detect_team(episodes)
    records = collect(episodes, team)
    _, evolved = pokemon_ids(episodes)

    print(f"team      : {team}")
    print(f"episodes  : {len(episodes)}   seat-entries: {len(records)}")
    self_matches = sum(1 for r in records if r["self_match"]) // 2
    if self_matches:
        print(f"            {self_matches} self-match(es): both seats are ours, counted twice")
    print(f"episode id: {records[0]['episode']} -> {records[-1]['episode']}")

    ours = collections.Counter(r["status"] for r in records)
    theirs = collections.Counter(r["opp_status"] for r in records)
    print(f"our status: {dict(ours)}")
    print(f"opp status: {dict(theirs)}")
    failures = [r for r in records if r["status"] != OK_STATUS]
    if failures:
        # This is the whole reason to read episode logs. ab.py cannot see it.
        print(f"\n*** {len(failures)} episode(s) did NOT finish cleanly for us ***")
        for r in failures:
            print(f"    episode {r['episode']} seat {r['seat']}: {r['status']} "
                  f"vs {r['opponent']} after {r['steps']} steps")

    missing = sum(1 for r in records if r["score"] is None)
    if missing:
        print(f"\n{missing} seat-entries carry no reward and are excluded from every rate")

    print()
    print(rate_line("overall            ", records))
    for seat in (0, 1):
        print(rate_line(f"as player {seat}        ", [r for r in records if r["seat"] == seat]))

    scored = [r for r in records if r["score"] is not None]
    if args.chunks > 1 and len(scored) >= 2 * args.chunks:
        size = math.ceil(len(scored) / args.chunks)
        print("\ntrend over the window, oldest first. A fresh submission wins while its mu")
        print("climbs to meet the field, so a flat-high tail means it has not converged yet")
        print("and the headline rate above is not a ladder placement.")
        for i in range(args.chunks):
            chunk = scored[i * size:(i + 1) * size]
            if chunk:
                print("  " + rate_line(f"q{i + 1}", chunk))

    banks = [r["bank"] for r in records if r["bank"] is not None]
    if banks:
        worst = min(banks)
        print(f"\ntime bank : worst episode left {worst:.1f}s of {BUDGET_SECONDS:g}s "
              f"(spent {BUDGET_SECONDS - worst:.1f}s)")
        if worst < BUDGET_SECONDS * 0.2:
            print("WARNING: under 20% of the bank left. A TIMEOUT scores the same as a loss.")

    report_field(records, evolved)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
