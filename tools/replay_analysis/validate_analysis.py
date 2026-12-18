import collections
import json
import math
import pathlib


ROOT = pathlib.Path(__file__).resolve().parent
games = json.loads((ROOT / "parsed_games.json").read_text())
metadata = json.loads((ROOT / "submission_55562381_episodes.json").read_text())
metadata = [e for e in metadata if e["createTime"][:10] in {"2026-08-30", "2026-08-31"}]
assert len(games) == len(metadata) == 193
assert {g["episode_id"] for g in games} == {e["id"] for e in metadata}
assert all(g["statuses"] == ["DONE", "DONE"] for g in games)
assert all(g["deck_matches"] for g in games)
disagreements = []
for game in games:
    data = json.loads((ROOT / "replays" / f"episode-{game['episode_id']}-replay.json").read_text())
    seat = game["seat"]
    direct = collections.Counter()
    for i, step in enumerate(data["steps"][:-1]):
        current = step[seat]
        obs = current.get("observation", {})
        selection = obs.get("select")
        if current["status"] != "ACTIVE" or not selection or selection["type"] != 0:
            continue
        for chosen in data["steps"][i + 1][seat]["action"]:
            option = selection["option"][chosen]
            if option["type"] == 13:
                direct[option["attackId"]] += 1
    visual = collections.Counter(d["attack_id"] for d in game["decisions"] if d["seat"] == seat and d.get("attack_id"))
    if direct != visual:
        disagreements.append({"episode": game["episode_id"], "direct": dict(direct), "visual": dict(visual)})
assert not disagreements, disagreements

results = {"verified_games": len(games), "all_dates_complete_in_returned_episode_list": True, "all_decks_match": True, "all_statuses_done": True, "independent_action_alignment_passed": True, "groups": {}}
for family in ["Grimmsnarl", "Alakazam"]:
    gs = [g for g in games if g["family"] == family]
    n = len(gs)
    wins = sum(g["reward"] == 1 for g in gs)
    p = wins / n
    z = 1.959963984540054
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    group = {"n": n, "wins": wins, "wilson_95_descriptive_only": [center - half, center + half], "unique_opponent_submissions": len({g["opponent_submission"] for g in gs})}
    group["opponent_card_presence"] = {str(c): sum(c in g["opponent_deck"] for g in gs) for c in [112, 133, 245, 343, 743, 858, 1259, 1264, 1266]}
    placements = [(g, e) for g in gs for e in g["events"] if e["type"] == "HpChange" and e.get("putDamageCounter") and e.get("effect_card") == 121 and e.get("effect_owner") == g["seat"] and e.get("playerIndex") != g["seat"]]
    group["phantom_counter_target_events"] = dict(collections.Counter(str(e["cardId"]) for g, e in placements))
    group["phantom_counter_actual_hp_by_target"] = dict(collections.Counter({cid: sum(-e["value"] for g, e in placements if str(e["cardId"]) == cid) for cid in {str(e["cardId"]) for g, e in placements}}))
    group["zero_counter_events_under_battle_cage"] = sum(e.get("stadium") == 1264 and e["value"] == 0 for g, e in placements)
    group["attacks_with_zero_counter_events_under_battle_cage"] = len({(g["episode_id"], e["turn"]) for g, e in placements if e.get("stadium") == 1264 and e["value"] == 0})
    group["games_with_zero_counter_events_under_battle_cage"] = len({g["episode_id"] for g, e in placements if e.get("stadium") == 1264 and e["value"] == 0})
    group["counter_events_after_target_hp_nonpositive"] = sum(e.get("hp_before", 1) <= 0 and e["value"] < 0 for g, e in placements)
    group["counter_games_after_target_hp_nonpositive"] = len({g["episode_id"] for g, e in placements if e.get("hp_before", 1) <= 0 and e["value"] < 0})
    group["phantom_active_targets"] = dict(collections.Counter(str(e["target"]["id"]) for g in gs for e in g["events"] if e.get("playerIndex") == g["seat"] and e["type"] == "Attack" and e["attackId"] == 154 and e.get("target")))
    group["budew_before_first_phantom_games"] = sum(bool([e for e in g["events"] if e.get("playerIndex") == g["seat"] and e["type"] == "Attack" and e["attackId"] == 323 and e["frame"] < min((p["frame"] for p in g["events"] if p.get("playerIndex") == g["seat"] and p["type"] == "Attack" and p["attackId"] == 154), default=-1)]) for g in gs)
    group["hammer_coins"] = {"heads": 0, "tails": 0}
    for g in gs:
        last_play = None
        for e in g["events"]:
            if e["type"] in {"TurnStart", "Attack"}:
                last_play = None
            if e["type"] == "Play":
                last_play = (e["playerIndex"], e["cardId"])
            if e["type"] == "Coin" and last_play == (g["seat"], 1120):
                group["hammer_coins"]["heads" if e.get("head") else "tails"] += 1
    results["groups"][family] = group
(ROOT / "validation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
print(json.dumps(results, ensure_ascii=False, indent=2))
