import collections
import csv
import json
import pathlib
import statistics


ROOT = pathlib.Path(__file__).resolve().parent
SUBMISSION = 55562381
DECK = collections.Counter(map(int, (ROOT.parent / "submission/deck.csv").read_text().split()))
CARDS = {c["cardId"]: c for c in json.loads((ROOT / "official_cards/sdk_cards.json").read_text())}
ATTACKS = {a["attackId"]: a for a in json.loads((ROOT / "official_cards/sdk_attacks.json").read_text())}


def family(deck):
    found = []
    for name, signature in [("Grimmsnarl", {648}), ("Alakazam", {245, 743}), ("Dragapult", {121})]:
        if set(deck) & signature:
            found.append(name)
    return "+".join(found) if found else "Other"


def resolve(card_state, area, index, player):
    if area in (4, 5, 2, 3):
        key = {4: "active", 5: "bench", 2: "hand", 3: "discard"}[area]
        seq = card_state["players"][player].get(key) or []
        if index is not None and 0 <= index < len(seq):
            return seq[index]
    return None


def analyze(meta):
    path = ROOT / "replays" / f"episode-{meta['id']}-replay.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    ours = [a for a in meta["agents"] if a["submissionId"] == SUBMISSION]
    assert len(ours) == 1, meta["id"]
    seat = ours[0].get("index", 0)
    opponent = next(a for a in meta["agents"] if a.get("index", 0) != seat)
    assert data["info"]["EpisodeId"] == meta["id"]
    assert data["info"]["TeamNames"][seat] == "Ayanokoji Fan Club"
    assert data["rewards"][seat] == ours[0].get("reward", 0)
    frames = [v for step in data["steps"] for e in step for v in e.get("visualize", [])]
    assert len(frames[0]["action"][seat]) == 60
    assert collections.Counter(frames[0]["action"][seat]) == DECK
    enemy_deck = frames[0]["action"][1 - seat]
    result = {
        "episode_id": meta["id"], "date": meta["createTime"][:10], "seat": seat,
        "opponent": opponent["teamName"], "opponent_submission": opponent["submissionId"],
        "family": family(enemy_deck), "opponent_deck": enemy_deck,
        "reward": data["rewards"][seat], "statuses": data["statuses"],
        "deck_matches": True, "events": [], "decisions": [],
    }
    for fi, frame in enumerate(frames[1:], 1):
        obs = frame.get("obs") or {}
        before = obs.get("current") or {}
        select = obs.get("select") or {}
        turn = before.get("turn", frame["current"].get("turn"))
        acting = before.get("yourIndex")
        if before.get("firstPlayer", -1) >= 0:
            result["went_first"] = before["firstPlayer"] == seat
        options = select.get("option") or []
        picks = frame.get("selected") or []
        if acting is not None and select:
            for idx in picks:
                assert 0 <= idx < len(options), (meta["id"], fi, idx)
                option = options[idx]
                entry = {"frame": fi, "turn": turn, "seat": acting, "select_type": select.get("type"), "context": select.get("context"), "option": option}
                if select.get("type") == 0:
                    typ = option["type"]
                    card = None
                    if typ == 7:
                        card = resolve(before, 2, option.get("index"), acting)
                    elif typ == 10:
                        card = resolve(before, option.get("area"), option.get("index"), acting)
                    if card:
                        entry["card_id"] = card["id"]
                    if typ == 13:
                        active = (before["players"][acting].get("active") or [None])[0]
                        enemy = (before["players"][1 - acting].get("active") or [None])[0]
                        entry.update(active=active, enemy_active=enemy, attack_id=option.get("attackId"), legal_attacks=[o.get("attackId") for o in options if o["type"] == 13])
                    if typ == 12:
                        entry["active"] = (before["players"][acting].get("active") or [None])[0]
                    entry["stadium"] = (before.get("stadium") or [{}])[0].get("id")
                    entry["opponent_hand_count"] = before["players"][1 - acting]["handCount"]
                    entry["own_deck_count"] = before["players"][acting]["deckCount"]
                result["decisions"].append(entry)
        for log in frame.get("logs", []):
            event = dict(log, frame=fi, turn=turn, acting=acting)
            effect = select.get("effect") or select.get("contextCard")
            if effect:
                event["effect_card"] = effect.get("id")
                event["effect_owner"] = effect.get("playerIndex")
            event["stadium"] = (before.get("stadium") or [{}])[0].get("id")
            if log["type"] == "Play":
                event["opponent_hand_before"] = before["players"][1 - log["playerIndex"]]["handCount"]
                event["opponent_hand_after"] = frame["current"]["players"][1 - log["playerIndex"]]["handCount"]
            if log["type"] == "Attack":
                attacker = log["playerIndex"]
                event["attacker"] = (before["players"][attacker].get("active") or [None])[0]
                event["target"] = (before["players"][1 - attacker].get("active") or [None])[0]
                event["attacker_hand_count"] = before["players"][attacker]["handCount"]
            if log["type"] == "HpChange":
                for player in before.get("players", []):
                    for area in ("active", "bench"):
                        for p in player.get(area) or []:
                            if p and p.get("serial") == log.get("serial"):
                                event["target_area"] = area
                                event["hp_before"] = p["hp"]
            result["events"].append(event)
    result["result_events"] = [e for e in result["events"] if e["type"] == "Result"]
    result["final_turn"] = frames[-1]["current"]["turn"]
    result["final_prizes"] = [len(p["prize"]) for p in frames[-1]["current"]["players"]]
    return result


def summary(games):
    out = {"games": len(games), "wins": sum(g["reward"] == 1 for g in games), "losses": sum(g["reward"] == -1 for g in games), "draws": sum(g["reward"] == 0 for g in games)}
    if not games:
        return out
    out["opponents"] = dict(collections.Counter(g["opponent"] for g in games))
    out["first_player"] = {str(v): {"n": sum(g.get("went_first") == v for g in games), "w": sum(g.get("went_first") == v and g["reward"] == 1 for g in games)} for v in (True, False)}
    own_events = [(g, e) for g in games for e in g["events"] if e.get("playerIndex") == g["seat"]]
    own_decisions = [(g, d) for g in games for d in g["decisions"] if d["seat"] == g["seat"] and d["select_type"] == 0]
    out["attacks"] = dict(collections.Counter(ATTACKS[e["attackId"]]["name"] for g, e in own_events if e["type"] == "Attack"))
    out["attach_targets"] = dict(collections.Counter(CARDS[e["cardIdTarget"]]["name"] for g, e in own_events if e["type"] == "Attach"))
    out["attach_energy_target"] = dict(collections.Counter(f"{CARDS[e['cardId']]['name']} -> {CARDS[e['cardIdTarget']]['name']}" for g, e in own_events if e["type"] == "Attach"))
    out["plays"] = dict(collections.Counter(CARDS[e["cardId"]]["name"] for g, e in own_events if e["type"] == "Play"))
    out["abilities"] = dict(collections.Counter(CARDS[d["card_id"]]["name"] for g, d in own_decisions if d["option"]["type"] == 10 and d.get("card_id")))
    out["retreat_decisions"] = sum(d["option"]["type"] == 12 for g, d in own_decisions)
    out["jet_when_phantom_legal"] = sum(d.get("attack_id") == 153 and 154 in d.get("legal_attacks", []) for g, d in own_decisions)
    out["tower_replacements"] = dict(collections.Counter(str(e.get("stadium")) for g, e in own_events if e["type"] == "Play" and e["cardId"] == 1246))
    first_targets = []
    attack_presence = collections.Counter()
    play_presence = collections.Counter()
    ability_presence = collections.Counter()
    phantom_first = []
    for g in games:
        own = [e for e in g["events"] if e.get("playerIndex") == g["seat"]]
        attach = [e for e in own if e["type"] == "Attach"]
        if attach:
            first_targets.append(CARDS[attach[0]["cardIdTarget"]]["name"])
        attack_presence.update(set(ATTACKS[e["attackId"]]["name"] for e in own if e["type"] == "Attack"))
        play_presence.update(set(CARDS[e["cardId"]]["name"] for e in own if e["type"] == "Play"))
        ability_presence.update(set(CARDS[d["card_id"]]["name"] for d in g["decisions"] if d["seat"] == g["seat"] and d["select_type"] == 0 and d["option"]["type"] == 10 and d.get("card_id")))
        phantom = [e for e in own if e["type"] == "Attack" and e["attackId"] == 154]
        if phantom:
            phantom_first.append((phantom[0]["turn"] + 1) // 2)
    out["first_attach"] = dict(collections.Counter(first_targets))
    out["games_using_attack"] = dict(attack_presence)
    out["games_playing_card"] = dict(play_presence)
    out["games_using_ability"] = dict(ability_presence)
    out["first_phantom_own_turns"] = dict(collections.Counter(phantom_first))
    out["median_first_phantom_own_turn"] = statistics.median(phantom_first) if phantom_first else None
    out["result_reasons"] = dict(collections.Counter((str(e.get("reason")) + ":" + ("win" if g["reward"] == 1 else "loss")) for g in games for e in g["result_events"]))
    return out


def main():
    metadata = json.loads((ROOT / "submission_55562381_episodes.json").read_text())
    games = []
    for meta in metadata:
        result = analyze(meta)
        if result:
            games.append(result)
    (ROOT / "parsed_games.json").write_text(json.dumps(games, ensure_ascii=False))
    summaries = {}
    for date in ["2026-08-30", "2026-08-31", "both"]:
        for fam in ["all", "Grimmsnarl", "Alakazam", "Dragapult", "Other"]:
            subset = [g for g in games if (date == "both" or g["date"] == date) and (fam == "all" or g["family"] == fam)]
            summaries[f"{date}/{fam}"] = summary(subset)
    (ROOT / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2))
    with (ROOT / "game_results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["episode_id", "date", "seat", "opponent", "opponent_submission", "family", "reward", "went_first", "final_turn"])
        writer.writeheader()
        writer.writerows({k: g.get(k) for k in writer.fieldnames} for g in games)
    print(json.dumps({k: {q: v[q] for q in ["games", "wins", "losses", "draws"]} for k, v in summaries.items()}, indent=2))


if __name__ == "__main__":
    main()
