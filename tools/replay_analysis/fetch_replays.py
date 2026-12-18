import argparse
import collections
import json
import pathlib
import time

from kaggle.api.kaggle_api_extended import KaggleApi


ROOT = pathlib.Path(__file__).resolve().parent
SUBMISSION = 55562381


def fetch_episode(episode):
    path = ROOT / "replays" / f"episode-{episode['id']}-replay.json"
    if path.exists():
        return episode["id"], "cached"
    for attempt in range(3):
        try:
            time.sleep(2)
            api = KaggleApi()
            api.authenticate()
            api.competition_episode_replay(episode["id"], str(path.parent), quiet=True)
            json.loads(path.read_text())
            return episode["id"], "downloaded"
        except Exception as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) == 429:
                return episode["id"], "rate_limited"
            if attempt == 2:
                return episode["id"], str(exc)
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", nargs="*", default=["2026-08-30", "2026-08-31"])
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    api = KaggleApi()
    api.authenticate()
    meta = ROOT / "submission_55562381_episodes.json"
    if meta.exists():
        episodes = json.loads(meta.read_text())
    else:
        episodes = [x.to_dict() for x in api.competition_list_episodes(SUBMISSION)]
        meta.write_text(json.dumps(episodes, indent=2))
    print("Episode metadata", len(episodes), flush=True)
    print("By date", dict(collections.Counter(e["createTime"][:10] for e in episodes)), flush=True)
    print("All listed rewards", dict(collections.Counter(a.get("reward") for e in episodes for a in e["agents"] if a["submissionId"] == SUBMISSION)), flush=True)
    selected = [e for e in episodes if e["createTime"][:10] in args.dates]
    print("Selected", len(selected), "dates", args.dates, flush=True)
    (ROOT / "selected_episodes.json").write_text(json.dumps(selected, indent=2))
    if args.metadata_only:
        return
    (ROOT / "replays").mkdir(exist_ok=True)
    results = []
    for i, episode in enumerate(selected, 1):
        result = fetch_episode(episode)
        results.append(result)
        if result[1] == "rate_limited":
            print("Rate limit remains; stopping downloads", flush=True)
            break
        if i % 10 == 0 or i == len(selected):
            print("Fetched", i, "/", len(selected), result, flush=True)
    (ROOT / "download_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
