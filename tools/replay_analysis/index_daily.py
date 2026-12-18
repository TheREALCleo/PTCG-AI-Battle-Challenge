import json
import pathlib

from kaggle.api.kaggle_api_extended import KaggleApi

root = pathlib.Path(__file__).resolve().parent
api = KaggleApi()
api.authenticate()
files = []
token = None
while True:
    response = api.dataset_list_files("kaggle/pokemon-tcg-ai-battle-episodes-2026-08-30", page_token=token, page_size=200)
    files.extend(x.to_dict() for x in response.files)
    print("Indexed", len(files), flush=True)
    token = response.next_page_token
    if not token:
        break
(root / "daily_2026-08-30_files.json").write_text(json.dumps(files, indent=2))
ids = {int(x["name"].split(".")[0]) for x in files if x["name"].endswith(".json") and x["name"].split(".")[0].isdigit()}
episodes = json.loads((root / "submission_55562381_episodes.json").read_text())
matches = [e["id"] for e in episodes if e["id"] in ids]
print("Final submission games in latest export", len(matches), matches, flush=True)
(root / "latest_export_own_ids.json").write_text(json.dumps(matches))
