"""
Pull every raw input.

Three sources, all reachable over plain HTTPS:

  1. the fight archive  -- a ufcstats scrape keyed on stable fighter ids, and
     including PRIDE / Strikeforce / WEC / Invicta cards
  2. the stats mirror   -- a second ufcstats scrape, usually a week or two
     fresher; topup.py merges its new events into the archive
  3. historical odds    -- moneylines back to 2010, used ONLY as a scoreboard,
     never as a model input

ufcstats.com itself sits behind a JavaScript browser check and is not directly
reachable here. If you ever want same-day results, drive it with Playwright,
cache every page to disk, and rate limit to roughly one request per 1.5s.
"""
from __future__ import annotations
import os
import urllib.request

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

SOURCES = {
    "ufc-master.csv":
        "https://raw.githubusercontent.com/shortlikeafox/ultimate_ufc_dataset/main/ufc-master.csv",
    "ufc_event_details.csv":
        "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main/ufc_event_details.csv",
    "ufc_fight_results.csv":
        "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main/ufc_fight_results.csv",
    "ufc_fight_stats.csv":
        "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main/ufc_fight_stats.csv",
    "ufc_fighter_tott.csv":
        "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main/ufc_fighter_tott.csv",
}

# event.csv / fight.csv / round.csv / fighter.csv / fighter_bonus.csv come from
# a separate archive that is not in this repo; put them in data/raw/ and they are reused.
ARCHIVE = ["event.csv", "fight.csv", "round.csv", "fighter.csv", "fighter_bonus.csv"]


def main():
    os.makedirs(RAW, exist_ok=True)
    for name, url in SOURCES.items():
        dest = os.path.join(RAW, name)
        print(f"  fetching {name} ...", end=" ", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=240) as r, open(dest, "wb") as fh:
                fh.write(r.read())
            print(f"{os.path.getsize(dest):,} bytes")
        except Exception as e:
            print(f"FAILED ({e}) -- keeping the existing copy")
    missing = [f for f in ARCHIVE if not os.path.exists(os.path.join(RAW, f))]
    if missing:
        print(f"\n  NOTE: archive files missing from data/raw/: {missing}")
        print("  These are not fetchable; keep the originals in place.")


if __name__ == "__main__":
    main()
