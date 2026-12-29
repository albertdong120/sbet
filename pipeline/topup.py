"""
Merge the ufcstats mirror into the raw archive.

    python pipeline/topup.py            append every fight the archive is missing
    python pipeline/topup.py --check    replay the converter over fights the
                                        archive already has and diff the result

The archive (event/fight/round/fighter/fighter_bonus.csv) is a one-off scrape.
The mirror that fetch.py downloads is fresher, but nothing used to read it, so
the model's view of every fighter was frozen at the day of the scrape no matter
how often refresh.py ran.

Rules:
  * append only. Existing rows are never rewritten, and rerunning adds nothing.
  * everything keys on the ufcstats ids in the mirror's URLs.
  * the mirror's bouts carry NAMES, not fighter ids. Names resolve by exact
    match, then by the explicit ALIASES table -- never by similarity. Anything
    left over stops the run before a byte is written: a wrong guess here merges
    two careers, which is the bug fighter ids exist to prevent.
"""
from __future__ import annotations
import csv, io, os, re, sys
from collections import Counter, defaultdict
from datetime import datetime

from parse import parse_weightclass

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
BONUSES = os.path.join(HERE, "bonus_awards.csv")

# Bout-sheet name -> ufcstats fighter id, where the profile uses another name.
ALIASES = {
    "Cam Nelson": "34d4cae19105eb68",             # Cameron Nelson
    "Nick Galanti": "8988705468d04ef7",           # Nicholas Galanti
    "Matthieu Letho-Duclos": "ec322adbabbfa6e7",  # Matthieu Duclos
    "Ilimbek Akylbek": "130b65b53f30f33c",        # Ilimbek Akylbek Uulu
    "Mahammadali Osmanli": "2bbdbc925f4323ac",    # Mehemmedeli Osmanli
    "Hector Santiago": "8e4902b4a8045070",        # Hector de Sousa Santiago
    "Sean King III": "41523699f37d400c",          # Sean King
    "Tina Black": "a1a91dbf41a029c4",             # formerly Valesca Machado
    "Patricio Pitbull": "98a58c26c5b1ed17",       # Patricio Freire
    "Joe Kropschot": "8a81a0707350c4a8",          # Joseph Kropschot
    "Zach Reese": "23dec7c47cb418f8",             # Zachary Reese
    "Waldo Cortes Acosta": "fc08099550072fe4",    # Waldo Cortes-Acosta
    "Jose Montanha": "1f8cd7634e8286ff",           # the archive files another man under his mirror id
    # The mirror has no profile for him yet, so this id is a placeholder. When
    # his real one appears, replace it here AND in data/raw.
    "John Mitchell": "local-john-mitchell",
}
# Bios for fighters the mirror has no profile for. (CBS Sports / Tapology)
MANUAL_BIOS = {
    "local-john-mitchell": dict(fighter_name="John Mitchell", height="5' 11\"",
                                weight_lbs="155", reach_inches="75", dob="1995-07-21"),
}
# "UFC BMF Title Bout" names no division. The archive files BMF bouts under
# their real weight class with title_fight=0; so do we.
BMF_DIVISION = {"fc11508eb5ae83b0": "Lightweight"}     # Oliveira-Lopes, UFC 335

RESULT = {"W/L": "win", "L/W": "win", "D/D": "draw", "NC/NC": "no_contest"}
PAIRS = [("SIG.STR.", "sig_{}"), ("TOTAL STR.", "total_str_{}"), ("TD", "td_{}")]
ZONES = [("HEAD", "head"), ("BODY", "body"), ("LEG", "leg"),
         ("DISTANCE", "distance"), ("CLINCH", "clinch"), ("GROUND", "ground")]


def sp(s) -> str:
    return " ".join(str(s or "").split())


def uid(url) -> str:
    return str(url).strip().rstrip("/").split("/")[-1]


def rows(name):
    with open(os.path.join(RAW, name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def header(name):
    with open(os.path.join(RAW, name), newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh))


def whole(s) -> str:
    s = sp(s)
    return str(int(float(s))) if s not in ("", "--", "---") else ""


def of(s):
    m = re.match(r"^(\d+) of (\d+)$", sp(s))
    return (m.group(1), m.group(2)) if m else ("", "")


def split_bout(b):
    return [sp(x) for x in re.split(r"\s+vs\.\s+", sp(b))]


class Mirror:
    def __init__(self):
        self.events = {sp(r["EVENT"]): r for r in rows("ufc_event_details.csv")}
        self.fights = rows("ufc_fight_results.csv")
        self.profiles = {uid(r["URL"]): r for r in rows("ufc_fighter_tott.csv")}
        self.known = {r["fighter_id"]: r for r in rows("fighter.csv")}
        self.stats = defaultdict(list)
        for r in rows("ufc_fight_stats.csv"):
            if sp(r["FIGHTER"]):
                self.stats[(sp(r["EVENT"]), sp(r["BOUT"]))].append(r)
        self.by_name = defaultdict(set)
        for i, r in self.profiles.items():
            self.by_name[sp(r["FIGHTER"])].add(i)
        for i, r in self.known.items():
            self.by_name[sp(r["fighter_name"])].add(i)

    def weight(self, i):
        w = (self.known[i]["weight_lbs"] if i in self.known
             else self.profiles[i]["WEIGHT"].replace("lbs.", ""))
        try:
            return float(w)
        except ValueError:
            return None

    def resolve(self, name, limit):
        """One id, or None. Shared names are split on listed weight only when
        exactly one of them is a match for the division."""
        if name in ALIASES:
            return ALIASES[name]
        ids = self.by_name.get(name, set())
        if len(ids) > 1:
            ids = {i for i in ids if self.weight(i) == limit}
        return next(iter(ids)) if len(ids) == 1 else None


def weight_class(raw, fid):
    """-> (archive-style weight class, title flag)"""
    s = sp(raw)
    if "BMF" in s:
        return BMF_DIVISION.get(fid), "0"
    title = "1" if "Title" in s or "Championship" in s else "0"
    for junk in ("UFC ", "Interim ", "Title", "Championship", "Bout"):
        s = s.replace(junk, "")
    return sp(s), title


def convert_fight(r, a, b, event_id):
    fid = uid(r["URL"])
    wc, title = weight_class(r["WEIGHTCLASS"], fid)
    out = sp(r["OUTCOME"])
    return {"event_id": event_id, "fight_id": fid, "weight_class": wc,
            "title_fight": title, "r_id": a, "b_id": b,
            "winner_id": {"W/L": a, "L/W": b}.get(out, ""),
            "result_status": RESULT[out], "method": sp(r["METHOD"]),
            "round": whole(r["ROUND"]), "time": sp(r["TIME"]),
            "time_format": sp(r["TIME FORMAT"]), "referee": sp(r["REFEREE"]),
            "details": sp(r["DETAILS"])}


def convert_rounds(stat_rows, fid, a, b, name_a, name_b):
    """Two mirror rows per round (one per fighter) -> one wide archive row."""
    grid = defaultdict(dict)
    for s in stat_rows:
        n = sp(s["FIGHTER"])
        side = "r" if n == name_a else "b" if n == name_b else None
        if side is None:
            raise SystemExit(f"stats for {n!r} do not belong to {name_a} vs {name_b}")
        rn = int(re.search(r"\d+", s["ROUND"]).group())
        if side in grid[rn]:
            raise SystemExit(f"two stat rows for {n}, round {rn}, fight {fid}")
        grid[rn][side] = s
    out = []
    for rn in sorted(grid):
        if len(grid[rn]) != 2:
            raise SystemExit(f"round {rn} of {name_a} vs {name_b} is missing a fighter")
        row = {"fight_id": fid, "round_no": str(rn), "r_id": a, "b_id": b}
        for side, s in grid[rn].items():
            row[f"{side}_kd"] = whole(s["KD"])
            row[f"{side}_sub_att"] = whole(s["SUB.ATT"])
            row[f"{side}_rev"] = whole(s["REV."])
            c = sp(s["CTRL"])
            row[f"{side}_ctrl"] = c if ":" in c else ""
            for src, dst in PAIRS:
                l, t = of(s[src])
                good = "success" if src == "TD" else "landed"
                row[f"{side}_" + dst.format(good)] = l
                row[f"{side}_" + dst.format("atmp")] = t
            for src, z in ZONES:
                l, t = of(s[src])
                row[f"{side}_sig_str_landed_{z}"] = l
                row[f"{side}_sig_str_atmp_{z}"] = t
        out.append(row)
    return out


def convert_fighter(i, m: Mirror):
    if i in MANUAL_BIOS:
        return {"fighter_id": i, **MANUAL_BIOS[i]}
    p = m.profiles[i]
    v = lambda k: "" if sp(p[k]) in ("--", "") else sp(p[k])
    dob = v("DOB")
    return {"fighter_id": i, "fighter_name": sp(p["FIGHTER"]), "height": v("HEIGHT"),
            "weight_lbs": v("WEIGHT").replace(" lbs.", ""),
            "reach_inches": v("REACH").replace('"', ""), "stance": v("STANCE"),
            "dob": datetime.strptime(dob, "%b %d, %Y").date().isoformat() if dob else ""}


def bonus_rows(new_fights, event_of):
    """Awards from bonus_awards.csv, which is typed in: the mirror has none."""
    with open(BONUSES, newline="", encoding="utf-8") as fh:
        awards = list(csv.DictReader(fh))
    where = {(ev, n): fid for fid, (ev, names) in event_of.items() for n in names}
    events = {ev for ev, _ in event_of.values()}
    got, bad = [], []
    for w in awards:
        if w["event"] not in events:
            continue
        fid = where.get((w["event"], w["fighter"]))
        if fid is None:
            bad.append(f"{w['event']}: {w['fighter']}")
        elif (fid, w["bonus_type"]) not in got:
            got.append((fid, w["bonus_type"]))
    if bad:
        raise SystemExit("bonus_awards.csv names nobody on the card: " + "; ".join(bad))
    for ev in sorted(events - {w["event"] for w in awards}):
        print(f"  WARNING: no bonuses recorded for {ev}; add them to bonus_awards.csv "
              f"BEFORE topping up, or its fighters' bonus rates read low")
    return [{"fight_id": f, "bonus_type": t} for f, t in got]


def append(name, new):
    if not new:
        return
    cols = header(name)
    stray = set().union(*new) - set(cols)
    if stray:
        raise SystemExit(f"{name}: unknown columns {stray}")
    buf = io.StringIO()
    w = csv.DictWriter(buf, cols, restval="", lineterminator="\r\n")
    w.writerows(new)
    with open(os.path.join(RAW, name), "a", newline="", encoding="utf-8") as fh:
        fh.write(buf.getvalue())


def build():
    m = Mirror()
    have_f = {r["fight_id"] for r in rows("fight.csv")}
    have_e = {r["event_id"] for r in rows("event.csv")}
    events, fights, rounds, fighters, event_of, problems = {}, [], [], {}, {}, []

    for r in m.fights:
        fid = uid(r["URL"])
        if fid in have_f:
            continue
        ev = sp(r["EVENT"])
        e = m.events.get(ev)
        if e is None:
            problems.append(f"no event record for {ev}"); continue
        eid = uid(e["URL"])
        wc, _ = weight_class(r["WEIGHTCLASS"], fid)
        info = parse_weightclass(wc)
        if wc is None or not (info["division"] or info["is_catchweight"] or info["is_openweight"]):
            problems.append(f"{fid}: no division in {r['WEIGHTCLASS']!r}"); continue
        if sp(r["OUTCOME"]) not in RESULT:
            problems.append(f"{fid}: outcome {r['OUTCOME']!r}"); continue
        names = split_bout(r["BOUT"])
        ids = [m.resolve(n, info["div_limit"]) for n in names]
        for n, i in zip(names, ids):
            if i is None:
                problems.append(f"cannot resolve {n!r} ({ev}, {wc}); candidates "
                                f"{sorted(m.by_name.get(n, []))} -- add to ALIASES")
            elif i not in m.known:
                fighters[i] = convert_fighter(i, m)
        if None in ids:
            continue
        stats = m.stats.get((ev, sp(r["BOUT"])), [])
        if not stats:
            print(f"  WARNING: no round stats for {r['BOUT']} ({ev})")
        if eid not in have_e:
            events[eid] = {"event_id": eid, "event_name": ev,
                           "date": datetime.strptime(sp(e["DATE"]), "%B %d, %Y").date().isoformat(),
                           "location": sp(e["LOCATION"])}
        fights.append(convert_fight(r, *ids, eid))
        rounds += convert_rounds(stats, fid, *ids, *names)
        event_of[fid] = (ev, names)

    if problems:
        raise SystemExit("topup stopped, nothing written:\n  " + "\n  ".join(problems))
    bonuses = bonus_rows(fights, event_of)

    append("event.csv", list(events.values()))
    append("fighter.csv", list(fighters.values()))
    append("round.csv", rounds)
    append("fighter_bonus.csv", bonuses)
    append("fight.csv", fights)          # last: it is what marks a fight as done
    print(f"  topup: +{len(events)} events, +{len(fights)} fights, +{len(rounds)} rounds, "
          f"+{len(fighters)} fighters, +{len(bonuses)} bonuses")
    return len(fights)


def check():
    """The converter against ground truth: fights present in both sources."""
    m = Mirror()
    arch = {r["fight_id"]: r for r in rows("fight.csv")}
    ar = defaultdict(dict)
    for r in rows("round.csv"):
        ar[r["fight_id"]][r["round_no"]] = r
    diff, eg, n, nr = Counter(), {}, 0, 0
    for r in m.fights:
        fid = uid(r["URL"])
        q = arch.get(fid)
        if q is None:
            continue
        n += 1
        eid = uid(m.events[sp(r["EVENT"])]["URL"]) if sp(r["EVENT"]) in m.events else ""
        names = split_bout(r["BOUT"])
        limit = parse_weightclass(q["weight_class"])["div_limit"]
        for nm, want in zip(names, (q["r_id"], q["b_id"])):
            got = m.resolve(nm, limit)
            if got != want:
                k = "name unresolved" if got is None else "name WRONG ID"
                diff[k] += 1; eg.setdefault(k, (nm, got, want))
        for k, v in convert_fight(r, q["r_id"], q["b_id"], eid).items():
            if k != "details" and sp(q[k]) != sp(v):
                diff[f"fight.{k}"] += 1; eg.setdefault(f"fight.{k}", (fid, q[k], v))
        try:
            conv = convert_rounds(m.stats.get((sp(r["EVENT"]), sp(r["BOUT"])), []),
                                  fid, q["r_id"], q["b_id"], *names)
        except SystemExit as e:         # e.g. the same pair met twice in one night
            diff["rounds refused"] += 1; eg.setdefault("rounds refused", str(e)); continue
        for row in conv:
            old = ar[fid].get(row["round_no"])
            if old is None:
                diff["round absent from archive"] += 1; continue
            nr += 1
            for k in old:
                if whole(old[k]) != whole(row.get(k)) if k[2:] not in ("id", "ctrl") and k != "fight_id" \
                        else sp(old[k]) != sp(row.get(k)):
                    diff[f"round.{k}"] += 1; eg.setdefault(f"round.{k}", (fid, old[k], row.get(k)))
    print(f"replayed {n:,} fights and {nr:,} rounds")
    for k, v in diff.most_common():
        print(f"  {k:<32}{v:>6}   e.g. {eg.get(k)}")


if __name__ == "__main__":
    check() if "--check" in sys.argv else build()
