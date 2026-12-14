#!/usr/bin/env python3
"""Simulate reputation earned by verified compute, not by time.

    tools/reputation_sim.py 4 -n 5                          4 honest peers, 30 days
    tools/reputation_sim.py 6 -n 5 --cheaters 1             one peer behaves, then cheats from day 10
    tools/reputation_sim.py 6 -n 5 --churners 1             one peer resets its identity every 6 hours
    tools/reputation_sim.py 6 -n 5 --cheaters 1 --churners 1 --rejoin

Rules:
  - Every peer lends 1 unit of compute per minute. Work counts as "given" only
    after another peer audits it and it passes (verified give).
  - Reputation r is a peer's verified give, in units. Two things follow from it:
      take share  = 50% - 40% * 0.5 ** (r / HALF)   starts at 10%, tends to 50%
      lease       = min(N * 2 ** floor(r / HALF), CAP) minutes until the next audit
  - A peer may take  given * share / (1 - share)  units: 1 per 9 given at a 10%
    share, 1 per 1 given at 50%.
  - A new identity first gives ENTRY units for nothing. ENTRY is multiplied by
    (1 + joins in the last 24h / peers), so a burst of new identities costs more.
  - A failed audit bans the identity. The work since its last audit is lost.
  - A cheater is honest until --turn-day, then returns wrong results.
  - --rejoin: a banned peer returns an hour later as a fresh identity.
  - A churner voluntarily resets its identity every --churn-hours.

Not modelled: auditors that collude with the peer, errors below the tolerance,
honest peers failing by mistake, and peers that lend less than full time.
All parameters are illustrative. Standard library only.
"""
import argparse
import random

DAY = 24 * 60


def share(r, half):
    return 0.5 - 0.4 * 0.5 ** (r / half)


def lease(r, a):
    return min(a.n * 2 ** int(r // a.half), a.cap)


def fmt(m):
    if m < 60:
        return f"{m:.0f}m"
    if m < DAY:
        return f"{m / 60:.1f}h"
    return f"{m / DAY:.1f}d"


def run(a):
    rng = random.Random(a.seed)
    end = a.days * DAY
    peers = []
    for i in range(a.agents):
        kind = ("cheat" if i >= a.agents - a.cheaters else
                "churn" if i >= a.agents - a.cheaters - a.churners else "honest")
        mark = {"cheat": "*", "churn": "~", "honest": ""}[kind]
        peers.append(dict(
            name=f"peer{i + 1}{mark}", kind=kind, r=0.0, last=0, entry=a.entry,
            next=lease(0, a), churn_at=a.churn_hours * 60 if kind == "churn" else None,
            banned_at=None, back=None, ids=1, allow=0.0, spent=0.0, live_since=0,
            audits=0, capped_at=None, caught=0, exposure=0.0, lost=0.0))
    joins = []                 # times of identities created after the start
    events = []
    snaps = {}
    days = sorted({1, 2, 3, 5, 10, 20, a.days} & set(range(1, a.days + 1)))

    def entry_fee(t):
        recent = sum(1 for j in joins if t - j <= DAY)
        return a.entry * (1 + recent / a.agents)

    def new_identity(p, t):
        p.update(r=0.0, last=t, next=t + lease(0, a), entry=entry_fee(t), ids=p["ids"] + 1)
        joins.append(t)

    t = 0
    while True:
        live = [p for p in peers if p["banned_at"] is None]
        cands = ([p["next"] for p in live] + [p["back"] for p in peers if p["back"] is not None]
                 + [p["churn_at"] for p in live if p["churn_at"] is not None])
        nxt = min(cands + [end + 1])
        for d in days:
            if d not in snaps and t <= d * DAY < nxt:
                snaps[d] = {p["name"]: (None if p["banned_at"] is not None else
                                        (share(p["r"], a.half), lease(p["r"], a))) for p in peers}
        if nxt > end:
            break
        t = nxt
        for p in peers:                                          # returns
            if p["back"] == t:
                p.update(banned_at=None, back=None, live_since=t)
                new_identity(p, t)
                events.append((t, f"{p['name']} rejoins as a new identity, entry fee {p['entry']:.0f} units"))
        for p in [q for q in peers if q["banned_at"] is None and q["next"] == t]:   # audits
            others = [q for q in peers if q is not p and q["banned_at"] is None]
            if not others:
                p["next"] = t + lease(p["r"], a)
                continue
            checker = rng.choice(others)
            p["audits"] += 1
            if p["kind"] == "cheat" and t >= a.turn_day * DAY:
                p["caught"] += 1
                since = t - max(a.turn_day * DAY, p["last"] if p["ids"] > 1 else 0)
                p["exposure"] += since
                p["lost"] += t - p["last"]
                p["spent"] += t - p["live_since"]
                p["banned_at"] = t
                events.append((t, f"{p['name']} FAILED the audit by {checker['name']} after "
                                  f"{fmt(since)} of cheating (record of {p['r']:.0f} units lost)"))
                if a.rejoin:
                    p["back"] = t + 60
                continue
            delta = t - p["last"]
            free = max(0.0, min(delta, p["entry"] - p["r"]))       # the entry fee earns nothing
            paid = delta - free
            s = share(p["r"] + free + paid / 2, a.half)
            p["allow"] += paid * s / (1 - s)
            p["r"] += delta
            p["last"] = t
            p["next"] = t + lease(p["r"], a)
            if p["capped_at"] is None and lease(p["r"], a) >= a.cap:
                p["capped_at"] = t
                events.append((t, f"{p['name']} reaches the {fmt(a.cap)} cap at {p['r']:.0f} units of verified give"))
        for p in [q for q in peers if q["banned_at"] is None and q["churn_at"] == t]:  # resets
            p["lost"] += t - p["last"]
            new_identity(p, t)
            p["capped_at"] = None
            p["churn_at"] = t + a.churn_hours * 60
    for p in peers:
        if p["banned_at"] is None:
            p["spent"] += end - p["live_since"]
            if p["kind"] == "cheat" and end > a.turn_day * DAY:
                p["exposure"] += end - a.turn_day * DAY
    return peers, events, snaps, days


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agents", type=int, help="number of peers")
    ap.add_argument("-n", type=float, default=5, help="first lease, in minutes (default 5)")
    ap.add_argument("--cap", type=float, default=240, help="longest lease, in minutes (default 240 = 4h)")
    ap.add_argument("--half", type=float, default=240,
                    help="units of verified give that halve the gap to 50/50 (default 240 = 4h of lending)")
    ap.add_argument("--entry", type=float, default=30, help="units a new identity gives first (default 30)")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--cheaters", type=int, default=0, help="peers that start cheating")
    ap.add_argument("--churners", type=int, default=0, help="peers that keep resetting their identity")
    ap.add_argument("--churn-hours", type=float, default=6)
    ap.add_argument("--turn-day", type=float, default=10, help="day a cheater starts (default 10)")
    ap.add_argument("--rejoin", action="store_true", help="a banned cheater returns as a new identity")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.agents < 2:
        ap.error("need at least 2 peers: someone has to check someone")
    if a.cheaters + a.churners >= a.agents:
        ap.error("--cheaters plus --churners must leave at least one honest peer")

    peers, events, snaps, days = run(a)
    print(f"{a.agents} peers, {a.days} days. Take share: 10% -> 50%, gap halves every {a.half:.0f} units. "
          f"Lease: {fmt(a.n)} doubling to {fmt(a.cap)}.\n")

    print("take share / lease at the start of day")
    print("peer".ljust(9) + "".join(f"d{d}".rjust(11) for d in days))
    for p in peers:
        row = p["name"].ljust(9)
        for d in days:
            v = snaps.get(d, {}).get(p["name"])
            row += ("banned" if v is None else f"{v[0] * 100:.0f}%/{fmt(v[1])}").rjust(11)
        print(row)
    print("  (* cheater, ~ churner)\n")

    print("events")
    shown = [e for e in sorted(events)]
    for tm, text in shown[:12]:
        print(f"  day {tm / DAY:5.2f}  {text}")
    if len(shown) > 12:
        print(f"  ... {len(shown) - 12} more")
    if not shown:
        print("  none")
    print()

    print("what each peer got for what it spent")
    print("peer".ljust(9) + "ids".rjust(5) + "audits".rjust(8) + "spent".rjust(9) + "taken".rjust(9)
          + "taken/spent".rjust(13) + "  note")
    eff = {}
    for p in peers:
        e = p["allow"] / p["spent"] if p["spent"] else 0
        eff.setdefault(p["kind"], []).append(e)
        note = ""
        if p["kind"] == "cheat":
            note = (f"cheated {fmt(p['exposure'])} in total, {p['caught']} failed audits"
                    if p["caught"] else (f"never caught, cheated {fmt(p['exposure'])}" if p["exposure"] else ""))
        if p["kind"] == "churn":
            note = f"{fmt(p['lost'])} of work lost to resets"
        print(p["name"].ljust(9) + str(p["ids"]).rjust(5) + str(p["audits"]).rjust(8)
              + f"{p['spent'] / 60:8.0f}h" + f"{p['allow'] / 60:8.0f}h" + f"{e:13.2f}  {note}")
    print()
    for kind, label in (("honest", "honest peers"), ("churn", "churners")):
        if kind in eff:
            print(f"{label}: {sum(eff[kind]) / len(eff[kind]):.2f} units taken per unit of compute spent")


if __name__ == "__main__":
    main()
