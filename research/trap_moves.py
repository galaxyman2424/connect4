"""Do the nets set traps?  Which moves are hard for the opponent to answer?  (2026-12-01)

    python -m research.trap_moves                                   # big_o100 (nets vs nets vs Pons)
    python -m research.trap_moves --run top8_o100_mcts_fixed        # field with weaker bots
    python -m research.trap_moves --run big_o100 --min-ply 14 --max-games 200   # quick look

Every position in the games is solved with Pons' weak solver (win / draw / loss per column;
same cache as research.arena_vs_pons, ~/.cache/c4_weak_solver_cache.json).  So is every
position the mover COULD have reached with another safe move, so we know how many safe
replies each of its options would have left the opponent.

Per move of bot B from a DRAWN or a LOST position (from a won position the opponent is lost
and can't go wrong any more), reported separately for the two states:
  options      B's safe moves (moves that keep the game-theoretic value; in a lost
               position every legal move)
  opp_safe     how many safe replies the opponent has after B's move
  trap choice  B had >= 2 safe moves that leave the opponent DIFFERENT numbers of safe
               replies, and B picked one with the fewest
  quiet only   the opponent has exactly one safe reply and it is not a 1-ply tactic
               (not an immediate win, and there is no immediate threat to block): the
               hardest kind of reply to find, because nothing on the board points to it

Per opponent turn (opponent not already lost): did it make a result-changing mistake?
Error rates by what the previous move left it (quiet only move / tactical only move /
2 safe / 3+ safe) show whether "few safe replies" and "quiet" really are harder.

Openings: the 2-4 ply random openings are NOT balanced; many are already won for one side.
Each is played with both colours, so this cancels in the score (par = 0.5), but such games
only measure who converts or who gets gifted.  The script reports the split and every bot's
score by starting state (won / drawn / lost for that bot).

Writes experiments/results/research/trap_moves_<run>.json and prints a summary.
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from collections import defaultdict  # noqa: E402

from .arena_analysis import (_load_cache, lookup, load_games, log, players_of,  # noqa: E402
                             score_of, sign, solve_positions)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARENA = os.path.join(ROOT, "experiments", "results", "arena")
OUTDIR = os.path.join(ROOT, "experiments", "results", "research")
CACHE = os.path.expanduser("~/.cache/c4_weak_solver_cache.json")
PONS = "pons_perfect"
BUCKETS = ("quiet_only", "tactical_only", "two_safe", "three_plus")


# ------------------------------------------------------------------ board helpers (1-ply tactics)
def _grid(moves):
    """6x7 grid of 0/1/2 (player who made ply 1 = 1), heights."""
    g = [[0] * 7 for _ in range(6)]
    h = [0] * 7
    for i, ch in enumerate(moves):
        c = int(ch) - 1
        g[h[c]][c] = 1 + (i % 2)
        h[c] += 1
    return g, h


def _wins_at(g, r, c, p):
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            rr, cc = r + s * dr, c + s * dc
            while 0 <= rr < 6 and 0 <= cc < 7 and g[rr][cc] == p:
                n += 1
                rr += s * dr
                cc += s * dc
        if n >= 4:
            return True
    return False


def tactical_columns(moves):
    """Columns the side to move is pushed to by 1-ply tactics: its immediate wins, else the
    opponent's immediate wins it must block.  Empty set = a 'quiet' position."""
    g, h = _grid(moves)
    me = 1 + (len(moves) % 2)
    opp = 3 - me
    legal = [c for c in range(7) if h[c] < 6]
    win = {c for c in legal if _wins_at(g, h[c], c, me)}
    if win:
        return win
    return {c for c in legal if _wins_at(g, h[c], c, opp)}


# ------------------------------------------------------------------ analysis
def child(moves, c):
    return moves + str(c + 1)


def is_terminal_after(moves, c):
    g, h = _grid(moves)
    return _wins_at(g, h[c], c, 1 + (len(moves) % 2)) or len(moves) + 1 == 42


def safe_cols(sc):
    signs = [sign(v) if v is not None else None for v in sc]
    best = max(s for s in signs if s is not None)
    return best, [c for c in range(7) if signs[c] == best]


def needed_positions(games, min_ply):
    need = set()
    for g in games:
        m = g["moves"]
        for i in range(max(len(g["opening"]), min_ply), g["plies"]):
            p = m[:i]
            need.add(p)
    return need


def alt_positions(games, cache, min_ply):
    """Children of every safe alternative (to count the replies each option leaves)."""
    need = set()
    for g in games:
        m = g["moves"]
        for i in range(max(len(g["opening"]), min_ply), g["plies"]):
            sc = lookup(cache, m[:i])
            if sc is None:
                continue
            best, safe = safe_cols(sc)
            if best > 0 or len(safe) < 2:        # won: the opponent can't go wrong any more
                continue
            for c in safe:
                if not is_terminal_after(m[:i], c):
                    need.add(child(m[:i], c))
    return need


def opp_reply_info(cache, pos_after):
    """(number of opponent safe replies, opponent's value, quiet?) after a move; None if unsolved."""
    sc = lookup(cache, pos_after)
    if sc is None:
        return None
    best, safe = safe_cols(sc)
    quiet = len(safe) == 1 and safe[0] not in tactical_columns(pos_after)
    return len(safe), best, quiet


def bucket(n_safe, quiet):
    if n_safe == 1:
        return "quiet_only" if quiet else "tactical_only"
    return "two_safe" if n_safe == 2 else "three_plus"


STATES = {0: "drawn", -1: "lost"}         # mover's state; in won positions the opponent can't err


def analyse(games, cache, min_ply, n_examples):
    bots = sorted({b for g in games for b in (g["a"], g["b"])})
    own = {b: [0, 0] for b in bots}                                 # [errors, turns not lost]
    st = {b: {s: defaultdict(float) for s in STATES.values()} for b in bots}
    left = {b: {s: defaultdict(int) for s in STATES.values()} for b in bots}
    after = {b: {s: defaultdict(lambda: [0, 0]) for s in STATES.values()} for b in bots}  # opp [err, turns]
    pooled = {s: defaultdict(lambda: [0, 0]) for s in STATES.values()}
    gifts = {b: {s: defaultdict(int) for s in STATES.values()} for b in bots}
    start = {b: {1: [0, 0.0], 0: [0, 0.0], -1: [0, 0.0]} for b in bots}
    openings = {}
    examples = defaultdict(list)
    unsolved = 0

    for g in games:
        m = g["moves"]
        p1, p2 = players_of(g)
        n0 = len(g["opening"])
        sc0 = lookup(cache, m[:n0])
        if sc0 is not None:
            v0 = max(sign(v) for v in sc0 if v is not None)    # for the side to move after the opening
            mover0 = p1 if n0 % 2 == 0 else p2
            openings[g["opening"]] = v0 if n0 % 2 == 0 else -v0    # value for the first player
            for b in (g["a"], g["b"]):
                vb = v0 if b == mover0 else -v0
                start[b][vb][0] += 1
                start[b][vb][1] += score_of(g, b)
        prev = None                                    # (mover, state, bucket, trap) of the last move
        for i in range(max(n0, min_ply), g["plies"]):
            pos = m[:i]
            sc = lookup(cache, pos)
            if sc is None:
                unsolved += 1
                prev = None
                continue
            mover = p1 if i % 2 == 0 else p2
            col = int(m[i]) - 1
            best, safe = safe_cols(sc)
            err = sign(sc[col]) < best

            # this turn as an ANSWER to the previous move (only counts if this side could still go wrong)
            if prev is not None and best >= 0:
                pm, ps, pb, ptrap = prev
                after[pm][ps][pb][0] += err
                after[pm][ps][pb][1] += 1
                pooled[ps][pb][0] += err
                pooled[ps][pb][1] += 1
                if err:
                    gifts[pm][ps]["total"] += 1
                    gifts[pm][ps][pb] += 1
                    gifts[pm][ps]["after_trap_choice"] += ptrap
            prev = None

            # this turn as a MOVE
            if best >= 0:
                own[mover][1] += 1
                own[mover][0] += err
            if best > 0 or err or is_terminal_after(pos, col):
                continue                               # won: nothing to set up; error: no longer the same state
            state = STATES[best]
            info = opp_reply_info(cache, child(pos, col))
            if info is None:
                unsolved += 1
                continue
            n_safe, opp_val, quiet = info
            bk = bucket(n_safe, quiet)
            S = st[mover][state]
            S["moves"] += 1
            S["opp_safe_sum"] += n_safe
            left[mover][state][bk] += 1
            trap = False
            if len(safe) >= 2:
                counts = {}
                for c in safe:
                    if c == col:
                        counts[c] = n_safe
                    elif is_terminal_after(pos, c):
                        counts[c] = 0
                    else:
                        o = opp_reply_info(cache, child(pos, c))
                        if o is not None:
                            counts[c] = o[0]
                if len(counts) == len(safe) and len(set(counts.values())) > 1:
                    S["choice_mattered"] += 1
                    trap = counts[col] == min(counts.values())
                    S["trap_choices"] += trap
                    others = [v for c, v in counts.items() if c != col]
                    S["fewer_sum"] += sum(others) / len(others) - counts[col]
            prev = (mover, state, bk, trap)
            if trap and bk == "quiet_only" and len(examples[mover]) < n_examples:
                examples[mover].append({"state": state, "moves_before": pos, "column": col + 1, "ply": i,
                                        "options": [c + 1 for c in safe]})

    def rate(a, b):
        return round(a / b, 4) if b else None

    out_bots = {}
    for b in bots:
        r = {"own_error_rate": rate(*own[b]), "turns_not_lost": own[b][1],
             "score_by_start": {k: {"games": v[0], "score": rate(v[1], v[0])}
                                for k, v in (("won", start[b][1]), ("drawn", start[b][0]),
                                             ("lost", start[b][-1]))}}
        for s in STATES.values():
            S, L = st[b][s], left[b][s]
            n = sum(L.values())
            opp = after[b][s]
            r[s] = {"moves": int(S["moves"]),
                    "mean_opp_safe_replies": rate(S["opp_safe_sum"], S["moves"]),
                    "left_opponent": {k: rate(L[k], n) for k in BUCKETS},
                    "choice_mattered": int(S["choice_mattered"]),
                    "trap_choice_rate": rate(S["trap_choices"], S["choice_mattered"]),
                    "fewer_replies_than_alternatives": rate(S["fewer_sum"], S["choice_mattered"]),
                    "opp_error_rate": rate(sum(v[0] for v in opp.values()), sum(v[1] for v in opp.values())),
                    "opp_error_rate_by_bucket": {k: rate(*opp[k]) for k in BUCKETS},
                    "gifts": dict(gifts[b][s])}
        out_bots[b] = r
    vals = list(openings.values())
    return {
        "bots": out_bots,
        "opp_error_rate_by_bucket": {s: {k: {"errors": pooled[s][k][0], "turns": pooled[s][k][1],
                                             "rate": rate(*pooled[s][k])} for k in BUCKETS}
                                     for s in STATES.values()},
        "openings": {"n": len(vals), "first_player_won": vals.count(1), "drawn": vals.count(0),
                     "first_player_lost": vals.count(-1)},
        "examples_quiet_trap": dict(examples),
        "unsolved_lookups": unsolved,
    }


def short(name):
    return name.replace("nn_", "").replace("_mcts200", "+mcts").replace("distill_ens3_", "dist_")[:24]


def report(res):
    print("\nOpenings: %(n)d  first player won %(first_player_won)d, drawn %(drawn)d, lost %(first_player_lost)d"
          % res["openings"])
    for s in STATES.values():
        print("\n=== moves made from a %s position (the opponent is %s) ===" % (
            s, "drawing" if s == "drawn" else "winning"))
        print("opponent error rate by what the move left it (pooled):")
        for k, v in res["opp_error_rate_by_bucket"][s].items():
            print("  %-14s %6s  (%d / %d)" % (k, v["rate"], v["errors"], v["turns"]))
        print("%-24s %6s %7s %7s %7s %7s %7s %6s %6s" % ("bot", "moves", "oppsafe", "quiet1", "trap%", "fewer",
                                                       "opperr", "gifts", "@trap"))
        rows = sorted(res["bots"].items(), key=lambda kv: -(kv[1][s]["opp_error_rate"] or 0))
        for b, r in rows:
            x = r[s]
            print("%-24s %6d %7s %7s %7s %7s %7s %6d %6d" % (
                short(b), x["moves"], x["mean_opp_safe_replies"], x["left_opponent"]["quiet_only"],
                x["trap_choice_rate"], x["fewer_replies_than_alternatives"], x["opp_error_rate"],
                x["gifts"].get("total", 0), x["gifts"].get("after_trap_choice", 0)))
    print("\nown error rate (moves from positions not lost) and score by starting state:")
    for b, r in res["bots"].items():
        s = r["score_by_start"]
        print("  %-24s ownerr %-7s won %s (%d)  drawn %s (%d)  lost %s (%d)" % (
            short(b), r["own_error_rate"], s["won"]["score"], s["won"]["games"], s["drawn"]["score"],
            s["drawn"]["games"], s["lost"]["score"], s["lost"]["games"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="big_o100")
    ap.add_argument("--min-ply", type=int, default=0, help="skip earlier plies (they are slow to solve)")
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--vs", default=None, metavar="BOT",
                    help="only games involving this bot (for a gauntlet whose games.csv also holds reused games)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--examples", type=int, default=10)
    a = ap.parse_args()

    games = [g for g in load_games(os.path.join(ARENA, a.run, "games.csv")) if not g["forfeit"]]
    if a.vs:
        games = [g for g in games if a.vs in (g["a"], g["b"])]
    if a.max_games:
        games = games[:a.max_games]
    log("%s: %d games" % (a.run, len(games)))
    cache = _load_cache(a.cache)
    # opening positions are plies 2-4: slow without an opening book, so only with --min-ply 0
    openings = {g["moves"][:len(g["opening"])] for g in games} if a.min_ply == 0 else set()
    st1 = solve_positions(needed_positions(games, a.min_ply) | openings, cache, a.cache, workers=a.workers)
    st2 = solve_positions(alt_positions(games, cache, a.min_ply), cache, a.cache, workers=a.workers)
    res = analyse(games, cache, a.min_ply, a.examples)
    res.update({"run": a.run, "games": len(games), "min_ply": a.min_ply, "solver": [st1, st2]})
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "trap_moves_%s%s.json" % (a.run, "_vs_" + a.vs if a.vs else ""))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    report(res)
    log("wrote %s" % out)


if __name__ == "__main__":
    main()
