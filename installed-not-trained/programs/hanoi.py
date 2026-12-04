"""Tower of Hanoi: the reference, and the same puzzle written as a program for the tape machine.

Reference: the textbook recursion. The shortest solution between two given pegs is unique, so the sequence of
configurations it visits is the one any exact solver must produce.
"""

STOP = "STOP"


def target_peg(n):
    return 1 if n % 2 else 2


def reference_states(n):
    """Peg of every disk (disk 1 = smallest first) after 0, 1, ..., 2^n - 1 moves, from peg 0 to target_peg(n)."""
    pegs = [0] * n
    states = [tuple(pegs)]

    def solve(k, src, dst, aux):
        if k == 0:
            return
        solve(k - 1, src, aux, dst)
        pegs[k - 1] = dst
        states.append(tuple(pegs))
        solve(k - 1, aux, dst, src)

    t = target_peg(n)
    solve(n, 0, t, 3 - t)
    return states


def is_legal_solution(states):
    """Every step moves exactly one disk, that disk is the top of its peg, and it lands on nothing smaller."""
    n = len(states[0])
    for a, b in zip(states, states[1:]):
        moved = [i for i in range(n) if a[i] != b[i]]
        if len(moved) != 1:
            return False
        d = moved[0]
        if any(a[i] == a[d] or a[i] == b[d] for i in range(d)):  # a smaller disk sits on the source or the target
            return False
    return len(set(states[-1])) == 1 and states[-1][0] != states[0][0]


# ---- the program for the tape machine -------------------------------------------------------------------
# One line of tape per configuration. Column j holds disk j: a counter bit and the disk's peg. Each sweep adds 1
# to the binary counter, carrying left to right; the column where the carry stops is the disk that moves, always
# one peg round in its own fixed direction. A STOP cell ends the line; a carry reaching it means all moves are done.
WIDTH = 11  # columns 1..10 can hold a disk, columns 2..11 can hold the STOP cell


def cells():
    """Every tape symbol as (column, symbol, carry_out)."""
    out = []
    for col in range(1, WIDTH):
        for b, p, c in [(b, p, c) for b in (0, 1) for p in (0, 1, 2) for c in (0, 1) if not (b and c)]:
            out.append((col, (b, p), c))
    for col in range(2, WIDTH + 1):
        out.append((col, STOP, 0))
    return out


def reads(col, sym, carry):
    """Which column a symbol looks at next, and the carry it brings."""
    return (1, 1) if sym == STOP else (col + 1, carry)


def step(col, old, carry):
    """New contents of a column given its old contents and the incoming carry. None means halt."""
    if old == STOP:
        return None if carry else (STOP, 0)
    b, p = old
    if not carry:
        return (b, p), 0
    if b:
        return (0, p), 1
    return (1, (p + (1 if col % 2 else -1)) % 3), 0


def initial_line(n):
    return [(col, (0, 0), 0) for col in range(1, n + 1)] + [(n + 1, STOP, 0)]


def run(n, max_lines=10**7):
    """The program run in plain Python: the list of tape symbols it should write after the initial line, then None."""
    slots = {col: sym for col, sym, _ in initial_line(n)}
    cur, out = initial_line(n)[-1], []
    while len(out) < max_lines * (n + 1):
        col, carry = reads(*cur)
        nxt = step(col, slots[col], carry)
        if nxt is None:
            out.append(None)
            return out
        cur = (col, nxt[0], nxt[1])
        slots[col] = nxt[0]
        out.append(cur)
    raise RuntimeError("did not halt")


def lines_to_states(symbols, n):
    """Decode written tape symbols into disk configurations, one per completed line."""
    states, line = [], []
    for s in symbols:
        if s is None:
            break
        if s[1] == STOP:
            states.append(tuple(sym[1] for _, sym, _ in line))
            line = []
        else:
            line.append(s)
    return states
