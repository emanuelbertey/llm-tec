"""Rule 110, the elementary cellular automaton, as a program for the tape machine.

Each line of tape is one generation. The machine reads one column per step, so a cell's new value is written one
column late: column j of line t+1 holds the new value of the cell that was in column j-1. The tape therefore shows a
window that slides one cell per generation: column j of line t is cell (j - t) of the ordinary automaton.
Rule 110 only ever spreads to the left, so that window sits exactly on its growing edge and misses nothing it needs.
"""

STOP = "STOP"
WIDTH = 11


def rule(a, b, c):
    return (110 >> (a * 4 + b * 2 + c)) & 1


def cells():
    out = []
    for col in range(1, WIDTH):
        for bit in (0, 1):
            for carry in [(a, b) for a in (0, 1) for b in (0, 1)]:  # the two cells to the left, as they were on the previous line
                out.append((col, bit, carry))
    for col in range(2, WIDTH + 1):
        out.append((col, STOP, 0))
    return out


def reads(col, sym, carry):
    return (1, (0, 0)) if sym == STOP else (col + 1, carry)


def step(col, old, carry):
    if old == STOP:
        return STOP, 0  # never halts: it runs for as many lines as it is given
    a, b = carry
    return rule(a, b, old), (b, old)


def initial_line(bits):
    return [(j + 1, b, (0, 0)) for j, b in enumerate(bits)] + [(len(bits) + 1, STOP, 0)]


def reference_window(bits, generations):
    """The ordinary automaton on a wide zero background; returns the sliding window for generations 1..N."""
    n, pad = len(bits), generations + 2
    row = [0] * pad + list(bits) + [0] * pad  # cell x (1-based) is at index pad + x - 1
    out = []
    for t in range(1, generations + 1):
        row = [0] + [rule(row[i - 1], row[i], row[i + 1]) for i in range(1, len(row) - 1)] + [0]
        out.append(tuple(row[pad + (j - t) - 1] for j in range(1, n + 1)))
    return out


def lines(symbols):
    out, line = [], []
    for s in symbols:
        if s is None or s == "?":
            break
        if s[1] == STOP:
            out.append(tuple(line))
            line = []
        else:
            line.append(s[1])
    return out
