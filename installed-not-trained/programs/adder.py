"""Binary addition as a program for the tape machine.

The typed line holds the two numbers, one pair of bits per column, least significant first. One sweep writes the
sum, carrying left to right; the end cell receives the final carry, and the machine halts.
"""

STOP = "STOP"
WIDTH = 11  # numbers of up to 10 bits


def cells():
    out = []
    for col in range(1, WIDTH):
        out += [(col, ("in", a, b), 0) for a in (0, 1) for b in (0, 1)]
        out += [(col, ("out", s), c) for s in (0, 1) for c in (0, 1)]
    for col in range(2, WIDTH + 1):
        out += [(col, STOP, 0), (col, ("end", 0), 0), (col, ("end", 1), 0)]
    return out


def reads(col, sym, carry):
    if sym == STOP:
        return 1, 0
    if sym[0] == "end":
        return 1, "halt"
    return col + 1, carry


def step(col, old, carry):
    if carry == "halt":
        return None
    if old == STOP:
        return ("end", carry), 0
    if old[0] == "in":
        total = old[1] + old[2] + carry
        return ("out", total % 2), total // 2
    return None  # not reachable from a well-formed first line


def initial_line(a, b, n):
    return [(j + 1, ("in", (a >> j) & 1, (b >> j) & 1), 0) for j in range(n)] + [(n + 1, STOP, 0)]


def read_sum(symbols):
    """The number written on the output line (None if the line is malformed)."""
    total = 0
    for j, s in enumerate(symbols):
        if s is None:
            return total
        if s == "?" or s[1] == STOP or s[1][0] not in ("out", "end"):
            return None
        total += s[1][1] << j
    return None
