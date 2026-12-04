// The tape machine, as the installed head runs it: every tape symbol is one token that knows its column,
// what it stores, and a carry. A step writes the symbol to its column's slot, reads the slot it points at,
// and looks the pair (old symbol, carry) up in the program's table.
const STOP = "STOP";
const PROGRAMS = {
  hanoi: {
    reads: (col, sym, carry) => (sym === STOP ? [1, 1] : [col + 1, carry]),
    step: (col, old, carry) => {
      if (old === STOP) return carry ? null : [STOP, 0];
      const [b, p] = old;
      if (!carry) return [[b, p], 0];
      if (b) return [[0, p], 1];
      return [[1, (p + (col % 2 ? 1 : 2)) % 3], 0];
    },
    first: (n) => Array.from({ length: n }, (_, j) => [j + 1, [0, 0], 0]).concat([[n + 1, STOP, 0]]),
  },
  rule110: {
    reads: (col, sym, carry) => (sym === STOP ? [1, [0, 0]] : [col + 1, carry]),
    step: (col, old, carry) => (old === STOP ? [STOP, 0] : [(110 >> (carry[0] * 4 + carry[1] * 2 + old)) & 1, [carry[1], old]]),
    first: (bits) => bits.map((b, j) => [j + 1, b, [0, 0]]).concat([[bits.length + 1, STOP, 0]]),
  },
  adder: {
    reads: (col, sym, carry) => (sym === STOP ? [1, 0] : sym[0] === "end" ? [1, "halt"] : [col + 1, carry]),
    step: (col, old, carry) => {
      if (carry === "halt") return null;
      if (old === STOP) return [["end", carry], 0];
      if (old[0] === "in") { const t = old[1] + old[2] + carry; return [["out", t % 2], Math.floor(t / 2)]; }
      return null;
    },
    first: (a, b, n) => Array.from({ length: n }, (_, j) => [j + 1, ["in", (a >> j) & 1, (b >> j) & 1], 0]).concat([[n + 1, STOP, 0]]),
  },
};
const symKey = (col, sym, carry) => col + "|" + JSON.stringify(sym) + "|" + JSON.stringify(carry);
function letters(alphabet) {
  const m = new Map();
  for (const [col, sym, carry, ch] of alphabet) m.set(symKey(col, sym, carry), ch);
  return m;
}
// Returns the steps the machine takes after the typed first line. Each step records what it wrote and why.
function simulate(name, firstLine, maxTokens) {
  const prog = PROGRAMS[name];
  const slots = new Map(firstLine.map(([col, sym]) => [col, sym]));
  let cur = firstLine[firstLine.length - 1];
  const out = [];
  while (out.length < maxTokens) {
    const [col, carry] = prog.reads(cur[0], cur[1], cur[2]);
    if (!slots.has(col)) break;
    const old = slots.get(col);
    const nxt = prog.step(col, old, carry);
    if (nxt === null) { out.push({ halt: true, from: cur, readCol: col, old, carry }); break; }
    const sym = [col, nxt[0], nxt[1]];
    out.push({ sym, from: cur, readCol: col, old, carry });
    slots.set(col, nxt[0]);
    cur = sym;
  }
  return out;
}
if (typeof module !== "undefined") module.exports = { PROGRAMS, simulate, letters, symKey, STOP };
