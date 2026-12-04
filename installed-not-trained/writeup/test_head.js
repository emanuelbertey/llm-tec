const { headRun } = require("./head.js");
const { PROGRAMS, simulate, letters, symKey } = require("./engine.js");
const A = require("./alphabets.json"), D = require("./article_data.json");
const n100 = A.hanoi.length, HALT = n100, OPENI = n100 + 1;
const idx = new Map(A.hanoi.map(([c, s, k], i) => [symKey(c, s, k), i]));
let bad = 0, minStrength = 1e9, maxOther = 0;
for (let n = 1; n <= 7; n++) {
  const first = PROGRAMS.hanoi.first(n), want = simulate("hanoi", first, 1e6).map((s) => (s.halt ? HALT : idx.get(symKey(...s.sym))));
  const typed = [OPENI].concat(first.map((s) => idx.get(symKey(...s))));
  const { seq, trace } = headRun(D.after, D, typed, HALT, 5000);
  const got = seq.slice(typed.length);
  if (JSON.stringify(got) !== JSON.stringify(want)) { bad++; console.log(n, "disks: mismatch", got.length, want.length); }
  trace.slice(typed.length - 1, -1).forEach((st) => { minStrength = Math.min(minStrength, st.strength); const o = st.scores.slice().sort((a, b) => b - a)[1]; maxOther = Math.max(maxOther, o / st.strength); });
  trace.slice(0, typed.length - 1).forEach((st) => { if (st.strength > 100) { bad++; console.log("fires while typing", n); } });
}
console.log(bad === 0 ? "the head's real weights, run in JS, write the reference tape for 1-7 disks" : bad + " problems");
console.log("weakest write along the chosen token:", Math.round(minStrength), "| runner-up as a share of the winner, worst case:", maxOther.toFixed(3));
const { seq: s0 } = headRun(D.before, D, [OPENI].concat(PROGRAMS.hanoi.first(3).map((s) => idx.get(symKey(...s)))), HALT, 50);
console.log("original weights on the same typed line: tokens written =", s0.length - 5);
