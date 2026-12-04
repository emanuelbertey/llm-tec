const { PROGRAMS, simulate, letters, symKey } = require("./engine.js");
const A = require("./alphabets.json"), X = require("./expected.json");
const str = (name, steps) => { const L = letters(A[name]); return steps.map(s => s.halt ? A.halt : L.get(symKey(...s.sym))).join(""); };
let bad = 0;
for (const n of Object.keys(X.hanoi)) if (str("hanoi", simulate("hanoi", PROGRAMS.hanoi.first(+n), 1e6)) !== X.hanoi[n]) { bad++; console.log("hanoi", n); }
for (const [bits, want] of X.rule110) if (str("rule110", simulate("rule110", PROGRAMS.rule110.first(bits), 25 * (bits.length + 1))) !== want) { bad++; console.log("rule110", bits); }
for (const [a, b, n, want] of X.adder) if (str("adder", simulate("adder", PROGRAMS.adder.first(a, b, n), 100)) !== want) { bad++; console.log("adder", a, b, n); }
console.log(bad === 0 ? "JS engine matches the Python tapes on every case" : bad + " mismatches");
