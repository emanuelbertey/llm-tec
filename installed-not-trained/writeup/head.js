// The patched attention head, run from its real weights. Each weight row is stored as what it reads on every
// tape symbol (row · that symbol's layer-0 input), which is all the head ever needs on a tape.
const silu = (x) => x / (1 + Math.exp(-x));
const l2 = (v) => { const n = Math.sqrt(v.reduce((s, x) => s + x * x, 1e-6)); return v.map((x) => x / n); };
function headStep(W, M, S, i) {
  const col = (m) => m.map((row) => row[i]);
  const keep = Math.exp(-Math.log1p(Math.exp(W.a[0][i])));  // exp(-softplus(a))
  const beta = 1 / (1 + Math.exp(-W.b[0][i]));
  const k = l2(col(W.k).map(silu)), v = col(W.v).map(silu), q = l2(col(W.q).map(silu)).map((x) => x / Math.sqrt(128));
  const nc = v.length;
  for (const row of S) for (let c = 0; c < nc; c++) row[c] *= keep;
  const kv = Array(nc).fill(0);
  S.forEach((row, s) => { for (let c = 0; c < nc; c++) kv[c] += row[c] * k[s]; });
  S.forEach((row, s) => { for (let c = 0; c < nc; c++) row[c] += k[s] * (v[c] - kv[c]) * beta; });
  const read = Array(nc).fill(0);
  S.forEach((row, s) => { for (let c = 0; c < nc; c++) read[c] += row[c] * q[s]; });
  const ms = [0, 0];
  read.forEach((x, c) => { ms[M.chs[c] < 128 ? 0 : 1] += x * x / 128; });
  const gate = col(W.z).map(silu);
  const coef = read.map((x, c) => (x / Math.sqrt(ms[M.chs[c] < 128 ? 0 : 1] + 1e-6)) * M.nw[c] * gate[c]);
  const scores = W.out.map((row) => row.reduce((s, x, c) => s + x * coef[c], 0));
  let best = 0;
  scores.forEach((x, t) => { if (x > scores[best]) best = t; });
  return { k, q: q.map((x) => x * Math.sqrt(128)), read, gate, coef, scores, best, strength: scores[best], keep };
}
// Feed token indices; after the typed part, let the head choose each next token until it halts.
function headRun(W, M, typed, haltIdx, maxTokens) {
  const S = Array.from({ length: W.k.length }, () => Array(W.v.length).fill(0));
  const seq = typed.slice(), trace = [];
  for (let p = 0; p < seq.length && trace.length < maxTokens; p++) {
    const st = headStep(W, M, S, seq[p]);
    st.token = seq[p]; st.slots = S.map((row) => row.slice());
    trace.push(st);
    if (p === seq.length - 1 && seq[p] !== haltIdx && st.strength > 100) seq.push(st.best);
  }
  return { seq, trace };
}
if (typeof module !== "undefined") module.exports = { headStep, headRun, silu };
