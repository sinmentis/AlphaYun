// The rules of the game and the solved strategy, without any display. build.py puts this file
// into index.html, and tests/test_web.py compares it with src/model/env.py.
// Moves are numbered as in the Python code: 0 charge, 1-3 attack, 4-6 defend.
const CAP = 10, LEVELS = 3, MOVES = 7, WIDTH = 9, UNIT = 65535;

const kind = m => m === 0 ? 'charge' : m <= LEVELS ? 'attack' : 'defend';
const level = m => m === 0 ? 0 : m <= LEVELS ? m : m - LEVELS;

// rule: {cost, limit}: cost of a defence, and defences allowed in a row (null for no limit)
// state: [own energy, other energy, own defences in a row, other defences in a row]
const swap = ([a, b, i, j]) => [b, a, j, i];

function legal(rule, [own, other, run], m) {
  if (m === 0) return true;
  if (m <= LEVELS) return own >= m;
  return own >= rule.cost && other >= level(m) && (rule.limit === null || run < rule.limit);
}

function after(rule, energy, run, m) {
  const cost = m === 0 ? -1 : m <= LEVELS ? m : rule.cost;
  return [Math.min(energy - cost, CAP), kind(m) === 'defend' && rule.limit !== null ? run + 1 : 0];
}

// winner: 0 nobody yet, 1 the player whose state it is, 2 the other one
function play(rule, state, mine, theirs) {
  const [own, other, run, otherRun] = state;
  const a = kind(mine) === 'attack' ? level(mine) : 0, b = kind(theirs) === 'attack' ? level(theirs) : 0;
  const stopped = (attack, m) => kind(m) === 'defend' && level(m) === attack;
  const winner = a > b && !stopped(a, theirs) ? 1 : b > a && !stopped(b, mine) ? 2 : 0;
  const [e1, r1] = after(rule, own, run, mine), [e2, r2] = after(rule, other, otherRun, theirs);
  return {winner, state: [e1, e2, r1, r2]};
}

// table: Uint16Array with WIDTH numbers per state: 7 odds that add up to UNIT, the value, the chance of a draw.
// The game is a draw where best play on both sides would go on for ever. A draw counts as half a win,
// so the value is the chance to win plus half the chance of a draw.
function row(rule, table, [own, other, run, otherRun]) {
  const runs = rule.limit === null ? 1 : rule.limit + 1;
  const at = (((own * (CAP + 1) + other) * runs + run) * runs + otherRun) * WIDTH;
  return table.subarray(at, at + WIDTH);
}
const odds = (rule, table, state) => Array.from(row(rule, table, state).subarray(0, MOVES), x => x / UNIT);
const value = (rule, table, state) => row(rule, table, state)[MOVES] / UNIT;
const drawChance = (rule, table, state) => row(rule, table, state)[MOVES + 1] / UNIT;
const isDraw = (rule, table, state) => row(rule, table, state)[MOVES + 1] === UNIT;

// draw: function that returns a random whole number from 0 to UNIT - 1
function choose(rule, table, state, draw) {
  let left = draw();
  const weights = row(rule, table, state);
  for (let m = 0; m < MOVES; m++) if ((left -= weights[m]) < 0) return m;
}

// value of a move against the solved strategy, if both play perfectly from then on
function valueOf(rule, table, state, mine) {
  let sum = 0;
  odds(rule, table, swap(state)).forEach((p, theirs) => {
    if (!p) return;
    const next = play(rule, state, mine, theirs);
    sum += p * (next.winner ? +(next.winner === 1) : value(rule, table, next.state));
  });
  return sum;
}
