"""the browser version in web/ plays the same game as the Python code, with the solved strategy"""
import base64
import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from src.model.exact import Table, exploitability, solve
from web.build import CAP, COSTS, LIMITS, MAX_LOSS, UNIT, web_rule

RULES = [(cost, limit) for cost in COSTS for limit in LIMITS]
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


@pytest.fixture(scope="module")
def page(root):
    return (root / "web" / "index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def data(page):
    return json.loads(re.search(r"const DATA = (\{.*?\});", page).group(1))


def stored(data, cost, limit):
    raw = base64.b64decode(data[f"{cost},{'none' if limit is None else limit}"])
    return np.frombuffer(raw, "<u2").reshape(-1, 9).astype(int)


def test_page_is_built_from_the_sources(root, page):
    head, tail = re.split(r"/\*DATA\*/", (root / "web" / "template.html").read_text(encoding="utf-8"))
    head = head.replace("/*ENGINE*/", (root / "web" / "engine.js").read_text(encoding="utf-8"))
    assert page.startswith(head) and page.endswith(tail)
    assert not re.search(r"<(script|link|img|iframe)[^>]*(src|href)=|@import|url\(", page)  # no web requests
    assert set(re.findall(r"https?://[^\s\"'<]+", page)) == {"https://rlsn.github.io/alphayun/", "https://github.com/sinmentis/AlphaYun"}


@pytest.mark.parametrize("cost,limit", RULES)
def test_stored_strategy_is_the_best(data, cost, limit):
    rule = web_rule(cost, limit)
    table, numbers = Table(rule), stored(data, cost, limit)
    assert (numbers[:, :7].sum(1) == UNIT).all()
    policy = np.ones((rule.n_states + 2, 7))
    policy[:-2] = numbers[:, :7] / UNIT
    assert exploitability(table, policy).max() < MAX_LOSS
    assert np.abs(numbers[:, 7] / UNIT - (1 + solve(table).value) / 2).max() < 1e-4
    # chance that best play is still going on after 2**40 rounds
    step = np.zeros((rule.n_states, rule.n_states))
    for s in range(rule.n_states):
        a, b, i, j = state = rule.decode_state(s)
        other = policy[rule.encode_state(b, a, j, i)]
        for x in np.flatnonzero(policy[s]):
            for y in np.flatnonzero(other):
                after, result = rule.transition(state, x, y)
                if result == 0:
                    step[s, rule.encode_state(*after)] += policy[s, x] * other[y]
    if rule.n_states <= 484:
        for _ in range(40):
            step = step @ step
        assert np.abs(numbers[:, 8] / UNIT - step.sum(1)).max() < 1e-4
    draws = np.flatnonzero(numbers[:, 8] == UNIT)
    assert all(rule.decode_state(s)[0] == rule.decode_state(s)[1] for s in draws)
    assert len(draws) == 0 if cost == 0 and limit != 0 else len(draws) > 0


@node
def test_engine_agrees_with_the_rule(root, tmp_path):
    """every state and every pair of moves; same winner and same next state"""
    script = tmp_path / "all.js"
    script.write_text((root / "web" / "engine.js").read_text(encoding="utf-8") + """
const out = [];
for (const cost of %s) for (const limit of %s) {
  const rule = {cost, limit}, runs = limit === null ? 1 : limit + 1;
  for (let a = 0; a <= CAP; a++) for (let b = 0; b <= CAP; b++) for (let i = 0; i < runs; i++) for (let j = 0; j < runs; j++) {
    const s = [a, b, i, j];
    for (let x = 0; x < MOVES; x++) if (legal(rule, s, x)) for (let y = 0; y < MOVES; y++) if (legal(rule, swap(s), y)) {
      const r = play(rule, s, x, y);
      out.push([r.winner, ...(r.winner ? [0, 0, 0, 0] : r.state)].join(','));
    }
  }
}
console.log(out.join('\\n'));
""" % (json.dumps(COSTS), json.dumps(LIMITS)), encoding="utf-8")
    lines = iter(subprocess.run(["node", script], capture_output=True, text=True, check=True).stdout.split())
    for cost, limit in RULES:
        rule = web_rule(cost, limit)
        for s in range(rule.n_states):
            a, b, i, j = state = rule.decode_state(s)
            for x in np.flatnonzero(rule.available_actions(a, b, i)):
                for y in np.flatnonzero(rule.available_actions(b, a, j)):
                    after, result = rule.transition(state, x, y)
                    expected = [(0, 2, 1)[result], *(after if result == 0 else (0,) * 4)]  # Rule: 2 is a win of player 1
                    assert next(lines) == ",".join(map(str, expected)), (rule, state, x, y)
    assert next(lines, None) is None


@node
def test_moves_are_drawn_with_the_solved_odds(root, data, tmp_path):
    script = tmp_path / "odds.js"
    script.write_text((root / "web" / "engine.js").read_text(encoding="utf-8") + """
const DATA = %s, result = [];
for (const key in DATA) {
  const [cost, limit] = key.split(','), rule = {cost: +cost, limit: limit === 'none' ? null : +limit};
  const bytes = Buffer.from(DATA[key], 'base64'), table = Uint16Array.from({length: bytes.length / 2}, (_, i) => bytes.readUInt16LE(2 * i));
  const runs = rule.limit === null ? 1 : rule.limit + 1;
  let most = 0, least = 0, illegal = 0;
  for (let a = 0; a <= CAP; a++) for (let b = 0; b <= CAP; b++) for (let i = 0; i < runs; i++) for (let j = 0; j < runs; j++) {
    const s = [a, b, i, j], p = odds(rule, table, s), v = value(rule, table, s);
    p.forEach((q, m) => { if (q && !legal(rule, s, m)) illegal++; });
    const gains = p.map((_, m) => legal(rule, s, m) ? valueOf(rule, table, s, m) - v : -1);
    most = Math.max(most, ...gains);
    least = Math.min(least, gains.reduce((sum, g, m) => sum + p[m] * g, 0));
  }
  const count = Array(MOVES).fill(0), s = [1, 1, 0, 0];
  for (let x = 0; x < UNIT; x++) count[choose(rule, table, s, () => x)]++;
  result.push({most, least, illegal, same: count.every((c, m) => c === row(rule, table, s)[m])});
}
console.log(JSON.stringify(result));
""" % json.dumps(data), encoding="utf-8")
    results = json.loads(subprocess.run(["node", script], capture_output=True, text=True, check=True).stdout)
    assert len(results) == len(RULES)
    for r in results:
        assert r["illegal"] == 0 and r["same"]
        assert r["most"] < 1e-4 and r["least"] > -1e-4  # no move beats the best odds, and the best odds lose nothing


PAGE_TEST = """
// a small stand-in for the browser, enough for the script of the page
const elements = {}, listeners = {};
let focused = null, seed = 1, clock = 1000;
class Element {
  constructor(id) {
    Object.assign(this, {id, innerHTML: '', textContent: '', value: '', style: {}, dataset: {}, on: {}, parts: {}});
    this.classList = {toggle() {}};
  }
  addEventListener(type, f) { this.on[type] = f; }
  querySelector(q) { return this.parts[q] ??= new Element(q); }
  setAttribute() {}
  focus() { focused = this.id; }
  closest() { return this; }
}
const document = {getElementById: id => elements[id] ??= new Element(id), addEventListener() {}};
const localStorage = {getItem: () => null, setItem() {}};
const crypto = {getRandomValues: x => { x[0] = seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; }};
const check = (ok, text) => { if (!ok) throw new Error(text); };
const at = id => document.getElementById(id);
const click = (id, time) => at('moves').on.click({target: at(id), timeStamp: time});
"""

PAGE_PLAY = """
let draws = 0, wins = 0, losses = 0;
for (const key in DATA) {
  const [cost, limit] = key.split(',');
  for (const [mine, theirs] of [[1, 1], [6, 4], [3, 5], [10, 10], [0, 0]]) for (let game = 0; game < 20; game++) {
    for (const [k, v] of Object.entries({mine, theirs, cost, limit})) at(k).on.change({target: {value: String(v)}});
    check(String(rule.cost) === cost && String(rule.limit ?? 'none') === limit, 'settings');
    const before = {...score};
    for (let n = 0; !winner; n++) {
      check(n < 100000, 'endless game');
      check(legal(rule, swap(state), comMove) && odds(rule, table, swap(state))[comMove] > 0, 'move of the computer');
      const p = game % 2 ? odds(rule, table, state) : state.concat(0, 0, 0).map((_, m) => +legal(rule, state, m));
      let left = (draw() / UNIT) * p.reduce((a, b) => a + b), m = p.findIndex(q => (left -= q) < 0);
      const theirs = comMove, r = play(rule, state, m, theirs), old = round;
      click('move' + m, clock += 1000);
      check(log[0][0] === old && log[0][1] === `${name(m)} against ${name(theirs).toLowerCase()}`, 'log');
      check(winner === (r.winner || (isDraw(rule, table, r.state) ? DRAW : 0)), 'winner');
      check(at('spoken').textContent.includes(`Computer: ${name(theirs)}.`), 'spoken text');
      if (!winner) {
        check(String(state) === String(r.state), 'state');
        click('move0', clock + 100);
        check(round === old + 1, 'a double click is one move');
      }
    }
    check(focused === 'again' && score.games === before.games + 1, 'end of the game');
    winner === 1 ? wins++ : winner === 2 ? losses++ : draws++;
    at('again').on.click();
    check(!winner && round === 1 && score.games === before.games + 1, 'new game');
  }
}
check(draws && wins && losses && score.won === wins && score.drawn === draws, 'score');
// the moves of the computer follow its own odds, not those of the player
setup = {mine: 2, theirs: 1, cost: 0, limit: 'none'};
const seen = Array(MOVES).fill(0), N = 40000;
for (let i = 0; i < N; i++) { newGame(); seen[comMove]++; }
odds(rule, table, [1, 2, 0, 0]).forEach((p, m) => check(Math.abs(seen[m] / N - p) < .015, 'odds of the computer'));
// a game that is left counts as lost, but only after the first round
newGame();
const games = score.games;
at('again').on.click(); check(score.games === games, 'unplayed game');
do { newGame(); click('move0', clock += 1000); } while (winner);
const played = score.games, won = score.won;
at('again').on.click(); check(score.games === played + 1 && score.won === won, 'game that is left');
console.log('done');
"""


@node
def test_script_of_the_page(page, tmp_path):
    """start the real script, play 2000 games with the buttons and compare every round with the engine"""
    script = re.search(r"<script>\n\{\n(.*)\n\}\n</script>", page, re.S).group(1)
    file = tmp_path / "page.js"
    file.write_text(PAGE_TEST + "{\n" + script + PAGE_PLAY + "}\n", encoding="utf-8")
    result = subprocess.run(["node", file], capture_output=True, text=True)
    assert result.stdout.strip() == "done", result.stderr[-1500:]
