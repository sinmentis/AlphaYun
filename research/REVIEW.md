# Review of "Best Strategy for Bor-Bor Zan"

**What was reviewed:** `best_strategy.ipynb` and the code at commit `fd1bb5e` (3 April 2024). All line numbers refer to that commit. For the notebook, `nb:58` means line 58 of the raw `.ipynb` file.

**Who reviewed it:** AI reviewers. Each finding below was recomputed or re-derived by a second AI reviewer, and only findings that were confirmed, or corrected, are listed. No human expert has checked this review.

**Updated on 24 December 2026.** The author has settled the three questions that this review had left open: the limit on defences and the energy cap are parameters, and the notebook has a correction notice. M2 and the last sections were changed accordingly. The findings about the original work did not change.

**Terms.** A state (s1,s2) gives both players' energy. A win counts 1, a loss -1 and endless play 0. A *best response* is the strategy that does best against one fixed opponent. The *exploitability* of a strategy is what a best response wins against it on average; at an equilibrium of a symmetric game it is 0. For an uneven starting state, the equilibrium value of that state is subtracted first. "Exact" means solved from the full rule table in floating point, not estimated from sampled games.

## Verdict

**Reject in the present form.** The question is good and the coded game is well posed: it has 36 states and can be solved in about a second. But the central claim, an equilibrium with ε ≈ 0.04, does not hold. The published number is not exploitability. A best response wins 0.483 per game against the shipped bot from (1,1). The learning method also stalls away from equilibrium when all sampling noise is removed, and the playable game follows different rules from the trained one. The code has since been repaired. The notebook keeps its old text, but a correction notice at its top now withdraws the main claims.

## Strengths

- `Rule.step` (`env.py:43-83`) is a clean model. It treats both players alike in all 996 legal cases (state plus one action each).
- The linear program for the mixture weights (`train.py:13-24`) is correct, and the bot never chooses an attack it cannot pay for.
- Some qualitative findings survive. At (1,1), attack is the least used action at equilibrium (Charge 0.295, Attack 0.231, Defend 0.473). From (1,1), 86% of equilibrium play stays within [0,2]². The energy limit of 5 hardly matters: V(1,0) is 0.6237 with a limit of 5 and 0.6238 with 8 or with none.

## Fatal findings

**F1. The reported 0.037 ± 0.038 is not exploitability.**
*Where:* `train.py:39-44`, called at line 73; `nb:58`.
*Evidence:* The code averages max(payoff, 0) over the strategies the bot was built from. It never looks for a best response. The exact figures for the shipped `bot.ckpt` are:

| exploitability of `bot.ckpt` | from (1,1) | mean of 36 states | worst state |
|---|---|---|---|
| undiscounted | 0.483 | 0.265 | 0.522 |
| discount 0.9 | 0.150 | 0.141 | 0.347 |

The 0.037 used random starts and an environment that cuts games short, so the 36-state means are the closer comparison, not 0.483. Even under the project's own stopping rule and random starts, a simple responder wins about 0.119 per game, which is a lower bound. With only 10 games per opponent (line 73), about 90% of what the metric prints is noise that clipping at zero turns positive.
*Fix:* Withdraw the ε claim. Report the exact best-response value, with the discount and the starting state.

**F2. The training loop does not converge to an equilibrium.**
*Where:* `train.py:70-71` and `83`; `nb:51`.
*Evidence:* The method (PSRO) finds a weighted mixture of whole strategies. The code replaces it by the state-by-state average of their action probabilities, which is a different strategy. With exact payoffs, exact best responses and one common discount, the loop stalled in 32 of 32 runs. At discount 0.9 it stopped after 21-66 iterations with exploitability 0.07-0.27 from (1,1); these values are examples, not bounds. A double oracle that solves the restricted game state by state solved the game from the same starting strategies in 7-10 iterations.
*Fix:* Use Shapley iteration (one small linear program per state, repeated until the values settle) or the state-level double oracle. Drawing one stored strategy per game is not a repair: an opponent with memory can work out which one was drawn, and gained 0.60-0.76 in the discount-0.9 runs.

## Major findings

**M1. The playable game gives every clash of unequal attacks to the first-listed player.**
*Where:* `game.py:95-108`. Line 103 tests only for equal levels, and line 96 skips a player already marked dead. `main.py:8` lists the human first.
*Evidence:* A level 1 attack by the human beats a level 3 attack by the bot. The wrong player wins in 47 of 1296 cases tested.
*Fix:* Resolve both actions at once through `Rule`.

**M2. The text, the training code and the playable game have three different rule sets.**
*Where:* `nb:15-29`; `env.py:36-41, 72-75`; `player.py:3, 14, 28, 43, 53`.
*Evidence:* The text never says that an attack needs enough energy. Read literally, always playing Attack 3 is optimal and every state is worth 0. The playable game adds a limit on consecutive defences and has no energy cap; the bot was trained with neither feature. When the bot draws a fifth defence in a row, `game.py:39-47` silently plays Charge instead. In the game as shipped, a best-responding human wins 83% of games (+0.67 per game). Better training could not fix this: even an exact equilibrium of `env.py` loses 0.418 more there than equilibrium play would.
*Fix:* State one rule set, and use one transition function for training, evaluation and play.
*Status:* Done. One class, `Rule`, holds every number of the rules as a parameter, among them the limit on consecutive defences and the energy cap. Neither has a preferred value, and the default is none. Training, evaluation, play and the solver use the same transition function.

**M3. Training and evaluation pursue different goals.**
*Where:* `agent.py:50` (discount 0.9, never overridden at `train.py:84`); `train.py:27-37` (no discount).
*Evidence:* The exact equilibrium at discount 0.9 has exploitability 0.379 from (1,1) when judged without a discount.
*Fix:* Use one discount throughout. For win probability, use none.

**M4. The environment hides losses.**
*Where:* `env.py:211, 217`. A game ends as a draw when a state repeats, or after 20 rounds. The notebook does not say so.
*Evidence:* The best response that wins 0.483 from (1,1) scores about -0.07 under this rule, because 64% of its games are cut off.
*Fix:* Remove the repeat rule and evaluate exactly.

**M5. The learning steps are weak and noisy.**
*Where:* `agent.py:42-47, 75-79`; `train.py:57, 67`.
*Evidence:* Against the shipped bot, Q-learning misses about two thirds of the available gain (0.095 of 0.141). It explores illegal moves and uses a fixed step size. Payoffs between stored strategies are estimated from 10 games each, with a standard error of about 0.26 for random pure strategies (about 0.28 for evenly matched ones).
*Fix:* The opponent is known, so solve for the best response directly.

**M6. The results cannot be reproduced.**
*Where:* `train.py:57, 73, 111-122`; `imgs/`; `README.md:8-11`; `eval.py:39`.
*Evidence:* The committed code prints 0.07-0.11 at the published settings, not 0.037. No seeds are given and ± is not defined. The one surviving 100-iteration run (commit `6f45a7f`) logged 0.014, while its exact exploitability is 0.517 from (1,1). The shipped bot appears to be an average of three runs, so 0.037 was probably never measured on it. `Ps.png`, `wins.png` and `vs.png` come from an older strategy of 29 March 2024. The README command fails from the repository root, `eval.py` cannot load `bot.ckpt`, and there are no tests.
*Fix:* Ship seeds, settings and one script that regenerates each number and figure.

**M7. Several statements in the notebook are wrong.**

| Claim | What holds instead |
|---|---|
| Self-play is guaranteed to converge (`nb:37`) | The cited theorem covers stochastic fictitious play in normal-form games, not this method. F2 is a counterexample. |
| The game is "cyclic" as defined (`nb:37-39`) | An optimal strategy beat all 300 random opponents tried. About 47% of the published evaluation matrix is transitive (stronger beats weaker). Say "partly non-transitive". |
| V is nearly zero once both players have 3 or more energy (`nb:74`) | V(5,3) = 0.275, V(4,3) = 0.167, V(5,4) = 0.167. |
| The winner mostly ends at (1,1) or (2,1) (`nb:70`) | 48.5% of wins from (1,1), with games cut at 20 rounds (48.4% without a cut). The project's own figure shows about 22%. |
| Attacking at (1,1) is "not the most profitable move" (`nb:62`) | At equilibrium all three moves earn the same. Attack is only the least used. |
| The best response is "invincible", and repeated countering returns to equilibrium (`nb:76`) | The first holds for an equilibrium strategy from an even start, not for a best response. Repeated best responses ran into cycles of strategies that can be beaten every time. |

## Minor findings

- **Notation.** The action set has one element too many (`nb:16`; it should end at 2A_max). "Two of them must be zero" also allows doing nothing (`nb:19`). The formula for R never contains the reward (`nb:33`). The linear program "minimises" a vector (`nb:46`). *Fix:* correct each one.
- **Wording and citation.** "Imperfect information extensive-form game" (`nb:32`) is misleading. *Fix:* say "zero-sum stochastic game with simultaneous moves and a fully observed state". PSRO is credited to [3,6] (`nb:43`). *Fix:* cite [5].
- **One-sided penalties.** `env.py:60-75` punishes illegal moves by the first player only. Legal play is unaffected.
- **Plots.** `eval.py:128-137` and `237-248` leave unfinished games out of V(s): 0.795 at (1,0), where the bot's true value is 0.62. The published map predates this error. `eval.py:219-220` forces Charge at (1,1) in "self-play". *Fix:* plot exact values.
- **Command line and seeds.** `--step_size` only accepts whole numbers (`train.py:119`), seed 0 is ignored (`train.py:126`, `eval.py:28`), and random opponents are unseeded (`env.py:193`). *Fix:* use floats and one seeded generator.
- **Small bugs.** Printing an action raises `TypeError` (`action.py:18-19`), an f-string prefix is missing (`game.py:27`), the logged return is discounted in the wrong order (`agent.py:82`), and the last trained strategy is never evaluated (`train.py:89`). *Fix:* as listed; all are repaired.

## What the repair changed

The work is on the branch `research/energy-share-law`. The first round is commit `33dbb48`, and the notice in the notebook is commit `a5ce594`. The second round came after them and made the rules general. [docs/details.md](../docs/details.md#changes-from-the-original-code) has the full list.

*First round.*

- One `Rule` now decides legality and outcomes for solver, training and play. This fixes M1, M2 in the code, and the one-sided penalties.
- `src/model/exact.py` computes values, best responses and exploitability. `train.py` uses the state-level double oracle by default. The old method remains as `--algo psro`, and its metric is now called `pop_regret`.
- The game ships a new bot, `exact_def4.npz`, with computed exploitability below 1e-9 under the rule stored in its file. That rule is one example, called `house` in the code.
- The repeat rule is off by default. The command-line, seeding and path bugs are fixed.
- The README withdraws the ε claim.

*Second round.*

- Everything in the rule is a parameter: the number of levels, all costs, the charge, the starting energy, the limit on consecutive defences (0, any number or none), the energy cap (any number or none), and whether a defence also stops lower attacks. The two players may differ.
- No default contains a limit on defences or a cap. `python src/main.py` plays without both. The rules `house` (cap 8, at most 4 defences in a row) and `report` (cap 5) are used only when named.
- The solver gives an upper and a lower bound for the value of the chosen rule. If they do not meet, it says so. This happens for a few rules without a cap.
- `src/model/limit.py` gives the limiting win probability at large energies for general costs and limits.
- There are 172 tests.

The figures and `bot.ckpt` are unchanged. The text of the notebook below the notice is unchanged too.

## What the author has decided

**1. The limit on consecutive defences is a parameter.** The old constant was 3, but the code allowed 4 (`player.py:3, 53`). The first round of the repair kept 4. Both numbers were picked for a specific case, so neither is part of the game now. The choice still matters for the value, but no number marks a change of behaviour. The table is for three levels, free defences and start energy 1.

| Limit on defences in a row | V(1,0), no cap | V(2,1), no cap | Loss from (1,1) of a strategy solved without a limit |
|---|---|---|---|
| 1 | 0.7436 | 0.6552 | 0.633 |
| 2 | 0.6976 | 0.5666 | 0.380 |
| 3 | 0.6528 | 0.5281 | 0.248 |
| 4 | 0.6417 | 0.5087 | 0.178 |
| 6 | 0.6285 | 0.4943 | 0.119 |
| 8 | 0.6251 | 0.4902 | 0.090 |
| 12 | 0.6239 | 0.4887 | 0.064 |
| none | 0.6238 | 0.4885 | 0 |

In the last column the strategy charges when it wants to defend and may not. This column needs a finite game. Caps of 8, 12 and 16 give the same three digits. The limit is part of the theory as well. `COUNTER_LIMITS.md` gives the law for large energies with any limit, including none, for both players separately (Theorem L). A limit of K moves the law by at most 1/(K+1). The proof has been checked by AI only, and its frozen test did not end cleanly (`limit_test/RESULTS.md`).

**2. The energy cap is a parameter.** The original had no cap in play and trained with 5. The first round of the repair used 8. The solver now also handles games without a cap. The law for large energies does not depend on the cap at all. For a single state, Theorem Cap in `COUNTER_LIMITS.md` bounds the effect of any cap, for rules that satisfy the conditions of Theorem L. The computed effect is small and falls quickly. The table gives the largest change of V over all states that the smaller cap allows, against a cap of 16, for the rule of the first table with start 0. A dash means below 1e-14.

| Limit on defences in a row | cap 4 | 5 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|
| 1 | – | – | – | – | – | – |
| 2 | 5e-4 | – | – | – | – | – |
| 3 | 2e-3 | 2e-4 | – | – | – | – |
| 4 | 5e-3 | 7e-4 | 2e-4 | – | – | – |
| 6 | 1e-2 | 4e-3 | 7e-4 | 2e-5 | 2e-7 | 2e-13 |
| none | 1e-2 | 5e-3 | 2e-3 | 3e-4 | 6e-5 | 1e-5 |

So a cap of 8 is harmless for a limit of 4, but not for every limit. This is why a cap should be chosen for the rule at hand, or left out.

**3. The notebook stays as project history, with a correction notice.** The notice stands at the top of `best_strategy.ipynb`, has a date, withdraws the claims under F1 and F2 and the main ones under M7, and points to this review. The rest of the notebook was not rewritten.

## Prior solutions that must be cited

The notebook does not claim to be first, but it cites no earlier work on this family of games. We found no earlier solver for these exact rules (three attack levels, each defence stopping only its own level). That search was limited, and two relevant Zhihu threads could not be opened.

- Joharapurkar, Purser and Sump (2017), *[The Standoff Game: An Equilibrium Analysis](https://bpb-us-e1.wpmucdn.com/sites.ucsc.edu/dist/b/420/files/2014/11/The-Standoff-Game-An-Equilibrium-Analysis.pdf?bid=420)*. A reload, armour and shoot game treated as a stochastic game, with mixed equilibria for each state.
- Kamer (2021), *[Nash Equilibrium in a Common Schoolyard Game](https://g0rdon.com/Cowboy.pdf)*. A full equilibrium table for a one-attack game. Two entries are misprinted: (2,3) and (4,4).
- Epirito (2022), *[Solving the Brazilian Children's Game of 007](https://www.lesswrong.com/posts/tasSwCxu3GZuFwLXK/solving-the-brazilian-children-s-game-of-007)*. A small variant; the author conceded an error in the payoffs.
- KamijouToumaKun (2023), *[bobozan](https://github.com/KamijouToumaKun/bobozan)*. The closest earlier work, with several attack levels solved by linear programming. Some of its multi-level results are wrong, so do not cite it as a correct solution.
- merogame (2026), *[cc-lemon-guide](https://github.com/merogame/cc-lemon-guide)*. Later than this project; it publishes a solved table with its exploitability.

For methods, add Shapley (1953), *Stochastic Games*, and Everett (1957), *Recursive Games*. We know both only through later sources. Also add McAleer et al. (2021), *[XDO](https://arxiv.org/abs/2103.06426)*, on mixing per game versus per state.

If the later energy-share result is added, its formula n/(n+m) is not new either. It follows from the known solution of the noisy duel, and also appears in red-and-black and stake-governed tug-of-war.

## How to rerun the evidence

From the repository root, with Python 3.12, git history and `pip install -r requirements.txt`:

```
python research/audit/reproduce_audit.py
python -m src.model.eval --model_file src/model/ckpts/bot.ckpt --exact
python -m src.model.eval --model_file src/model/ckpts/bot.ckpt --exact --gamma 0.9
python -m pytest tests
```

- The first command takes under a minute and rewrites `research/audit/reproduce_audit_results.json`. It covers F1 (except the noise share), F2, the 47 cases in M1, M3 and M4, and the exact values in M7.
- The next two print the exploitability table in F1. They average over the two seats instead of subtracting the state's value, so the worst-state figure can differ slightly (0.3467 against 0.3473 at discount 0.9). The tests take one to two and a half minutes and include 3000 games of the best response against the old bot.
- All four were rerun in a separate copy for the first version of this review, when there were 77 tests. After the rules were made general, all four were rerun in a copy again. The JSON was byte-identical (numpy 1.26.4, scipy 1.12.0), the exploitability table was the same, and all 167 tests passed.
- **Not yet reproducible from the repository.** These numbers have no script or stored output here. The scripts were in a temporary folder.
  - Strengths: the 86% of equilibrium play in [0,2]².
  - F1: the noise share of about 90%.
  - M2: the 83% and the 0.418.
  - M5: the Q-learning figures (0.095 of 0.141) and the payoff errors (0.26 and 0.28).
  - M6: the reruns of the original training and the sources of the figures.
  - M7: the 300 random opponents, the 47%, the 48.5%, the 22% read off the figure, and the cycling result.
  - Minor findings: the 0.795 and 0.62 at (1,0).
  - Decisions 1 and 2: the two tables. They were computed once with `src/model/exact.py`. The script is not stored, but each value V can be recomputed from the repository root:

    ```
    from src.model.env import Rule
    from src.model.exact import solve
    s = solve(Rule(max_defence=2))            # three levels, free defences, no cap, at most 2 defences in a row
    s.value[s.rule.encode_state(1, 0, 0, 0)]  # V(1,0) = 0.6976; the last two numbers are the defences already used
    ```

    `Rule(8, 3, 0, max_defence=2)` is the same rule with a cap of 8 and start 0. On the command line, name every setting that is not the default, for example `--rule report --max_defence 2`.

  Three of these numbers were computed again from the rules for this revision, with a short script that is also not in the repository: 86.3% for [0,2]², 48.5% and 48.4% for the winner's last state, and 0.26 for the payoff error. *To do:* add one script to `research/audit/` that prints the whole list.
