# Review of "Best Strategy for Bor-Bor Zan"

**What was reviewed:** `best_strategy.ipynb` and the code at commit `fd1bb5e` (3 April 2024). All line numbers refer to that commit. For the notebook, `nb:58` means line 58 of the raw `.ipynb` file.

**Who reviewed it:** AI reviewers. Each finding below was recomputed or re-derived by a second AI reviewer, and only findings that were confirmed, or corrected, are listed. No human expert has checked this review.

**Terms.** A state (s1,s2) gives both players' energy. A win counts 1, a loss -1 and endless play 0. A *best response* is the strategy that does best against one fixed opponent. The *exploitability* of a strategy is what a best response wins against it on average; at an equilibrium of a symmetric game it is 0. For an uneven starting state, the equilibrium value of that state is subtracted first. "Exact" means solved from the full rule table in floating point, not estimated from sampled games.

## Verdict

**Reject in the present form.** The question is good and the coded game is well posed: it has 36 states and can be solved in about a second. But the central claim, an equilibrium with ε ≈ 0.04, does not hold. The published number is not exploitability. A best response wins 0.483 per game against the shipped bot from (1,1). The learning method also stalls away from equilibrium when all sampling noise is removed, and the playable game follows different rules from the trained one. The code has since been repaired. The notebook has not, and its main claims should be withdrawn.

## Strengths

- `Rule.step` (`env.py:43-83`) is a clean model. It treats both players alike in all 996 legal cases (state plus one action each).
- The linear program for the mixture weights (`train.py:13-24`) is correct, and the bot never chooses an attack it cannot pay for.
- Some qualitative findings survive. At (1,1), attack is the least used action at equilibrium (Charge 0.295, Attack 0.231, Defend 0.473). From (1,1), 86% of equilibrium play stays within [0,2]². The energy limit of 5 hardly matters: V(1,0) is 0.6237 with a limit of 5 and 0.6238 with 8.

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

## What the repair already changed

These changes are in the working tree and are **not committed** yet. The README has the full list.

- One `Rule` now decides legality and outcomes for solver, training and play. This fixes M1, M2 in the code, and the one-sided penalties.
- `src/model/exact.py` computes values, best responses and exploitability. `train.py` uses the state-level double oracle by default. The old method remains as `--algo psro`, and its metric is now called `pop_regret`.
- The game ships a new bot, `exact_def4.npz`, with computed exploitability below 1e-9 under the rules it plays.
- The repeat rule is off by default. The command-line, seeding and path bugs are fixed. There are 77 tests.
- The README withdraws the ε claim. The notebook, its figures and `bot.ckpt` are unchanged.

## What the author still has to decide

**1. Is the limit on consecutive defences a rule of the game?** The old constant was 3, but the code allowed 4 (`player.py:3, 53`). The repair kept 4 and made it part of the state. The rules page linked in the notebook mentions no limit. The choice matters. At (1,1), a player whose opponent has just used all four defences is worth 0.296 instead of 0. A strategy that is perfect without the limit loses 0.178 with a limit of 4 and 0.248 with a limit of 3. A player with 0 energy facing 5 or more loses for certain under the limit of 4. The theorems in `PROOFS.md` assume no limit, so they do not describe the game as now shipped. *Recommendation:* ask people who play the game. Then keep 4, or solve again with another `--max_defence` value or none.

**2. Is an energy cap of 8 acceptable in play?** The original had no cap in play and trained with 5. With the limit of 4 defences, the cap of 8 looks harmless. Raising it to 9 or 12 changes no value by more than 1e-14. The shipped bot also stays unexploitable from the start of a game capped at 12 if it reads higher energies as 8. From states with energy above 8 it can lose up to 0.22 (cap 12; 0.08 with cap 9). The run was repeated twice with the same script and gave the same numbers, but it has not been checked by a separate method. It does not settle play without any cap. *Recommendation:* keep 8 and state it as a rule. If you drop the defence limit, check the cap again: there, a bot solved for a cap of 5 loses 0.036 when the cap is 8.

**3. What happens to the notebook?** It still states the claims withdrawn under F1, F2 and M7, and the README still links to it. *Recommendation:* keep it as project history, add a dated correction notice at the top that points here, and do not rewrite it silently.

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
- The next two print the exploitability table in F1. They average over the two seats instead of subtracting the state's value, so the worst-state figure can differ slightly (0.3467 against 0.3473 at discount 0.9). The tests take about 30 seconds and include 3000 games of the best response against the old bot.
- All four were rerun in a separate copy for this review. The JSON was byte-identical (numpy 1.26.4, scipy 1.12.0) and all 77 tests passed.
- **Not yet reproducible from the repository.** These numbers have no script or stored output here. The scripts were in a temporary folder.
  - Strengths: the 86% of equilibrium play in [0,2]².
  - F1: the noise share of about 90%.
  - M2: the 83% and the 0.418.
  - M5: the Q-learning figures (0.095 of 0.141) and the payoff errors (0.26 and 0.28).
  - M6: the reruns of the original training and the sources of the figures.
  - M7: the 300 random opponents, the 47%, the 48.5%, the 22% read off the figure, and the cycling result.
  - Minor findings: the 0.795 and 0.62 at (1,0).
  - Decisions 1 and 2: the limit and cap comparisons. These values can be recomputed with `python -m src.model.exact` and its `--Smax` and `--max_defence` options.

  Three of these numbers were computed again from the rules for this revision, with a short script that is also not in the repository: 86.3% for [0,2]², 48.5% and 48.4% for the winner's last state, and 0.26 for the payoff error. *To do:* add one script to `research/audit/` that prints the whole list.
