# AlphaYun

**What is the best strategy for Bor-Bor Zan?** Play against a computer that knows, change the rules as you like, and read what the answer looks like in general.

Bor-Bor Zan, or Yun (运), is a hand game for two. Every round, both players charge, attack or defend at the same moment.

“运”是一种起源于民间的口头游戏。方便简洁，只需要一双手，随时随地都能进行。非常锻炼玩家的反应力、记忆力和创造力，是休闲娱乐、放松心情的好方法。

[Play](#play) · [Rules](#rules) · [Best strategy](#the-best-strategy) · [Solve your own rules](#solve-your-own-rules) · [Paper (draft)](https://rlsn.github.io/alphayun/)

**[Play in your browser](https://rlsn.github.io/alphayun/play/)** against the best strategy, with nothing to install.

## Play
The quickest way is the [browser version](https://rlsn.github.io/alphayun/play/). It has up to 10 energy, and you can change the starting energy, the cost of defending and the limit on defences in a row.

The terminal version lets you change every rule. You need Python 3.10, 3.11 or 3.12 (tested with 3.12). The pinned packages have no ready-made builds for newer versions. From the root of the repository:
```
pip install -r requirements.txt
python src/main.py
```
You are BIG MONKEY, and COM is the computer. The first run prints a few lines about the solution, which you can ignore. Then a round looks like this, where "Yun" means charge:
```
[0]: BIG MONKEY	energy 2
[1]: COM	energy 1
[0]BIG MONKEY! Choose your next move:
	[0]	YUN	+1 energy
	[1]	DEFENCE	level 1: free
	[2]	ATTACK	level 1: 1, level 2: 2
```

## Rules
Both players move at the same time, every round. You start with 1 energy and choose one of:

- **Charge:** gain 1 energy.
- **Attack** at level 1, 2 or 3, which costs that much energy. The higher attack wins, and equal attacks cancel.
- **Defend** against one level, for free. It stops only an attack of exactly that level, and you can name only a level your opponent can afford.

An attack that is not stopped wins the game. So charging is safe only if the other player does not attack.

These are the default settings. Every number can be changed, and the two players can have different rules:

| Option | Meaning | Default |
| --- | --- | --- |
| `--levels` | number of attack levels | 3 |
| `--attack_cost` | cost of each attack level, for example `1,3,4` | 1, 2, 3, ... |
| `--defence_cost` | cost of a defence, one number or one per level | 0 |
| `--charge` | energy gained by charging | 1 |
| `--init_energy` | energy at the start | 1 |
| `--max_energy` | most energy a player can hold | none |
| `--max_defence` | defences allowed in a row | none |
| `--cover` | `yes` if a defence also stops lower attacks | no |
| `--player2` | settings that differ for player 2, as `name=value`, separated by spaces | same as player 1 |
| `--seat` | which player you are, 1 or 2 (only in `main.py`) | 1 |

A limit can be a number or `none`, and `--max_defence 0` means no defences at all.

```
python src/main.py --max_defence 2 --max_energy 10
python src/main.py --attack_cost 1,3,4 --defence_cost 1 --player2 max_defence=1 --seat 2
```
The computer solves a new rule before the first game and keeps the solution in `.cache`. This mostly takes seconds, but it can take minutes for very large rules.

## The best strategy
There is no single best move, because a predictable player loses. The best strategy is a set of odds for every situation. This picture shows the solved odds for three attack levels and an energy cap of 5, the game of the original report. To play exactly this game, add `--max_energy 5`. Without a cap the odds at these energies are almost the same, except where a player holds 5.

<img src="imgs/best_strategy.png" width="100%" alt="A grid of 36 small bar charts, one for each pair of energies from 0 to 5. Each shows how often to charge, attack and defend at each level, and your chance to win. The patterns are described in the text below." />

What it says:

- **Charge early, then stop.** Once both players have 2 energy or more, it never charges.
- **With 3 or more each, play for the top.** It uses only the two highest attacks and the highest defence.
- **An early lead is worth a lot.** With 1 energy against 0 you win 81% of the time, with 2 against 1 you win 74%.
- **Weak attacks have a job.** They punish an opponent who only defends against the top level.

**With a lot of energy there is a simple law.** Under the default rules, your chance to win approaches your share of all the energy: 60 against 40 gives about 60%. If defences cost more or are limited in a row, for both players alike, a lead counts for more. The [draft paper](https://rlsn.github.io/alphayun/) gives the law for general costs and limits. It is not peer reviewed, and its proofs have been checked by AI only, not by a human expert.

## Solve your own rules
```
python -m src.model.exact --max_energy 10 --max_defence 2 --model_file my_bot.npz    # solve
python -m src.model.eval --model_file my_bot.npz --exact --stats                     # inspect; close the plot to go on
python src/main.py --bot my_bot.npz                                                  # play against it
```
These scripts and `src.model.train` take the rule options above, unless the rule comes from a model file. The solver works out the full game instead of learning from sampled games. It checks its answer with a best response, the strongest possible opponent, and prints how much that opponent could win. If it cannot pin down a value, which happens for a few rules without an energy cap, it says `NOT SETTLED` and prints the range. See [what the solver guarantees](./docs/details.md#what-the-solver-guarantees).

From Python:
```python
from src.model.env import Rule
from src.model.exact import solve

rule = Rule(n_max_energy=5)  # the game in the picture
solution = solve(rule)
state = rule.encode_state(2, 1)  # you have 2, your opponent has 1
print((1 + solution.value[state]) / 2)  # chance to win: 0.744
print(solution.policy[state])  # odds of charge, attack 1-3, defence 1-3
```

## Correction to the original report
The original [report](./best_strategy.ipynb) from 2024 claimed to have found a nearly optimal strategy. **That claim is withdrawn.** The best possible opponent beats that strategy by 0.483 per game on average, where a win counts 1 and a loss -1. The report now opens with a correction, and its text is otherwise unchanged. You can check the number, or play against the old bot:
```
python -m src.model.eval --model_file src/model/ckpts/bot.ckpt --exact
python src/main.py --bot src/model/ckpts/bot.ckpt
```

## What is where
| Path | Content |
| --- | --- |
| [src/game](./src/game), [src/main.py](./src/main.py) | the playable game |
| [web](./web) | the browser version; `python web/build.py` solves its strategies and writes `web/index.html` |
| [src/model](./src/model) | the rule (`env.py`), solver (`exact.py`), limit law (`limit.py`), training and evaluation |
| [tests](./tests) | run them with `python -m pytest tests` |
| [docs/details.md](./docs/details.md) | solver guarantees, training, the limit law in code, changes from the original code |
| [research](./research/README.md) | the paper's source, proofs, numerical tests and a [review](./research/REVIEW.md) of the original work |

## License
[MIT](./LICENSE)
