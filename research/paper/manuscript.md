# Energy shares, action costs and the odds of winning: a limit law for a game of charge, attack and counter

**[Author names, affiliations and contact address: to be filled in by the author]**

*Draft of 24 December 2026. Not peer reviewed. The proofs have been checked by AI reviewers only, and no human expert has read them yet.*

## Abstract

In a family of hand games, two players repeatedly choose at the same moment to charge energy, to attack, or to play a counter that stops only the attack it names. We study optimal play when stocks of energy are large. Each player has a top attack, a counter to the opponent's top attack, and a weaker attack. Unless each player's counter costs at least as much as his own top attack, we prove that the win probability converges to an explicit function of the two stocks $n$ and $m$ and of the action costs, with error at most of order $\log s/s$ for total energy $s$. In the excluded case the player who can afford more top attacks wins. If counters are free and attack costs equal, the limit is player 1's energy share $n/(n+m)$. If both players pay $c$ for the top attack and $d<c$ for the counter, the chance is zero up to a share of $d/(c+d)$, then rises in a straight line, and is one from a share of $c/(c+d)$. The weaker attack matters: without it a cheap counter is never punished, and the law fails. In a numerical test with a pass rule written down beforehand (dated by file times only), the error fell at every doubling of energy in all 40 cost settings (38 distinct games). The rule detects gross errors, not small ones. The share formula itself is not new. We are not aware of an earlier derivation in which attack and counter costs fix the curve, but key older papers remain unread. The law describes large stocks, not the small game people play.

## 1. Introduction

Many contests are fought with a limited stock: ammunition, money, stamina. A basic question is how an advantage in stock turns into a chance of winning. Economists often start from a *contest function*, an assumed formula that gives each side's win probability from the efforts the two sides choose. The best-known example gives each side its share of the total effort (Tullock 1980; survey in Jia, Skaperdas and Vaidya 2013).

Here we take a game in which no such formula is assumed and ask what optimal play produces. In our game the stocks are given at the start and are not chosen, so the result is the value of a game as a function of what the players begin with (Section 7 returns to this difference). The game comes from a children's hand game known under names such as Bor-Bor Zan, 007 and Shotgun. Each round, both players act at once. One can gather energy, spend it on an attack, or defend. Nothing in the rules is random. Chance enters only because players must be unpredictable.

For large stocks the win probability follows a simple curve set by the costs of attacking and countering. It ranges from proportional, where a 60 percent share gives a 60 percent chance, to winner-takes-all.

The proportional formula is not new. Section 7 lists earlier games that have it. We offer a different mechanism and a map from costs to curves:

1. a proof of the limit law with an error bound (Sections 3 and 4, full proof in Appendix A);
2. the exact role of the weaker attack (Section 5);
3. a numerical test with settings and pass rule written down before the runs (Section 6).

Appendix B reports two further results that are less settled and are not part of the main claims.

## 2. The game

The *state* is a pair $(n,m)$ of whole numbers. Player 1 holds energy $n$ and player 2 holds $m$. Each player has at least two attack levels. The highest is the *top attack*. In every round both players choose at the same moment one of three kinds of action.

- **Charge** adds energy to one's own stock.
- **Attack** at some level costs energy. A higher attack beats a lower one, and equal attacks cancel.
- **Counter** names one attack level. It stops that attack and nothing else. It may be chosen only if the opponent can afford the named attack.

An attack that is not beaten, cancelled or stopped wins the game at once. Otherwise both players pay for what they played, counters included, and the next round begins. In the version that started this work, attacks at levels 1, 2 and 3 cost 1, 2 and 3, a charge adds 1, and counters are free.

| Player 1 plays | Player 2: top attack | Player 2: weaker attack | Player 2: counter to top |
|---|---|---|---|
| **Top attack** | cancel; both pay | player 1 wins | stopped; both pay |
| **Weaker attack** | player 2 wins | cancel, if levels are equal; both pay | player 1 wins |
| **Counter to top** | stopped; both pay | player 2 wins | no attack; both pay |

*Table 1. The main clashes. The weaker attack loses to the top attack but beats the counter to it. Charging loses to any attack. Whenever play goes on, both players pay for what they played.*

For player $i$, let $c_i\ge1$ be the cost of the top attack and $d_i\ge0$ the cost of the counter to the opponent's top attack. The cheapest way to survive a top attack is to counter it or to cancel it with one's own top attack. It costs

$$e_i=\min(d_i,c_i).$$

We write $s=n+m$ for the total energy and $z=n/s$ for player 1's *share*. A win pays 1, a loss pays 0, and a game that never ends pays a fixed number between 0 and 1, which is $\tfrac12$ in all computations. The *value* $P(n,m)$ is what player 1 can guarantee under best play by both sides. We call it his win probability. That optimal play ends is proved only for free counters under the original costs with an upper limit on energy (Theorem 6 of `research/PROOFS.md`, the longer proof document, which we call the *supplement*). Otherwise the name is a slight abuse. For costly counters, optimal play can in fact go on for ever from some very small states (Section 8).

Without an upper limit on energy, the existence of a value rests on a general theorem of Martin (1998), which we cite without having read it. Our limit theorems bound what each player can guarantee and do not need the value to exist.

In game-theoretic terms this is a zero-sum *recursive game*: the players meet in a sequence of simultaneous-move games, and payment comes only at the end (Everett 1957, as restated in Hansen et al. 2012; see also Shapley 1953).

## 3. The law

Put

$$A=c_2n-e_1m,\qquad B=c_1m-e_2n .$$

**Theorem 2 (general law).** *Let all costs be whole numbers, let each player have a weaker attack, and suppose that not both $d_1\ge c_1$ and $d_2\ge c_2$. Then, with or without an upper limit on energy, for every state with $s\ge1$,*

$$\left|\,P(n,m)-\mathrm{clip}\!\left(\frac{A}{A+B},\,0,\,1\right)\right|\ \le\ \frac{64\,C^5\,(1+3C\log s)}{s},$$

*where $C$ is the largest of the costs $c_i$, $d_i$ and the costs of the two weaker attacks.*

Here *clip* replaces a number below 0 by 0 and a number above 1 by 1. (If $A+B=0$, which needs an empty stock, the limit is 0 or 1 by the sign of $A$.) The full proof is in Appendix A. The version there is slightly stronger. It does not presuppose that a value exists, and it gives explicit strategies that *win* with at least the stated probability, whatever endless play is worth. Theorem numbers are those of the supplement.

**Reading the formula.** The result is 0 when $A\le0$, that is, when $n/e_1\le m/c_2$. Then player 1 can afford no more answers than player 2 can afford top attacks. (If $e_1=0$, the result is 0 only when $n=0$.) The result is 1 in the mirror case. In between, both sides have a chance.

**An example.** Let both players pay $c=3$ for the top attack and $d=1$ for its counter, and let $n=12$ and $m=8$. Then $A=3\cdot12-1\cdot8=28$ and $B=3\cdot8-1\cdot12=12$, so the law gives $28/40=0.70$. Player 1's energy share is only $0.60$. The law is a limit for large stocks and need not be exact at 12 against 8. With a weaker attack of cost 1, and every counter costing 1, the solved value there is 0.708. If the counter to the weaker attack is free instead, it is 0.693. The limit does not depend on that cost, but solved values do (Section 6.1).

**Theorem 3 (winner takes all).** *If both $d_i\ge c_i$, player 1 wins for certain when $\lfloor n/c_1\rfloor>\lfloor m/c_2\rfloor$, and loses for certain when the inequality is reversed.*

Here $\lfloor x\rfloor$ is $x$ rounded down, so the player who can afford more top attacks wins. If the two numbers are equal, the theorem says nothing and the leftover energy decides. When both players have the same costs, the player with more energy wins (Proposition 3′ in Appendix A). That statement assumes that a charge adds 1, that weaker attacks cost at least 1 and no more than the top attack, that every counter costs at least as much as the top attack, and that any upper limit on energy is at least the cost of the top attack. Table 2 lists the special cases.

| Costs | Limit of player 1's win probability |
|---|---|
| Free counters, equal attack costs | $\dfrac{n}{n+m}$, the energy share |
| Free counters, unequal attack costs | $\dfrac{n/c_1}{n/c_1+m/c_2}$, the share of affordable top attacks |
| Equal costs $c>d$ for both | $\mathrm{clip}\!\left(\dfrac{(c+d)z-d}{c-d}\right)$, linear in the share |
| $d_1\ge c_1$, $d_2<c_2$ | $\mathrm{clip}\!\left(\dfrac{c_2-c_1m/n}{c_2-e_2}\right)$, linear in $m/n$ |
| $d_1\ge c_1$ and $d_2\ge c_2$ | 1 if $n/c_1>m/c_2$, 0 if $n/c_1<m/c_2$ (Theorem 3) |

*Table 2. Special cases. In the third row the chance is 0 up to the share $d/(c+d)$ and then rises with slope $(c+d)/(c-d)$. In the last row nothing is said when the two ratios are equal.*

For free counters under the original rules with $L\ge2$ attack levels there is a separate proof with a much better constant (Theorem 1, proved in the supplement): the distance from $n/(n+m)$ is at most $L(2+\log s)/(2s)$.

![Player 1's win probability against his energy share, for four ratios of counter cost to attack cost. Solved points lie on the predicted lines.](figures/fig1_law_vs_share.svg)

**Figure 1. Dearer counters turn a proportional contest into winner-takes-all.** Points are solved games at total energy 240, with top attack cost 3 and counter cost 0, 1, 2 or 3 for both players. The weaker attack costs 1. Lines are the limits of Theorem 2 and, for $d/c=1$, of winner-takes-all. Over all 241 splits of the energy, the largest distance between solved value and line is 0.0094, 0.0022, 0.0029 and 0. For $d/c=1$ and equal stocks the value is $\tfrac12$. These settings were not part of the test in Section 6.

## 4. Why the law is true

### 4.1 Intuition

Suppose the state is worth $p$ to player 1. When stocks are large, one round changes little unless it ends the game, so the immediate clash comes first.

**How often must one attack?** Every action other than the top attack and its counter loses at once to a top attack. So with large stocks both players almost always use only these two. Suppose player 1 plays his top attack with probability $x$ and otherwise the counter to the top attack. If player 2 replies with a *weaker* attack, player 1 wins when he attacked and loses when he countered. He therefore wins with probability $x$. This must be at least $p$, or the weaker attack would be a bargain for player 2. So $x\ge p$. In the same way player 2 must attack with probability at least $1-p$. The weaker attack is a threat that keeps both players honest.

**Why not attack more?** Attacking costs $c_i$, while the cheapest answer costs $e_i$. If both counters are cheaper than the top attacks, extra attacks waste energy. So each player attacks just often enough, and the mean spending per round is

$$\lambda_1=c_1p+e_1(1-p),\qquad \lambda_2=c_2(1-p)+e_2p .$$

If $d_i>c_i$, the cheapest answer is the top attack itself, and player $i$ attacks almost always. If $d_i=c_i$, the two answers cost the same and the split between them is not determined. In both cases the spending formula still holds, because then $e_i=c_i$.

**Balance.** Along optimal play the state must stay worth $p$ on average. If the worth depends only on the share, the share must not drift, so the two stocks must shrink in the same proportion:

$$\frac nm=\frac{\lambda_1}{\lambda_2}=\frac{c_1p+e_1(1-p)}{c_2(1-p)+e_2p}.$$

Solving for $p$ gives $p=A/(A+B)$.

One feature stands out when both counters are cheaper than the top attacks. In that case the player who is ahead in winning chances attacks more often, with probability close to his chance of winning, in the strategy of the proof and in solved games. That *every* optimal strategy looks like this at large stocks is a conjecture. Without the condition the statement is false. For costs $(c_1,d_1,c_2,d_2)=(3,4,4,1)$ and 50 energy each, player 1 is behind (solved win probability 0.353, limit 1/3). Yet he plays the top attack with probability 0.94, and player 2 with probability 0.65.

**What drops out.** The *size* of a charge drops out. A player who charges loses at once to any attack, so in contested states with large stocks nobody charges. The weaker attack is played rarely, with probability of order $1/s$, so its cost is negligible. The wins and losses it causes are of the same order as the drift of the share, but they cancel: measured from $p$, the rare weaker attacks win and lose equally much on average, so they do not disturb the balance.

### 4.2 Outline of the proof

The argument above is only motivation, and the proof does not use it. The proof builds a strategy for player 1 and shows that it wins often enough against every reply. The full text is in Appendix A.

**Step 1: a certificate.** Let $f$ be a function of the state with values between 0 and 1, and set $f=1$ after a win and $f=0$ after a loss of player 1. Suppose player 1 has a strategy that depends only on the state, such that (i) against every action of player 2, the expected value of $f$ after one round is at least its present value, and (ii) wherever $f>0$ he never charges and plays the top attack with probability at least $f$. Then he wins with probability at least $f$. The reason is that $f$ along the play cannot fall on average, so it converges. Endless play with $f$ staying positive would need infinitely many paid attacks without charging, which a finite stock cannot support.

**Step 2: the candidate.** Take

$$f=\frac{A-\psi(s)}{A+B},\qquad \psi(s)=48\,C^5\log s+16\,C^4,$$

wherever this is positive and player 1 does not already win by force. Put $f=1$ where player 1 wins by force by repeating the top attack, and $f=0$ everywhere else. The term $\psi$ is a penalty that is small compared with $s$. Where the formula applies, the strategy plays the top attack with probability $f$ and the weaker attack with a probability of order $1/s$. Otherwise it plays the cheaper of the counter and the top attack.

**Step 3: two columns.** If player 2 plays anything except his top attack or the counter to player 1's top attack, the top attack wins at once, and (i) holds. Two replies remain. In both, the terms of order $1/s$ cancel once the weaker attack has the right weight. Its gain against the counter pays for the energy lost on countered attacks. What is left has order $1/s^2$, and the growth of $\log s$ in the penalty covers it.

**Step 4: the ends.** Where the formula is clipped to 1, except for a thin edge that the penalty takes care of, player 1 wins for certain by always playing the top attack, because player 2 runs out of answers first. States where player 2 cannot afford his top attack are treated separately.

**Step 5: exchange the players.** The same construction for player 2 bounds the value from above. The two bounds are $O(\log s/s)$ apart.

The constants are far from sharp. For costs up to 3, the bound of Theorem 2 exceeds 3000 at total energy 240, so it says nothing there. It falls below 0.1 only at about 24 million. Solved games are far closer to the law than the theorem promises.

## 5. The weaker attack holds the law together

Without a weaker attack, the counter to the top attack is safe. No attack punishes a player who counters. The only price is the energy the counter costs. The first inequality of Section 4.1, $x\ge p$, then has no basis.

With one attack level and free counters, either player can counter for ever, and the game is a draw at every stock. With one attack level and counters that cost something, but less than the attack, the limit is a contest of endurance: player 1's win probability tends to 1 if $n/e_1>m/e_2$ and to 0 if the inequality is reversed.

![Win probability against energy share at the same costs, with and without the weaker attack. With it, the points follow the law. Without it, they follow a much steeper curve.](figures/fig3_weak_attack.svg)

**Figure 2. Without the weaker attack the law fails at the same costs.** In both games the top attack costs 3, its counter costs 1 and total energy is 240. The weaker attack, where present, costs 1. With the weaker attack the largest distance from the law is 0.0022. With the weaker attack removed for both players it is 0.246. On a grid of stored runs this distance grows with stock: 0.126, 0.187 and 0.247 at total energy 60, 120 and 240. There it is measured, as in Section 6, over all states within 1 of the stated total, which is why the last value differs slightly from 0.246.

The exact condition is as follows (Theorem LK and Corollary N in `research/MECHANISM.md`). Leave the winner-takes-all case aside. The limit in Theorem 2 is correct at every fixed share strictly between 0 and 1 *if and only if*, for each player $i$, either

- his counter costs at least as much as his own top attack ($d_i\ge c_i$), so that he never needs it, or
- his opponent has a weaker attack that this counter does not stop.

So the weaker attack is needed exactly where there is a cheap counter to punish. If the condition fails, a different explicit law takes over. Counters that also stop all weaker attacks have the same effect on the limit as removing those attacks, provided all counters of that player cost the same. The condition concerns the limit only, not the error bound of Theorem 2.

Two limits apply to this result. States at which the limiting curve jumps are excluded. If both counters are free and exactly one player has an effective weaker attack, the proof also needs an upper limit on the opponent's energy, and a cost of at least 1 for those attacks of his that beat the weaker attack.

*Status.* An AI agent without access to the working notes audited these proofs and found no gap in this condition. It did find a false statement elsewhere in the same file, which has been corrected. Passages added after the audit have not been audited, and no human has checked the proofs.

## 6. A numerical test fixed in advance

### 6.1 Design

When the test was run, the general law was still a conjecture. We had already changed it once: a first version used $d_i$ where the law now has $e_i=\min(d_i,c_i)$, and that version had failed. The claim, the settings and the pass rule were therefore written to a file, `research/PREREGISTRATION.md`, before the runs.

- **Settings.** Forty cost settings $(c_1,d_1,c_2,d_2)$ were drawn at random, with $c_i$ from 1 to 6 and $d_i$ from 0 to 6. Settings used earlier and winner-takes-all settings were left out. The weaker attack costs 1 and there are two attack levels. In these and all other solved games with two attack levels in the main text, both counters of player $i$ cost $d_i$, a charge adds 1, and each player can hold at most a fixed amount of energy: $M$ in this test, 60 or 100 in the small examples of Sections 3, 4.1, 8 and 9.
- **Measure.** For total energy $M=60$, 120 and 240, $E(M)$ is the largest distance between the solved value and the law over all states with total energy within 1 of $M$.
- **Rule.** The law counts as *supported* if $E$ falls at both doublings in all 40 settings and the median of $E(240)/E(120)$ is below 0.75. It counts as *falsified* if this ratio exceeds 0.9 in any setting and the result survives a second solution method. Anything else is inconclusive.

### 6.2 Result

The rule returned *supported*. The error fell at both doublings in 40 of 40 settings. The median ratio was 0.521, with a range from 0.428 to 0.670.

| Total energy | Smallest error | Median error | Largest error |
|---|---|---|---|
| 60 | 0.010 | 0.075 | 0.195 |
| 120 | 0.006 | 0.041 | 0.077 |
| 240 | 0.004 | 0.020 | 0.049 |
| 480 (added later) | 0.003 | 0.010 | 0.037 |

*Table 3. Worst-case error $E(M)$ over the 40 settings. The last row was not part of the frozen test.*

![Largest error of the law against total energy on logarithmic scales, one grey line for each of the 40 settings, with the median in blue. All lines fall.](figures/fig2_error_vs_stock.svg)

**Figure 3. The error falls at every doubling of energy, in all 40 settings.** The shaded region at total energy 480 was added after the frozen test. The dashed line is a guide of slope $-1$ at an arbitrary height, not a bound. Theorem 2 proves the slightly slower rate $\log s/s$.

The first version of the formula fails clearly: in the 14 settings (12 distinct new games) where it differs from the law, its error at total energy 240 lies between 0.27 and 0.99.

### 6.3 What the test does not show

- **Limited power.** We applied the same rule afterwards to laws that are wrong on purpose. It still returned *supported* for some that differ from the true law by up to 0.0125 in win probability. The test rejects gross errors, not small ones.
- **Thirty-eight games, not forty.** A counter that costs at least as much as the top attack is never needed, so two of the 40 settings duplicate other games. The verdict is the same on the 38 distinct new games.
- **Timing rests on file times.** The preregistration was not placed in a public registry or committed to version control. That it came first is shown only by the time stamps on the files.
- **Disclosures.** A first full run was stopped, before its results were read, to repair a numerical routine. Errors of four settings at total energy 30 and 60 were seen while the solver was being timed. Both points are self-reported.
- **A rule for the whole set.** The verdict *supported* applies to the 40 settings together. It is not 40 separate confirmations.

Now that the law has a proof, the test serves mainly to check proof and code against each other and to show the size of the error at stocks of a few hundred.

## 7. Relation to earlier work

**The share formula in other games.** That win probability equals resource share under optimal play is not a new phenomenon.

- In the *noisy duel*, two players with several bullets approach each other and decide when to fire, and every shot is heard. According to a survey by Teraoka (2012), the case of equal accuracies was treated by Karlin (1959), and Fox and Kimeldorf (1969) solved general accuracies. Their recursion, as restated by Positselskaya (2007), gives the win probability $m/(m+n)$ exactly for equal accuracies with $m$ and $n$ bullets. That closed form is a corollary we derived. We have not found it stated in print. The abstracts of Kimeldorf and Lang (1977, 1978) announce asymptotic relations among the two ammunition stocks and the value of the duel. They may already contain a large-stock share law for duels. We have not read the papers. We also could not open a series of papers on noisy duels by S. Trybuła, for example Trybuła (1988, 1995).
- In *stake-governed tug-of-war* (Fu, Hammond and Pete), players spend limited stakes to win turns, and each turn is an assumed lottery in proportion to the two stakes. If one move decides the game, each player stakes everything, and the value is the share of the total fortune. In this case the share comes directly from the assumed lottery. The remark on one move is our reading of their formula.
- In fair two-person *red-and-black*, a gambling game, the chance of winning equals the share of the money (Pontiggia 2005), as in the classical gambler's ruin problem.
- Simple attrition without any strategic choice also gives $n/(n+m)$, if each remaining unit is equally likely to be the next one lost. This is an elementary calculation made here. We found no printed source for it.

The rules of our game allow energy to be rebuilt. But in contested states with large stocks nobody does so, and the limit does not depend on it. The differences from the noisy duel are that both players move at the same moment, that a named counter exists and has a cost, and that no hit probability is assumed. All randomness comes from the players' mixed strategies.

**Contest functions.** For equal costs $c>d$, our curve has the same functional form as the relative-difference contest function of Beviá and Corchón (2015), with parameters fixed by the attack and counter costs. The economic object is different. A contest function takes efforts that the players choose. Our curve takes starting stocks that are given. It would serve as a contest function in the usual sense only if an earlier stage were added in which players buy their stocks at a cost. We do not analyse that stage. With unequal costs our curve is also not symmetric between the players, whereas Beviá and Corchón assume a symmetric form. Cubel and Sánchez-Pagés (2016) derive related forms from axioms. When exactly one counter costs at least as much as its player's top attack, the curve is linear in the energy ratio instead of the share. According to Beviá and Corchón, forms of that kind appear in Alcalde and Dahm (2007), which we have not read. Many foundations for contest functions have been proposed, among them axioms, noise, optimal design and tug-of-war (Jia, Skaperdas and Vaidya 2013; Häfner 2012). So the curve is not a new contest function, and our game is not the first strategic foundation of one.

**Contests with fixed budgets.** In economics, contests in which two players spread fixed budgets over a sequence of battles are close to our setting. Klumpp, Konrad and Solomon (2019) treat, according to Klumpp (2021), the case in which a fixed number of battle wins decides the contest. Klumpp (2021) himself treats tug-of-war, where a lead of a fixed number of wins decides it. In his equilibrium the chance of winning a single battle stays constant along the path. This can be compared with the balance argument of Section 4.1, where the worth of the state stays constant on average. In the gladiator game of Rinott, Scarsini and Yu (2012), teams divide a fixed total strength among their fighters. These papers assume a function that gives the chance of winning each battle or fight. We assume none.

**Bidding games.** In bidding games on graphs, studied in computer science, players bid for the right to move. In the all-pay versions both bids are lost, as energy is here (Avni, Ibsen-Jensen and Tkadlec 2020; Avni, Jecker and Žikelić 2021). In first-price bidding games of the poorman type (the winning bid is paid to the bank) with a long-run average payoff, the budget share acts as the bias of an equivalent random-turn game (Avni, Jecker and Žikelić 2021). That is a share result for an average payoff, not for the chance of winning. The results we read there do not state a share law for the win probability. An early relative is the *game of survival* of Milnor and Shapley (1957).

**The hand game.** Small versions have been solved or partly analysed before, mostly outside journals: by Joharapurkar, Purser and Sump (2017), Kamer (2021), Epirito (2022), KamijouToumaKun (2023) and merogame (2026). Epirito's numbers were disputed in the comments, and the author accepted a correction. The repository of KamijouToumaKun warns that some of its results are unstable. We claim no priority for solving the game.

**What may be new.** That an unpunished block leads to endless play, and that a second weapon removes this, is noted informally by Epirito (2022), where the second weapon is a stronger one. We are not aware of an earlier statement of the exact condition in Section 5, or of the case where the second attack is weaker. Nor are we aware of an earlier game-theoretic derivation in which attack and counter costs determine the shape of the curve. This is absence of evidence after a limited search. In particular, we have not read Fox and Kimeldorf (1969, 1970), Kimeldorf and Lang (1977, 1978) or Karlin (1959) in full. They must be read before any claim of novelty is made.

## 8. Limits

**Small stocks.** The law is about large stocks. In the small game that prompted this study, with three attack levels, free counters and an energy cap of 5, a player with 2 energy against 1 wins with probability 0.744. The share formula gives 0.667. On the scale used in game theory, where a win counts $+1$ and a loss $-1$, this is a value of $V(2,1)=0.4885$ against 0.333. With two attack levels of costs 1 and 3 and free counters, the largest error over all splits of the energy is 0.158 at total energy 10, 0.099 at 20 and 0.050 at 40. At such stocks the solved values should be used and not the limit.

**Limits on countering break the law.** The playable version in our repository allows at most four counters in a row. Such a limit changes the limit law, and for small shares the weaker player then loses for certain (Appendix B.2).

**Endless play.** When counters cost energy, optimal play from some very small states can go on for ever, and the equations for the value can have several solutions (Proposition 8 of the supplement). This does not affect Theorem 2, which covers every solution and bounds the chance of endless play under the explicit strategies by a quantity of order $\log s/s$.

**Other open points.** The rate $\log s/s$ may not be the best possible. We do not know whether every optimal strategy looks like the one in the proof. We studied two players, one resource and constant costs, and we have no data on human play.

## 9. What an experiment with people could test

The theorem says what optimal players would do. Whether people come close is an open question. We found data on rock-paper-scissors (Batzilis et al. 2019; Brockbank and Vul 2021), on one-shot matrix games (Zhu et al. 2025) and on minimax play in the laboratory (Binmore, Swierzbinski and Proulx 2001), but none on a charge, attack and counter game. Such a game would suit an experiment, because the optimal strategy can be computed for every state and the counter cost is a single dial. The main question would be whether the win rate steepens as counters get dearer. A second one is whether players who are ahead attack more often. That prediction holds only if both counters are cheaper than the top attacks. In large games the rate is close to the player's chance of winning. At 12 against 8 the solved rate is about 0.1 lower (0.56 at counter cost 0 and 0.61 at cost 1). A third is whether removing the weaker attack moves play towards constant countering. Predictions should come from the solved game at the stocks used, not from the limit (Table 4). A failure would not refute the theorem. It would show that optimal play is a poor description of people in this game.

| Counter cost | Win probability, solved | Win probability, limit | Top attack in the first round, solved |
|---|---|---|---|
| 0 | 0.359 | 0.400 | 0.33 |
| 1 | 0.292 | 0.300 | 0.27 |
| 2 | 0.000 | 0.000 | not informative |

*Table 4. Predictions for a player with 8 energy against 12. The top attack costs 3 and the weaker attack costs 1 for both players. In the last row the state is lost against a best opponent, so the solver's choice of action carries no information.*

## 10. Methods

**Solving a game.** At each state the two players face a matrix game whose entries are 1, 0 or the value of the next state. The solver updates all states again and again until the values settle. It starts once from an upper bound and once from a lower bound, so the true value stays between the two runs. At the end, the distance between them was at most $3.4\times10^{-12}$ at every state of the 120 frozen runs. The arithmetic is ordinary double precision, so these brackets hold up to rounding and are not formal proofs.

**Several solutions.** With costly counters, starting from the plain bounds 0 and 1 can leave a gap that never closes. The starting bounds therefore use two proved facts about small states: which states a player can hold without ever losing, and which he can win with probability arbitrarily close to 1.

**Checks of the solver.** The solution was compared with discounted versions of the game, with a separate statement of the rules solved by a standard linear-programming routine, and with the players exchanged. An AI reviewer reported that a separately written solver reproduced all 120 errors to $1.4\times10^{-12}$. That solver is not in the repository.

**Checks of the proof.** The strategy in the proof of Theorem 2 was tested with the proof's own constants against every action of the opponent, at 120,000 sampled states in 450 random cost settings, in 60-digit arithmetic. Condition (i) never failed. When the logarithmic penalty was removed on purpose, the checker reported failures, as it should. Such samples can expose errors but do not replace the proof.

**Reviews of the proofs.** Two AI reviewers separately derived the proof of Theorem 2 again. A third then audited the proof document without other material. None found a gap in Theorem 2. The first two reviewers also showed that, with costly counters, the value equations can have several solutions and optimal play need not end. Both questions had been listed as open.

**Small-stock values.** The numbers for two attack levels in Section 8, the example in Section 3 and Table 4 were computed for this article with the solver of Section 6 at an energy cap of 60. An AI reviewer reproduced Table 4 and the errors at total energy 10 and 20 with a separately written solver, which is not in the repository. The example in Section 3 is the second row of Table 4 with the players exchanged. The error at total energy 40 has had no such second check. The example with 50 energy each in Section 4.1 was computed with the same solver at a cap of 100.

**Rerun.** For the review of this draft, an AI reviewer reran the project's own code in a separate copy. The decision script gave the same verdict. In a later pass all 120 frozen runs were solved again; the errors agreed to $4\times10^{-15}$. The runs at total energy 480 were not repeated. This checks that the results can be reproduced. It is not independent confirmation.

## 11. Data and code

Everything is in the project repository: **[repository address and commit to be added by the author]**. At the time of writing the research files have not been committed.

- `research/README.md`: an index of the folder, with the commands that rerun each part.
- `research/PROOFS.md`: the supplement, with the proofs of Theorems 1 to 7 and Propositions 3′ and 8.
- `research/MECHANISM.md` and `research/GENERAL_THEOREM.md`: the proofs for Section 5 and Appendix B, with their review status.
- `research/PREREGISTRATION.md` and `research/law_test/`: the frozen test, its results (`results.csv`, `decision.csv`) and the later runs at total energy 480.
- `research/proofs_check/`, `research/mechanism/` and `research/universality/`: checks and further computations.
- `research/paper/`: `make_figures.py` draws the figures and `build.py` produces the web version of this article.

Some checks were made by AI reviewers with their own code, which is not in the repository. The text describes them as reports.

## 12. Use of AI

The proofs, solvers, tests, figures, literature search and text of this draft were produced by AI agents (Claude, by Anthropic, run in Claude Code). The "reviews" and "audits" in this article were also made by AI agents. They worked separately, but systems of the same kind can share blind spots, so their agreement is weaker evidence than that of independent human experts. No human mathematician has verified the proofs. Before submission, a human expert should check at least Appendix A and the proof of the condition in Section 5 (`research/MECHANISM.md`), and the author should confirm every statement and reference and take responsibility for them. No AI system is listed as an author. **[The author should confirm or correct this statement.]**

**[Author contributions, funding and competing interests: to be filled in by the author]**

## References

The letter after each entry says how the source was read for this draft. **A**: the relevant parts of the text, or of the stated version. **B**: only an abstract, a search result or a machine summary. **C**: not opened, known through other sources. Entries marked B or C must be read, or dropped, before submission. The letters should then be removed.

- Alcalde, J. and Dahm, M. (2007). Tullock and Hirshleifer: a meeting of the minds. *Review of Economic Design* 11(2), 101–124. **C**
- Attia, L., Oliu-Barton, M. and Saona, R. (2025). Marginal values of a stochastic game. *Mathematics of Operations Research* 50(1), 482–505. **C**
- Avni, G., Ibsen-Jensen, R. and Tkadlec, J. (2020). All-pay bidding games on graphs. *Proceedings of the AAAI Conference on Artificial Intelligence* 34(2), 1798–1805. arXiv:1911.08360. **B**
- Avni, G., Jecker, I. and Žikelić, Đ. (2021). Infinite-duration all-pay bidding games. *Proceedings of the 2021 ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 617–636. arXiv:2005.06636. **A**
- Batzilis, D., Jaffe, S., Levitt, S., List, J. A. and Picel, J. (2019). Behavior in strategic settings: evidence from a million rock-paper-scissors games. *Games* 10(2), 18. **A**
- Beviá, C. and Corchón, L. C. (2015). Relative difference contest success function. *Theory and Decision* 78(3), 377–398. **A** (version of August 2012)
- Binmore, K., Swierzbinski, J. and Proulx, C. (2001). Does minimax work? An experimental study. *The Economic Journal* 111(473), 445–464. **B**
- Brockbank, E. and Vul, E. (2021). Formalizing opponent modeling with the rock, paper, scissors game. *Games* 12(3), 70. **A**
- Cubel, M. and Sánchez-Pagés, S. (2016). An axiomatization of difference-form contest success functions. *Journal of Economic Behavior & Organization* 131, 92–105. **A** (IEB working paper 2015/5; the published version was not compared with it)
- Epirito (pseudonym) (2022). Solving the Brazilian children's game of 007. LessWrong post, not peer reviewed. [www.lesswrong.com/posts/tasSwCxu3GZuFwLXK](https://www.lesswrong.com/posts/tasSwCxu3GZuFwLXK/solving-the-brazilian-children-s-game-of-007), accessed 24 December 2026. **A**
- Everett, H. (1957). Recursive games. *Contributions to the Theory of Games III*, Annals of Mathematics Studies 39, 47–78. **C**
- Fox, M. and Kimeldorf, G. (1969). Noisy duels. *SIAM Journal on Applied Mathematics* 17(2), 353–361. **B**
- Fox, M. and Kimeldorf, G. (1970). Values and shooting times in noisy duels. *Journal of the American Statistical Association* 65(329), 422–430. **C**
- Fu, Y., Hammond, A. and Pete, G. (2022). Stake-governed tug-of-war and the biased infinity Laplacian. arXiv:2206.08300. **A** (version 4, February 2026)
- Häfner, S. (2012). Clausewitz on auctions. WWZ Discussion Paper 2012/12, University of Basel. **B**
- Hansen, K. A., Koucký, M., Lauritzen, N., Miltersen, P. B. and Tsigaridas, E. P. (2012). Exact algorithms for solving stochastic games. arXiv:1202.3898 (conference version STOC 2011). **A**
- Jia, H., Skaperdas, S. and Vaidya, S. (2013). Contest functions: theoretical foundations and issues in estimation. *International Journal of Industrial Organization* 31(3), 211–222. **A** (working-paper version)
- Joharapurkar, D., Purser, J. and Sump, W. (2017). The Standoff game: an equilibrium analysis. Student paper, University of California, Santa Cruz. [PDF at sites.ucsc.edu](https://bpb-us-e1.wpmucdn.com/sites.ucsc.edu/dist/b/420/files/2014/11/The-Standoff-Game-An-Equilibrium-Analysis.pdf?bid=420), accessed 24 December 2026. **A**
- Kamer, G. (2021). Nash equilibrium in a common schoolyard game. Unpublished manuscript. [g0rdon.com/Cowboy.pdf](https://g0rdon.com/Cowboy.pdf), accessed 24 December 2026. **A**
- KamijouToumaKun (GitHub account) (2023). bobozan. Software repository, github.com/KamijouToumaKun/bobozan. **A**
- Karlin, S. (1959). *Mathematical Methods and Theory in Games, Programming, and Economics*, vol. 2. Addison-Wesley. **C**
- Kimeldorf, G. and Lang, J. P. (1977). Asymptotic properties of non-discrete duels. *Journal of Applied Probability* 14(1), 153–161. **B**
- Kimeldorf, G. and Lang, J. P. (1978). Asymptotic properties of discrete duels. *Journal of Applied Probability* 15(2), 374–383. **B**
- Klumpp, T. (2021). Colonel Blotto's tug of war. Working Paper 2021-03, Department of Economics, University of Alberta. **B** (abstract and introduction)
- Klumpp, T., Konrad, K. A. and Solomon, A. (2019). The dynamics of majoritarian Blotto games. *Games and Economic Behavior* 117, 402–419. **C**
- Martin, D. A. (1998). The determinacy of Blackwell games. *Journal of Symbolic Logic* 63(4), 1565–1581. **C**
- merogame (GitHub account) (2026). cc-lemon-guide. Software repository, github.com/merogame/cc-lemon-guide. **B**
- Mills, H. D. (1956). Marginal values of matrix games and linear programs. In H. W. Kuhn and A. W. Tucker (eds.), *Linear Inequalities and Related Systems*, Annals of Mathematics Studies 38, 183–194. **C**
- Milnor, J. W. and Shapley, L. S. (1957). On games of survival. *Contributions to the Theory of Games III*, Annals of Mathematics Studies 39, 15–45. **B** (one database gives 46 as the last page; to be checked in the volume)
- Pontiggia, L. (2005). Two-person red-and-black with bet-dependent win probabilities. *Advances in Applied Probability* 37(1), 75–89. **A**
- Positselskaya, L. N. (2007). Nonantagonistic noisy duels of discrete type with an arbitrary number of actions. arXiv:0708.2023. **A**
- Rinott, Y., Scarsini, M. and Yu, Y. (2012). A Colonel Blotto gladiator game. *Mathematics of Operations Research* 37(4), 574–590. **B**
- Shapley, L. S. (1953). Stochastic games. *Proceedings of the National Academy of Sciences* 39(10), 1095–1100. **C**
- Teraoka, Y. (2012). Survey of the game theory of duels (in Japanese). *RIMS Kôkyûroku* 1802, 172–178. **A**
- Trybuła, S. (1988). A noisy duel under arbitrary moving. II. *Applicationes Mathematicae* 20(4), 497–516. **C**
- Trybuła, S. (1995). A noisy duel under arbitrary motion. VII. *Applicationes Mathematicae* 23(1), 37–49. **C**
- Tullock, G. (1980). Efficient rent seeking. In J. M. Buchanan, R. D. Tollison and G. Tullock (eds.), *Toward a Theory of the Rent-Seeking Society*. Texas A&M University Press, 97–112. **C**
- Zhu, J.-Q., Peterson, J. C., Enke, B. and Griffiths, T. L. (2025). Capturing the complexity of human strategic decision-making with machine learning. *Nature Human Behaviour* 9(10), 2114–2120. doi:10.1038/s41562-025-02230-5. **B** (arXiv version 2408.07865)

## Appendix A. Proofs of Theorems 2 and 3

This appendix contains complete proofs. Apart from section and equation numbers and a few linking sentences, the text is that of Sections 1, 2, 4 and 5 of the supplement, which AI reviewers checked. No human has checked it. Here $T$ is the top attack, $D_T$ the counter to it, and $w_i$ the chosen weaker attack of player $i$. In Lemmas 1 and 2 the letter $z$ stands for a state and not for a share.

### A.1 Rules and payoffs

A state is a pair $(n,m)$ of non-negative integers: player 1 holds $n$, player 2 holds $m$. Attack levels are
$1,\dots,L$ with $L\ge 2$, and $T=L$ is the **top attack**. In each round both players choose at the same time one of

* **Charge**, which adds 1 to the player's own energy (up to a cap, if there is one);
* **Attack** $A_k$, if the player can pay for it;
* **Counter** $D_k$, if the player can pay for it and the opponent can afford $A_k$.

The higher of two attacks beats the lower. Equal attacks cancel. $D_k$ stops $A_k$ and nothing else. An attack that is
neither cancelled, beaten nor stopped wins the game. Otherwise both players pay the cost of what they played and the
game goes on.

For player $i$, the top attack costs $c_i\ge 1$ and its counter $D_T$ costs $d_i\ge 0$. We also fix one weaker attack
$w_i<T$ of player $i$ and write $a_i\ge0$ for its cost. All costs are integers. Put

$$e_i=\min(d_i,c_i),\qquad s=n+m .$$

Winning pays 1, losing pays 0, and endless play pays a fixed number $\kappa\in[0,1]$. All computations here use $\kappa=\tfrac12$.
Strategies may be random and may depend on the whole history. Let

$$\underline P(n,m)=\sup_\sigma\inf_\tau 𝔼[\text{payoff}],\qquad
\overline P(n,m)=\inf_\tau\sup_\sigma 𝔼[\text{payoff}],\qquad \underline P\le\overline P .$$

The theorems bound $\underline P$ from below and $\overline P$ from above. So they do not presuppose that a value exists. They hold for every $\kappa$, and with or without an energy cap.

### A.2 The certificate

**Lemma 1.** Let $f$ map states to $[0,1]$, extended by $f=1$ at a win and $f=0$ at a loss of player 1. Let $\sigma$ be a
stationary strategy of player 1 such that

1. for every state $z$ and every legal action $b$ of player 2, the expected value of $f$ after one round of $(\sigma(z),b)$ is
   at least $f(z)$;
2. in every state with $f(z)>0$, $\sigma$ never charges and plays $T$ with probability at least $f(z)$.

Then from every state $z$, against every strategy of player 2, player 1 **wins** with probability at least $f(z)$.

*Proof.* Let $z_t$ be the state after $t$ rounds, frozen once the game ends. Given the history, player 2's current action
is independent of player 1's current randomisation, so (1) says that $f(z_t)$ is a submartingale. It is bounded, hence it
converges almost surely and in mean to some $f_\infty$ with $𝔼 f_\infty\ge f(z)$.

Suppose that with positive probability the game never ends and $f_\infty>0$. On that event $f(z_t)>f_\infty/2>0$ from some
time on. From then on player 1 never charges, so his energy never rises, and in every round he plays $T$ with conditional
probability at least $f_\infty/2$. By the conditional Borel–Cantelli lemma he plays $T$ infinitely often. Each such round
costs him $c_1\ge1$. This is impossible with finite energy. Hence $f_\infty=0$ almost surely when play is endless.
Also $f_\infty=0$ after a loss and $1$ after a win. So $\Pr(\text{win})=𝔼 f_\infty\ge f(z)$. $\square$

In states with $f(z)=0$ condition (1) is empty, and $\sigma$ may do anything legal, for instance Charge. A finite or infinite
cap plays no role.

**Lemma 2 (fixed points).** Let $U$ be any function with values in $[0,1]$ that solves the one-round equation
$U(z)=\mathrm{val}\,[\,𝔼\,U(\text{next state})\,]$ for all $z$, with $U=1$ at a win and $0$ at a loss. If $f,\sigma$ are as
in Lemma 1, then $U\ge f$ everywhere.

*Proof.* In each stage game let player 2 use an action mix that is optimal for $U$. Against it every action of player 1 yields at most
$U(z)$, so $U(z_t)$ is a bounded supermartingale when player 1 uses $\sigma$, while $f(z_t)$ is a submartingale. Let
$U_\infty,f_\infty$ be the limits. They coincide when the game ends, and $f_\infty=0\le U_\infty$ when it does not. Hence
$f(z)\le𝔼 f_\infty\le𝔼 U_\infty\le U(z)$. $\square$

Lemma 2 matters for computation. A solver that converges to *some* fixed point in $[0,1]$ returns numbers that obey the bounds
of Theorem 2. This is needed, because with costly counters the equation can have many solutions (Proposition 8 of the supplement).

### A.3 Certain wins

**Theorem 3.** (a) If $e_2\ge1$ and $\lfloor n/c_1\rfloor>\lfloor m/e_2\rfloor$, player 1 wins with probability 1 by always
playing $T$.
(b) In particular, if $d_1\ge c_1$ and $d_2\ge c_2$, player 1 wins for certain when $\lfloor n/c_1\rfloor>\lfloor m/c_2\rfloor$, and
player 2 wins for certain when $\lfloor n/c_1\rfloor<\lfloor m/c_2\rfloor$.

*Proof.* (a) Player 1 can pay for $T$ in each of the first $\lfloor n/c_1\rfloor$ rounds. Against $T$, player 2 loses at once
unless he plays $T$, at cost $c_2$, or $D_T$, at cost $d_2$. So every round he survives costs him at least $e_2$. As he only pays and
never charges in those rounds, he survives at most $\lfloor m/e_2\rfloor$ of them, which is fewer than player 1 can play.
(b) If $d_2\ge c_2$ then $e_2=c_2$, and (a) is the first claim. The second is (a) with the players exchanged, using
$e_1=c_1$. $\square$

We write $𝒲_1$ for the set of states in (a), with $𝒲_1=\varnothing$ if $e_2=0$. If the state is in
$𝒲_1$, player 1 plays $T$ and the game does not end, then the new state is again in $𝒲_1$. Indeed,
$\lfloor n/c_1\rfloor$ falls by exactly 1 and $\lfloor m/e_2\rfloor$ by at least 1.

**What happens when the floors are equal.** Theorem 3(b) says nothing then, and nothing uniform can be said: the leftover
energy decides. Take $c_1=2$, $c_2=3$, weak attacks of cost 1 and counters of cost 3. All of $(1,0)$, $(0,1)$ and $(1,1)$ have both
floors equal to 0. Their values are 1 (the weak attack wins at once), 0 (its mirror image) and $\kappa$ (Proposition 8 of the supplement). If the two players have the same costs, the tie can be resolved.

**Proposition 3′.** Let both players have the same attack costs $1\le a(1)\le\dots\le a(L)=c$, let every counter cost at least $c$ for
both, let Charge give 1, and let any cap be at least $c$. Then player 1 wins with probability 1 whenever $n>m$.

*Proof.* If $n\ge a(1)$, player 1 plays the strongest attack he can afford, $A_j$. Any stronger attack costs more than $n>m$, so
player 2 cannot play it. He survives only with $A_j$, at cost $a(j)$, or with $D_j$, at cost at least $c\ge a(j)$. So the lead $n-m$ does not
shrink, and $m$ falls by at least 1. If $n<a(1)$, player 1 charges. Player 2, with $m<n<a(1)$, can neither attack nor counter,
so he charges as well and the lead is kept. This continues until $n=a(1)>m$. At that moment player 1 attacks, and player 2 can pay for
no answer, so a phase of charging always ends with a win of player 1. Suppose the game never ended. Then there would be no charging phase, so every round would be an
attacking round, and $m$ would fall by at least 1 in each. This is impossible. $\square$

### A.4 Full statement of Theorem 2

Put

$$A=c_2n-e_1m,\qquad B=c_1m-e_2n,\qquad \alpha=c_2-e_2\ge0,\qquad \beta=c_1-e_1\ge0,$$

and $q=A+B=\alpha n+\beta m$.

Assume **not both** $d_1\ge c_1$ and $d_2\ge c_2$, that is, $\alpha+\beta\ge1$. For $s\ge1$ define the law

$$\Lambda(n,m)=\begin{cases}0&A\le0\\ 1&B\le0\\ A/(A+B)&A>0,\ B>0.\end{cases}$$

This is well defined. If $A\le0$ and $B\le0$ with $n,m>0$, then $c_1c_2\le e_1e_2$, contrary to $\alpha+\beta\ge1$. If $n=0$ or $m=0$ and
$s\ge1$, one of $A,B$ is positive. When $q>0$, $\Lambda$ equals $\mathrm{clip}(A/(A+B),0,1)$. Exchanging the players exchanges $A$
with $B$ and turns $\Lambda$ into $1-\Lambda$. Let $C=\max(c_1,c_2,d_1,d_2,a_1,a_2)$.

**Theorem 2.** Let $L\ge2$, let $c_i\ge1$ and $d_i\ge0$ be integers with $\alpha+\beta\ge1$, and let there be any energy cap or none. For every state with $s=n+m\ge1$,

$$\Lambda(n,m)-E(s)\ \le\ \underline P(n,m)\ \le\ \overline P(n,m)\ \le\ \Lambda(n,m)+E(s),$$

where

$$E(s)=\frac{64\,C^5(1+3C\log s)}{s}.$$

More precisely:

1. player 1 has an explicit stationary strategy that **wins** with probability at least $\Lambda(n,m)-E(s)$ against every strategy, and
   player 2 has one that wins with probability at least $1-\Lambda(n,m)-E(s)$;
2. if $e_2\ge1$ and $\lfloor n/c_1\rfloor>\lfloor m/e_2\rfloor$ then $\underline P=\overline P=1$ exactly; if $e_1\ge1$ and $\lfloor m/c_2\rfloor>\lfloor n/e_1\rfloor$
   then $\underline P=\overline P=0$ exactly;
3. every $[0,1]$-valued solution $U$ of the one-round equation of Lemma 2, for any cap or none, satisfies $|U-\Lambda|\le E(s)$.

So the win probability converges to $\Lambda$, uniformly in the direction $n:m$, at rate $O(\log s/s)$. The result does not
depend on the worth $\kappa\in[0,1]$ of endless play. If both players use the strategies in (1), play is endless with
probability at most $2E(s)$.

### A.5 Start of the proof of Theorem 2

Part 2 is Theorem 3(a). For part 1 it suffices to treat player 1, since the other half follows by exchanging the players. We build $f$ and
$\sigma$ for Lemma 1. Two devices remove the difficulties at the ends of the law. Where the law is clipped to 1, player 1 wins with certainty
by Theorem 3, so no smoothing is needed at that corner. The error is put into $A$ as a slowly growing penalty.

**The function and the strategy.**

Let

$$K=48\,C^5,\qquad b=16\,C^4,\qquad \psi(s)=K\log s+b\quad(s\ge1),$$

$$\hat g(n,m)=\frac{A-\psi(s)}{q}\qquad(q>0).$$

Let $𝒢$ be the set of states outside $𝒲_1$ with $s\ge1$ and $A>\psi(s)$. Define $f=1$ on $𝒲_1$, $f=\hat g$ on $𝒢$, and
$f=0$ elsewhere.

**Facts about $𝒢$.** Let $(n,m)\in𝒢$.

* **(F1) Stocks are large.** $Cn\ge A>b$, so $n>16C^3$ and $s>16C^3$. In particular $n\ge c_1$ and $n\ge a_1$, and $n\ge d_1$ if $d_1<c_1$.
* **(F2) $q\ge s/(4C)>4C^2$.** If $\alpha,\beta\ge1$ then $q\ge s$. If $\beta=0$ then $e_1=c_1$ and $\alpha\ge1$, and $A>0$ gives $c_2n>c_1m$. So
  $n>\frac{c_1}{c_1+c_2}s\ge\frac{s}{1+C}\ge\frac{s}{2C}$ and $q=\alpha n\ge s/(2C)$. If $\alpha=0$ then $e_2=c_2\ge1$ and $\beta\ge1$. Being outside
  $𝒲_1$ gives $\frac n{c_1}<\frac m{c_2}+1$, hence $m>\frac{c_2}{c_1+c_2}(s-c_1)\ge\frac{1}{1+C}\cdot\frac s2\ge\frac s{4C}$. So
  $q=\beta m\ge s/(4C)$.
* **(F3) $B\ge-C^2$.** If $e_2\ge1$, being outside $𝒲_1$ gives $\frac n{c_1}<\frac m{e_2}+1$, so $B>-c_1e_2$. If $e_2=0$, then $B=c_1m\ge0$.
* **(F4) $0<\hat g<1$**, because $1-\hat g=(B+\psi)/q$ and $\psi\ge16C^4>C^2$.
* **(F5) If $m<c_2$, then $e_2=0$.** Otherwise $n<c_1(1+m/e_2)\le C(1+C)\le2C^2$ by (F3), which contradicts (F1).

In particular $f$ takes values in $[0,1]$. Write $g=f(n,m)$ and

$$\lambda_1=c_1g+e_1(1-g)=e_1+\beta g,\qquad \lambda_2=c_2(1-g)+e_2g=c_2-\alpha g .$$

Both lie in $[0,C]$.

**The strategy $\sigma$.** On $𝒲_1$ play $T$. Outside $𝒲_1\cup𝒢$ charge. On $𝒢$:

* if $m\ge c_2$: play $T$ with probability $g$, the weak attack $w_1$ with probability $\varepsilon=\alpha\lambda_1/q$, and **hold** with the remaining probability $1-g-\varepsilon$.
  To hold means to play $D_T$ if $d_1<c_1$, and to play $T$ if $d_1\ge c_1$. Either way holding costs $e_1$;
* if $m<c_2$: play $T$ with probability $g$ and $w_1$ with probability $1-g$.

*Legality.* By (F1) player 1 can pay for each action. $D_T$ is used only when $m\ge c_2$, that is, when player 2 can afford $T$. The
probabilities are valid: by (F3), $\alpha\lambda_1\le C^2\le B+\psi$, which is $\varepsilon\le1-g$. Also $\varepsilon\le C^2/q\le\frac14$ by (F2). The
weight $\varepsilon$ is never negative, and it is zero when $\alpha=0$ (that is, $d_2\ge c_2$).

Condition (2) of Lemma 1 holds. On $𝒲_1$ player 1 plays $T$ with probability 1, on $𝒢$ with probability at least $g$, and he charges in neither.

### A.6 Condition (1): the easy cases

*States with $f=0$.* Nothing to prove.

*States in $𝒲_1$.* Player 1 plays $T$. By the remark after Theorem 3 he wins or stays in $𝒲_1$, so the expectation is 1.

*States in $𝒢$, player 2 plays anything other than $T$ or $D_T$* (Charge, a weaker attack, or a counter to a weaker attack). Then $T$ wins at once, so the
expectation is at least $g$. Nothing about these actions enters, neither their cost nor the size of a charge.

There remain the columns $T$ and $D_T$ on $𝒢$.

### A.7 How $\hat g$ changes in one round

Suppose that in a round starting in $𝒢$ player 1 pays $x\in\{c_1,e_1\}$ and player 2 pays $y\in\{c_2,d_2\}$, both affordably, and the game goes
on. Put $s'=s-x-y$, $\varsigma=\alpha x+\beta y$ and $q'=q-\varsigma$, the value of $q$ at the new state. By (F1) and (F2), $s'\ge16C^3-2C\ge1$ and
$\varsigma\le2C^2\le q/2$, so $q'\ge q/2>0$.

**Exact formula.** From $A-\psi(s)=gq$ the new numerator is $gq-c_2x+e_1y+\psi(s)-\psi(s')$, and $gq=gq'+g\varsigma$. Hence

$$\hat g(n-x,m-y)=g-\Delta_{x,y}+\gamma_{x,y},\quad \Delta_{x,y}=\frac{x\lambda_2-y\lambda_1}{q'},\quad \gamma_{x,y}=\frac{K\log(s/s')}{q'} .\quad(\mathrm{A}.1)$$

Here we used $c_2x-e_1y-g(\alpha x+\beta y)=x(c_2-\alpha g)-y(e_1+\beta g)$.

**$f\ge\hat g$ at the new state.** Outside $𝒲_1$, $f=\max(\hat g,0)$ there, since $q'>0$. Inside $𝒲_1$, $f=1$, so we need $\hat g\le1$. The new value of $B$ is
$B-c_1y+e_2x\ge-2C^2$, and $\psi(s')\ge16C^4$. So $1-\hat g=(B'+\psi(s'))/q'>0$.

**Estimates.** Since $|x\lambda_2-y\lambda_1|\le C^2$ and $\frac1{q'}=\frac1q+\frac{\varsigma}{qq'}$,

$$\Delta_{x,y}=\frac{x\lambda_2-y\lambda_1}{q}+\rho_{x,y},\qquad|\rho_{x,y}|\le\frac{C^2\cdot2C^2}{q\cdot q/2}=\frac{4C^4}{q^2},\qquad
|\Delta_{x,y}|\le\frac{2C^2}{q}.\qquad(\mathrm{A}.2)$$

Since $\log\frac{s}{s-k}\ge\frac ks$ and $q'\le q$,

$$\gamma_{x,y}\ge\frac{K(x+y)}{s\,q}.\qquad(\mathrm{A}.3)$$

### A.8 Player 2 plays the top attack ($m\ge c_2$)

$T$ against $T$ leads to $(n-c_1,m-c_2)$, the weak attack loses, and holding leads to $(n-e_1,m-c_2)$. By (A.1) the expectation of $f$ minus $g$ is at least

$$R_T=g\,\gamma_{c_1,c_2}+(1-g-\varepsilon)\gamma_{e_1,c_2}-\bigl[g\Delta_{c_1,c_2}+(1-g)\Delta_{e_1,c_2}\bigr]+\varepsilon\Delta_{e_1,c_2}-\varepsilon g .$$

The first-order part of the bracket is

$$\frac{(gc_1+(1-g)e_1)\lambda_2-c_2\lambda_1}{q}=\frac{\lambda_1(\lambda_2-c_2)}{q}=-\frac{\alpha\lambda_1g}{q}=-\varepsilon g,$$

which cancels the last term exactly. By (A.2) and $\varepsilon\le C^2/q$, what remains is at least $-\frac{4C^4}{q^2}-\frac{2C^4}{q^2}$. By (A.3), with
$x+y\ge c_2\ge1$ and $\varepsilon\le\frac12$, the two $\gamma$ terms are together at least $(1-\varepsilon)\frac{K}{sq}\ge\frac{K}{2sq}$. Thus

$$R_T\ge\frac{K}{2sq}-\frac{6C^4}{q^2}\ge0,\quad\text{because }K=48C^5\ge12C^4\cdot\frac sq\ \text{ by (F2)}.\quad(\mathrm{A}.4)$$

### A.9 Player 2 plays the counter to the top attack ($m\ge c_2$, $m\ge d_2$)

$T$ against $D_T$ leads to $(n-c_1,m-d_2)$, the weak attack wins, and holding leads to $(n-e_1,m-d_2)$. The expectation of $f$ minus $g$ is at least

$$R_D=g\,\gamma_{c_1,d_2}+(1-g-\varepsilon)\gamma_{e_1,d_2}-\bigl[g\Delta_{c_1,d_2}+(1-g)\Delta_{e_1,d_2}\bigr]+\varepsilon\Delta_{e_1,d_2}+\varepsilon(1-g).$$

The first-order part of the bracket is $\lambda_1(\lambda_2-d_2)/q$, and it is at most $\varepsilon(1-g)$:

* if $d_2\le c_2$, then $e_2=d_2$ and $\lambda_2-d_2=\alpha(1-g)$, so there is equality;
* if $d_2>c_2$, then $\alpha=0$, $\varepsilon=0$, $\lambda_2=c_2<d_2$, and the first-order part is not positive.

So $R_D$ is at least the two $\gamma$ terms minus $g|\rho_{c_1,d_2}|+(1-g)|\rho_{e_1,d_2}|+\varepsilon|\Delta_{e_1,d_2}|$.

* If $e_1+d_2\ge1$, every pair $(x,y)$ has $x+y\ge1$, and $R_D\ge\frac{K}{2sq}-\frac{6C^4}{q^2}\ge0$ as in (A.4).
* If $e_1=d_2=0$, holding changes nothing, so $\Delta_{e_1,d_2}=\rho_{e_1,d_2}=\gamma_{e_1,d_2}=0$. Then
  $R_D\ge g\bigl(\frac{Kc_1}{sq}-\frac{4C^4}{q^2}\bigr)\ge0$.

### A.10 Small stock of the opponent ($m<c_2$)

By (F5), $e_2=0$. Hence $d_2=0$, $\alpha=c_2$ and $\lambda_2=c_2(1-g)$. Player 2 cannot play $T$. If he plays $D_T$, then $T$ leads to $(n-c_1,m)$ and the weak attack wins.
By (A.1), dropping $\gamma_{c_1,0}\ge0$, the expectation of $f$ is at least $g(g-\Delta_{c_1,0})+(1-g)$ with $\Delta_{c_1,0}=c_1c_2(1-g)/q'$. This is at least $g$ if and only if
$(1-g)^2\ge g\,c_1c_2(1-g)/q'$, and it is enough that $1-g\ge c_1c_2/q'$. Now $c_1c_2/q'\le2C^2/q$, while $1-g=(B+\psi)/q\ge16C^4/q$. So the
column holds.

A small stock $n$ of player 1 needs no separate treatment: by (F1) such states have $f=0$ or lie in $𝒲_1$.

### A.11 Conclusion

Lemma 1 applies, and player 1 wins with probability at least $f(n,m)$. It remains to compare $f$ with $\Lambda-E(s)$.

* If $s\le16C^3$, then $E(s)\ge64C^5/s\ge4C^2>1$ and nothing is claimed. Let $s>16C^3$.
* If $A\le0$, then $\Lambda=0$. On $𝒲_1$, $f=1$.
* Otherwise the state is outside $𝒲_1$ and $A>0$. The proof of (F2) used only these two facts and $s\ge2c_1$, so $q\ge s/(4C)$. Since $A>0$ and $q>0$,
  $\Lambda=\min(1,A/q)\le A/q$. Therefore $f\ge\frac{A-\psi(s)}q\ge\Lambda-\frac{\psi(s)}{q}$, and
  $$\frac{\psi(s)}q\le\frac{4C(48C^5\log s+16C^4)}{s}=E(s).$$

This proves the claim for player 1. Exchanging the players gives the claim for player 2: he wins with probability at least $1-\Lambda-E(s)$, so
$\overline P\le\Lambda+E(s)$, whatever $\kappa\in[0,1]$ is. Part 3 is Lemma 2 applied to both players (for player 2, to $1-U$). If both use their strategies, the
probabilities of the two wins add up to at least $1-2E(s)$. $\square$

The proof uses only the following about the rules. Each player has a top attack that beats every action except itself and its counter. The counter to the top attack does not stop some other attack. Costs are constant whole numbers with $c_i\ge1$. So further attack levels, the size of a charge and the caps affect neither the limit nor the order of the error.

## Appendix B. Two further results

These results are less settled than Theorem 2, and nothing in the main text depends on them. They could be moved to a separate paper.

### B.1 A theorem for finite rule tables

The idea of Section 4.1 does not depend on the particular actions of our game. Consider any finite table of actions $i$ for player 1 and $j$ for player 2. For each pair, player 1 wins at once with probability $a_{ij}$ and player 2 with probability $b_{ij}$. Otherwise the stocks fall by $D^1_{ij}$ and $D^2_{ij}$ and play goes on. A negative change is an income. All changes are fixed whole numbers, and all entries of the table are constants that do not depend on the stocks. An action is allowed exactly when the player's own stock covers its largest possible cost. It may not depend on the opponent's stock. Each player has at least one action that is always allowed, and there is no upper limit on stocks.

For a guess $p$ of player 1's win probability at share $z$, define two matrices (here $T$ is a matrix, not the top attack):

$$T_{ij}=a_{ij}(1-p)-b_{ij}\,p,$$

$$N_{ij}=(1-a_{ij}-b_{ij})\bigl(z D^2_{ij}-(1-z)D^1_{ij}\bigr).$$

The first is the expected gain from games that end now. The second gives the drift of the share. Endings count at order 1 and drift only at order $1/s$. So consider the value of the matrix game $T+\varepsilon N$ for small $\varepsilon>0$. If it is positive, $p$ is too low, and if it is negative, $p$ is too high. The point where the sign changes is the *predicted curve* $\rho(z)$. If the value is positive for every $p$ between 0 and 1, $\rho(z)=1$, and if it is always negative, $\rho(z)=0$. We call the curve *unambiguous* if the sign changes at a single $p$, in this sense, for every share strictly between 0 and 1.

Where the value of $T$ is zero, the sign is that of a one-sided derivative of the value of a matrix game. Later papers credit the formula for this derivative to Mills (1956). Attia, Oliu-Barton and Saona (2025) treat marginal values of stochastic games. We have read neither. A small linear program computes the derivative.

**Theorem G (with Corollary G0).** *If the predicted curve is unambiguous and nondecreasing in the share, end points included, then the win probability tends to $\rho(z)$ at every share $0<z<1$ where $\rho$ is continuous.*

This is Corollary G0 of `research/GENERAL_THEOREM.md`. Theorem G itself gives two separate one-sided bounds, one for each player, and each needs only its own half of the hypothesis.

The theorem does not apply directly to the game of Section 2, because counters there also depend on the opponent's stock. With one extra step for this rule, it recovers the limit in Theorem 2 for shares strictly between 0 and 1, without a rate and without a cap on energy. It also covers changed rules. We give two examples, both proved for uncapped stocks and for actions whose legality depends only on the player's own stock.

- **Leaky counters.** Let each top attack get through its counter with some positive probability, however small, on both sides. In the limit the player with the larger of $n/c_1$ and $m/c_2$ wins. Nothing is claimed when they are equal. So a tiny change in the rules changes the limit curve abruptly, unless the limit was already winner-takes-all.
- **Income from countering.** If the counter to the top attack earns energy, the formula of Theorem 2 still gives the limit for shares strictly between 0 and 1, with negative $e_i$, provided $c_1c_2>e_1e_2$ and not both $d_i\ge c_i$.

*Status.* Two AI reviewers found no gap in the main argument. The second asked for a minor revision and found a corollary with a missing hypothesis. The text was repaired, but the repaired passages have not been audited again. No human has checked the proof. We made no dedicated search for earlier versions of this theorem and claim no novelty for it.

*Tests.* We compared predictions with solved games for 20 deliberate rule changes and 32 random tables, using a separate pass rule. That the predictions came first rests on file times only, and the rule is weak: it can count a case as supported while the error is still 0.07. At total stock 240 the outcome was 26 supported, 19 open and 7 failed. Convergence can be very slow: one random table was still 0.248 away from its prediction at total stock 1920. In three random tables the end-point condition failed numerically, so the theorem gives only a one-sided bound there. Tables with a decreasing predicted curve are not covered at all. Of the 329 tables drawn, 87 were set aside for that reason. At moderate stocks the game should be solved, not predicted from the limit.

### B.2 A limit on consecutive counters

Suppose player 1 may counter at most $K$ times in a row, counters are free and the top attacks cost the same. Then he loses for certain at every fixed share below $1/(K+2)$ once stocks are large. For $K=4$ that is every share below one sixth, where the original law would still give him up to a 17 percent chance. This is proved in `research/MECHANISM.md` (Section 8) and has been checked by AI reviewers only. For the remaining shares we have only a conjectured formula, supported by computation.
