# Energy shares, action costs and the odds of winning: a limit law for a game of charge, attack and counter

**rlsn**, **sinmentis** and **Claude**

*Draft of 24 December 2026. Not peer reviewed. The proofs have been checked by AI reviewers only, and no human expert has read them yet.*

**Play the game:** [try to beat the solved strategy in your browser](https://rlsn.github.io/alphayun/play/).

## Abstract

In a family of hand games, two players repeatedly choose at the same moment to charge energy, to attack, or to play a counter that stops only the attack it names. The costs, the number of counters a player may use in a row and the most energy he may hold are free parameters, and they may differ between the players. We study optimal play when stocks of energy are large. Each player has a top attack, a counter to the opponent's top attack, and a weaker attack. If neither player has a usable counter that is cheaper than his own top attack, the player who can afford more top attacks wins. In all other cases we prove that the win probability converges to an explicit law. The law is the probability at which both players, attacking just often enough, use up their stocks at the same relative speed. For total energy $s$ the error is at most of order $\log s/s$. A second bound of order $1/\sqrt s$ does not depend on the limits on counters at all, and energy caps do not enter the law. Without limits the law is a ratio of two linear functions of the stocks. If counters are also free and attack costs are equal, it is the energy share $n/(n+m)$. A limit of $K$ counters in a row moves the law by at most $1/(K+1)$. We ran two numerical tests with pass rules written down beforehand. In 40 cost settings without limits the error fell at every doubling of energy. In 24 settings with limits it did so too, and the condition for support was met, but one setting also met the condition for rejection. That second test therefore did not end cleanly. The share formula itself is not new. We are not aware of an earlier derivation in which attack and counter costs fix the curve, but key older papers remain unread. The law describes large stocks, not the small game people play.

## 1. Introduction

Many contests are fought with a limited stock: ammunition, money, stamina. A basic question is how an advantage in stock turns into a chance of winning. Economists often start from a *contest function*, an assumed formula that gives each side's win probability from the efforts the two sides choose. The best-known example gives each side its share of the total effort (Tullock 1980; survey in Jia, Skaperdas and Vaidya 2013).

Here we take a game in which no such formula is assumed and ask what optimal play produces. In our game the stocks are given at the start and are not chosen, so the result is the value of a game as a function of what the players begin with (Section 7 returns to this difference). The game comes from a children's hand game known under names such as Bor-Bor Zan, 007 and Shotgun. Each round, both players act at once. One can gather energy, spend it on an attack, or defend. Nothing in the rules is random. Chance enters only because players must be unpredictable.

For large stocks the win probability follows a simple curve. It is set by the costs of attacking and countering and by how many counters a player may use in a row. It ranges from proportional, where a 60 percent share gives a 60 percent chance, to winner-takes-all.

The proportional formula is not new. Section 7 lists earlier games that have it. We offer a different mechanism and a map from rules to curves:

1. a limit law for all whole-number costs, all limits on counters and all energy caps, with a proof and an error bound (Sections 3 and 4, full proofs in Appendices A and B);
2. the exact role of the weaker attack (Section 5);
3. two numerical tests with settings and pass rules written down before the runs (Section 6).

Appendix C reports further results that are not part of the main claims.

## 2. The game

Player 1 holds energy $n$ and player 2 holds $m$, both whole numbers. Each player has one or more attack levels. The highest is the *top attack*. In every round both players choose at the same moment one of three kinds of action.

- **Charge** adds energy to one's own stock.
- **Attack** at some level costs energy. A higher attack beats a lower one, and equal attacks cancel.
- **Counter** names one attack level. It stops that attack and nothing else. It may be chosen only if the opponent can afford the named attack.

An attack that is not beaten, cancelled or stopped wins the game at once. Otherwise both players pay for what they played, counters included, and the next round begins.

| Player 1 plays | Player 2: top attack | Player 2: weaker attack | Player 2: counter to top |
|---|---|---|---|
| **Top attack** | cancel; both pay | player 1 wins | stopped; both pay |
| **Weaker attack** | player 2 wins | cancel, if levels are equal; both pay | player 1 wins |
| **Counter to top** | stopped; both pay | player 2 wins | no attack; both pay |

*Table 1. The main clashes. The weaker attack loses to the top attack but beats the counter to it. Charging loses to any attack. Whenever play goes on, both players pay for what they played.*

**Parameters.** All numbers in the rules are free, and they may differ between the players. For player $i$:

- $c_i\ge1$ is the cost of the top attack, and $d_i\ge0$ is the cost of the counter to the opponent's top attack;
- $K_i$ is the *limit on counters*: the player may use at most $K_i$ counters in a row and must then attack or charge. $K_i$ is 0, any whole number, or $\infty$ for no limit;
- the *energy cap* is the most energy the player can hold. It is any whole number, or there is none.

The *run* $j_i$ of player $i$ is the number of counters he has just used in a row. The *state* consists of the two stocks and the two runs. Without limits the runs do not matter, and the state is $(n,m)$. No value of a limit or of a cap has a special role in this article. In the version that was first analysed, attacks at levels 1, 2 and 3 cost 1, 2 and 3, a charge adds 1, counters are free, and there is no limit on counters. The energy cap used there, and a limit on counters in the playable program of that time, are parameters here.

The cheapest way to survive a top attack is to counter it, if that is allowed, or to cancel it with one's own top attack. It costs

$$e_i=\min(d_i,c_i)\ \text{ if }K_i\ge1,\qquad e_i=c_i\ \text{ if }K_i=0 .$$

We put $\delta_i=c_i-e_i$. It is positive exactly when player $i$ has a usable counter that is cheaper than his top attack.

We write $s=n+m$ for the total energy and $z=n/s$ for player 1's *share*. A win pays 1, a loss pays 0, and a game that never ends pays a fixed number between 0 and 1, which is $\tfrac12$ in all computations. The *value* $P$ is what player 1 can guarantee under best play by both sides. We call it his win probability. That optimal play ends is proved only for free counters without a limit, under the costs $1,2,\dots,L$ and with a cap on energy (Theorem 6 of `research/PROOFS.md`, which we call the *supplement*). Otherwise the name is a slight abuse. For costly counters, optimal play can in fact go on for ever from some very small states (Section 8).

Without a cap on energy, the existence of a value rests on a general theorem of Martin (1998), which we cite without having read it. Our limit theorems bound what each player can guarantee and do not need the value to exist.

In game-theoretic terms this is a zero-sum *recursive game*: the players meet in a sequence of simultaneous-move games, and payment comes only at the end (Everett 1957, as restated in Hansen et al. 2012; see also Shapley 1953).

## 3. The law

### 3.1 The general law

Suppose player $i$ plays his top attack with probability $p$ whenever he may still counter, and always when he has used up his run of $K_i$ counters. From one attack to the next there are on average $1+(1-p)+\dots+(1-p)^{K_i}$ rounds. So he attacks in a fraction

$$f_i(p)=\frac{p}{1-(1-p)^{K_i+1}}$$

of the rounds. Here $f_i(0)=1/(K_i+1)$, and $f_i(p)=p$ if there is no limit. His mean spending per round is

$$S_i(p)=c_i\,f_i(p)+e_i\,\bigl(1-f_i(p)\bigr).$$

The law is the probability $P$ at which both stocks shrink in the same proportion:

$$\frac nm=\frac{S_1(P)}{S_2(1-P)} .$$

If $n/m$ is at most $S_1(0)/S_2(1)$, we put $P=0$, and if it is at least $S_1(1)/S_2(0)$, we put $P=1$. In between there is exactly one solution. We write $\Lambda(n,m)$ for the number defined in this way.

**Theorem L (general law).** *Let all costs be whole numbers and let $\delta_1$ and $\delta_2$ not both be 0. Let each player whose opponent has $\delta\ge1$ have a weaker attack that the opponent's counter to the top attack does not stop. Let the limits $K_1,K_2$ be any whole numbers or none, and let there be any energy caps or none. Then for every state with $s\ge1$, whatever the runs at the start,*

$$\bigl|\,P-\Lambda(n,m)\,\bigr|\ \le\ \min\left\{\frac{2^{20}\,C^6\,\bar K\,(1+\log s)}{s},\ \ \frac{2^{15}\,C^4}{\sqrt s}\right\}.$$

*Here $C$ is the largest of the costs $c_i$, $d_i$ and of the costs of the weaker attacks, where there are any. $\bar K$ is 1 plus the largest finite $K_i$ among the players with $\delta_i\ge1$, and 1 if there is none.*

The proof is in Appendix B. The version there is slightly stronger. It does not presuppose that a value exists, and it gives explicit strategies that *win* with at least the stated probability, whatever endless play is worth. The second bound does not contain the limits. So the law also holds along sequences of games in which the limits change with the stocks.

**Theorem L0 (winner takes all).** *Let $\delta_1=\delta_2=0$. So for each player, the counter costs at least as much as his own top attack, or he may not counter at all. Then player 1 wins for certain when $\lfloor n/c_1\rfloor>\lfloor m/c_2\rfloor$, and loses for certain when the inequality is reversed.*

Here $\lfloor x\rfloor$ is $x$ rounded down, so the player who can afford more top attacks wins. No weaker attack is needed. If the two numbers are equal, the theorem says nothing and the leftover energy decides.

*Status.* Theorems L and L0 were stated and proved in `research/COUNTER_LIMITS.md` (the *second supplement*). When the second test of Section 6 was run, Theorem L was still a conjecture, called Law KL in the project files. One AI system wrote the proof in two separate attempts and worked through it again. Two AI audits with code of their own then found no gap in it. They did find one false conjecture and several overstatements elsewhere in the same file, which were corrected. A last AI audit derived every step again and found no gap. No human has checked the proof.

### 3.2 Without a limit on counters

If neither player has a limit, the equation is linear in $P$ and can be solved. Put

$$A=c_2n-e_1m,\qquad B=c_1m-e_2n .$$

**Theorem 2 (no limit).** *Let $K_1=K_2=\infty$, let each player have a weaker attack, and suppose that not both $d_1\ge c_1$ and $d_2\ge c_2$. Then, with or without a cap on energy, for every state with $s\ge1$,*

$$\left|\,P(n,m)-\mathrm{clip}\!\left(\frac{A}{A+B},\,0,\,1\right)\right|\ \le\ \frac{64\,C^5\,(1+3C\log s)}{s}.$$

Here *clip* replaces a number below 0 by 0 and a number above 1 by 1. (If $A+B=0$, which needs an empty stock, the limit is 0 or 1 by the sign of $A$.) This is the most familiar special case of Theorem L. It has a closed formula, better constants and a shorter proof (Appendix A). Its number is that of the supplement, where winner-takes-all without a limit is Theorem 3.

**An example.** Let both players pay $c=3$ for the top attack and $d=1$ for its counter, and let $n=12$ and $m=8$. Then $A=3\cdot12-1\cdot8=28$ and $B=3\cdot8-1\cdot12=12$, so without a limit the law gives $28/40=0.70$. Player 1's energy share is only $0.60$. If each player may use at most two counters in a row, the law gives 0.84.

The law is a limit for large stocks and need not be accurate at 12 against 8. With a weaker attack of cost 1, and every counter costing 1, the solved value is 0.708 without a limit and 0.763 with the limit of two. If the counter to the weaker attack is free instead, the first of these is 0.693. These three values are the same without an energy cap and with a cap of 20 or 24. The limit does not depend on that cost, but solved values do (Section 6.1).

### 3.3 Special cases and consequences

Table 2 lists special cases.

| Rules | Limit of player 1's win probability |
|---|---|
| Free counters, equal attack costs, no limit | $\dfrac{n}{n+m}$, the energy share |
| Free counters, unequal attack costs, no limit | $\dfrac{n/c_1}{n/c_1+m/c_2}$, the share of affordable top attacks |
| Free counters, equal attack costs, at most one counter in a row for both | $\mathrm{clip}(3z-1)$ |
| Equal costs $c>d$ for both, no limit | $\mathrm{clip}\!\left(\dfrac{(c+d)z-d}{c-d}\right)$, linear in the share |
| $\delta_1=0$, $d_2<c_2$, no limit for player 2 | $\mathrm{clip}\!\left(\dfrac{c_2-c_1m/n}{c_2-e_2}\right)$, linear in $m/n$ |
| $\delta_1=\delta_2=0$: dear counters or none | 1 if $n/c_1>m/c_2$, 0 if $n/c_1<m/c_2$ (Theorem L0) |

*Table 2. Special cases of the law. In the fourth row the chance is 0 up to the share $d/(c+d)$ and then rises with slope $(c+d)/(c-d)$. In the last row nothing is said when the two ratios are equal.*

**Certain loss.** The number $S_1(0)=(c_1+K_1e_1)/(K_1+1)$ is the least mean cost at which player 1 can go on surviving top attacks ($e_1$ without a limit). The law is 0 exactly when $n/m\le S_1(0)/c_2$. If $S_1(0)>0$, player 1 then loses for certain, except on a strip of bounded width at the edge of this region (Appendix B, Lemma 4). With free counters, equal attack costs and the same limit $K$ this is the region of shares up to $1/(K+2)$.

**How much a limit matters.** *Let $K_i\ge1$ for both players, and let $\Lambda_\infty$ be the law for the same costs without limits. Then $|\Lambda-\Lambda_\infty|\le1/(1+K)$, where $K$ is the smaller limit among the players with $\delta_i\ge1$* (Corollary 3 in Appendix B). So the law without limits is the limit of the general law as $K$ grows, and no value of $K$ marks a change of behaviour. With free counters and equal costs the shift is $1/(K+2)$ at the share $1/(K+2)$, so the bound is nearly sharp.

**Caps.** An energy cap does not enter the law. It can change the value of a given state, and noticeably so if the cap is small. Under the assumptions of Theorem L the change tends to 0 as the smaller cap grows (Theorem Cap, Appendix C.1).

For free counters without a limit, attack costs $1,\dots,L$ with $L\ge2$ and no difference between the players, there is a separate proof with a much better constant (Theorem 1, proved in the supplement): the distance from $n/(n+m)$ is at most $L(2+\log s)/(2s)$.

Theorem L0 leaves open who wins when both players can afford the same number of top attacks. If both have the same attack costs, more can be said: the player with more energy wins for certain, whatever the limits on counters, if every counter that his opponent may use costs at least as much as the attack it stops (Proposition 3′ in Appendix A). This includes an opponent who may not counter at all. The statement also assumes that a charge adds 1, that weaker attacks cost at least 1 and no more than the top attack, and that any energy cap is at least the cost of the top attack.

![Player 1's win probability against his energy share, for four ratios of counter cost to attack cost. Solved points lie on the predicted lines.](figures/fig1_law_vs_share.svg)

**Figure 1. Dearer counters turn a proportional contest into winner-takes-all.** No limit on counters. Points are solved games at total energy 240, with top attack cost 3 and counter cost 0, 1, 2 or 3 for both players. The weaker attack costs 1. Lines are the limits of Theorem 2 and, for $d/c=1$, of winner-takes-all. Over all 241 splits of the energy, the largest distance between solved value and line is 0.0094, 0.0022, 0.0029 and 0. For $d/c=1$ and equal stocks the value is $\tfrac12$. These settings were not part of the tests in Section 6.

![Player 1's win probability against his energy share, for no limit on counters and limits of 3, 1 and 0. Solved points lie on the predicted lines, which get steeper as the limit gets stricter.](../limit_test/fig_limits.svg)

**Figure 2. A stricter limit on counters has a similar effect.** Points are solved games at total energy 240, with free counters, top attack cost 2 and the same limit $K$ for both players. The values of $K$ are examples. Both runs start at 0. Lines are the law of Theorem L and, for $K=0$, the jump of Theorem L0. Leaving out equal stocks, the largest distance between solved value and line is 0.0053 without a limit, 0.0094 for $K=3$, 0.0082 for $K=1$ and 0 for $K=0$. The figure is an illustration, not a test.

## 4. Why the law is true

### 4.1 Intuition

Suppose the state is worth $p$ to player 1. When stocks are large, one round changes little unless it ends the game, so the immediate clash comes first.

**How often must one attack?** Every action other than the top attack and its counter loses at once to a top attack. So with large stocks both players almost always use only these two. Suppose player 1 may still counter. He plays his top attack with probability $x$ and otherwise the counter to the top attack. If player 2 replies with a *weaker* attack, player 1 wins when he attacked and loses when he countered. He therefore wins with probability $x$. This must be at least $p$, or the weaker attack would be a bargain for player 2. So $x\ge p$. In the same way player 2 must attack with probability at least $1-p$. The weaker attack is a threat that keeps both players honest.

**What does a limit do?** A player who has used up his run of counters has only the top attack left as an answer. So he attacks at least with probability $p$ while he may counter, and always when he may not. His fraction of attacks is $f_i(p)$ instead of $p$.

**Why not attack more?** Attacking costs $c_i$, while the cheapest answer costs $e_i$. If the counter is cheaper than the top attack, extra attacks waste energy. So each player attacks just often enough, and the mean spending per round is $S_1(p)$ for player 1 and $S_2(1-p)$ for player 2. If $d_i\ge c_i$, or if player $i$ may not counter at all, his cheapest answer is the top attack itself, and his spending is $c_i$ whatever $p$ is.

**Balance.** Along optimal play the state must stay worth $p$ on average. If the worth depends only on the share, the share must not drift, so the two stocks must shrink in the same proportion:

$$\frac nm=\frac{S_1(p)}{S_2(1-p)},\qquad\text{and without limits}\qquad\frac nm=\frac{c_1p+e_1(1-p)}{c_2(1-p)+e_2p}.$$

Solving the second equation for $p$ gives $p=A/(A+B)$.

One feature stands out when both counters are cheaper than the top attacks and there is no limit. In that case the player who is ahead in winning chances attacks more often, with probability close to his chance of winning, in the strategy of the proof and in solved games. That *every* optimal strategy looks like this at large stocks is a conjecture. Without the condition the statement is false. For costs $(c_1,d_1,c_2,d_2)=(3,4,4,1)$ and 50 energy each, player 1 is behind (solved win probability 0.353, limit 1/3). Yet he plays the top attack with probability 0.94, and player 2 with probability 0.65.

**What drops out.** The *size* of a charge drops out, and with it the cap. A player who charges loses at once to any attack. It is proved that in contested states with large stocks no optimal mixture of either player charges (corollary of Theorem N in the second supplement, Section 7.3; checked by AI only). The weaker attack is played rarely, with probability of order $1/s$, so its cost is negligible. The wins and losses it causes are of the same order as the drift of the share, but they cancel: measured from $p$, the rare weaker attacks win and lose equally much on average, so they do not disturb the balance.

### 4.2 Outline of the proof

The argument above is only motivation, and the proof does not use it. The proof builds a strategy for player 1 and shows that it wins often enough against every reply. Appendix A gives the full text for games without a limit, where the formulas are explicit. Appendix B treats all limits.

**Step 1: a certificate.** Let $f$ be a function of the state with values between 0 and 1, and set $f=1$ after a win and $f=0$ after a loss of player 1. Suppose player 1 has a strategy that depends only on the state, such that (i) against every action of player 2, the expected value of $f$ after one round is at least its present value, and (ii) wherever $f>0$ he never charges and plays the top attack with probability at least $f$. Then he wins with probability at least $f$. The reason is that $f$ along the play cannot fall on average, so it converges. Endless play with $f$ staying positive would need infinitely many paid attacks without charging, which a finite stock cannot support.

**Step 2: the candidate.** The law with a small penalty is the candidate. Without limits it is

$$f=\frac{A-\psi(s)}{A+B},\qquad \psi(s)=48\,C^5\log s+16\,C^4,$$

wherever this is positive and player 1 does not already win by force. Put $f=1$ where player 1 wins by force by repeating the top attack, and $f=0$ everywhere else. The term $\psi$ is small compared with $s$. With limits there are two changes. First, $f$ is defined as the zero of an equation and not by a formula. Second, the law is applied to *effective stocks*. A player who has already used some of his counters is closer to a forced attack. The extra energy that he will soon have to spend is subtracted from his stock. With this correction the mean spending of a player per round is the same at every run.

**Step 3: the strategy.** Where the candidate is between 0 and 1, player 1 plays the top attack with probability about $f$ while he may counter, and the weaker attack with a probability of order $1/s$. This small probability depends on the *opponent's* run. It is largest when the opponent has just attacked, and it is zero when the opponent may not counter any more. Otherwise player 1 plays the cheaper of the counter and the top attack.

**Step 4: two columns.** If player 2 plays anything except his top attack or the counter to player 1's top attack, the top attack wins at once, and (i) holds. Two replies remain. In both, the terms of order $1/s$ cancel exactly at every pair of runs, once the weaker attack has the right weight. Its gain against the counter pays for the energy lost on countered attacks. What is left has order $1/s^2$, and the growth of the penalty covers it.

**Step 5: the ends.** Where the law is clipped to 1, except for a thin edge that the penalty takes care of, player 1 wins for certain by always playing the top attack, because player 2 runs out of answers first. States where player 2 cannot afford his top attack are treated separately.

**Step 6: exchange the players.** The same construction for player 2 bounds the value from above.

The constants are far from sharp. For costs up to 3, the bound of Theorem 2 exceeds 3000 at total energy 240, so it says nothing there. It falls below 0.1 only at about 24 million. The bounds of Theorem L are weaker still: even for costs up to 2 and no limits they say something only above about $10^9$. Solved games are far closer to the law than the theorems promise. At the stocks of solved games the support for the law is computation, not the bound.

## 5. The weaker attack holds the law together

This section assumes no limit on counters, except where one is named.

Without a weaker attack, the counter to the top attack is safe. No attack punishes a player who counters. The only price is the energy the counter costs. The first inequality of Section 4.1, $x\ge p$, then has no basis.

With one attack level and free counters, either player can counter for ever, and the game is a draw at every stock. With one attack level and counters that cost something, but less than the attack, the limit is a contest of endurance: player 1's win probability tends to 1 if $n/e_1>m/e_2$ and to 0 if the inequality is reversed.

![Win probability against energy share at the same costs, with and without the weaker attack. With it, the points follow the law. Without it, they follow a much steeper curve.](figures/fig3_weak_attack.svg)

**Figure 3. Without the weaker attack the law fails at the same costs.** In both games the top attack costs 3, its counter costs 1 and total energy is 240. The weaker attack, where present, costs 1. With the weaker attack the largest distance from the law is 0.0022. With the weaker attack removed for both players it is 0.246. On a grid of stored runs this distance grows with stock: 0.126, 0.187 and 0.247 at total energy 60, 120 and 240. There it is measured, as in Section 6, over all states within 1 of the stated total, which is why the last value differs slightly from 0.246.

The exact condition is as follows (Theorem LK and Corollary N in `research/MECHANISM.md`). Leave the winner-takes-all case aside, and let there be no limit on counters. The limit in Theorem 2 is correct at every fixed share strictly between 0 and 1 *if and only if*, for each player $i$, either

- his counter costs at least as much as his own top attack ($d_i\ge c_i$), so that he never needs it, or
- his opponent has a weaker attack that this counter does not stop.

So the weaker attack is needed exactly where there is a cheap counter to punish. If the condition fails, a different explicit law takes over. Counters that also stop all weaker attacks have the same effect on the limit as removing those attacks, provided all counters of that player cost the same. The condition concerns the limit only, not the error bound of Theorem 2.

Two restrictions apply to this result. States at which the limiting curve jumps are excluded. If both counters are free and exactly one player has an effective weaker attack, the proof there also needs a cap on the opponent's energy, and a cost of at least 1 for those attacks of his that beat the weaker attack. A later argument covers this case without any cap on energy (second supplement, Section 8.5).

**With limits on counters.** The weaker attack has the same role. If player 2 has no weaker attack that gets past player 1's counter, player 1 may attack as rarely as his limit allows. Then $S_1(P)$ in the law is replaced by the constant $S_1(0)$, and in the same way with the players exchanged. If neither player has one, this gives winner-takes-all with the jump at $n/m=S_1(0)/S_2(0)$, except when both numbers are 0. This is proved as a limit only, away from jumps, without caps, and for rules in which the opponent's stock does not decide which counters are legal (second supplement, Section 8.5). Convergence is slow: in two solved games the largest error was still 0.18 and 0.35 at total energy 560.

*Status.* An AI agent without access to the working notes audited the proofs of the condition without limits and found no gap in this condition. It did find a false statement elsewhere in the same file, which has been corrected. Passages added after the audit have not been audited, and no human has checked the proofs. The two later results were checked by AI audits of the second supplement.

## 6. Two numerical tests fixed in advance

The first test concerns the law without limits on counters (Theorem 2). The second concerns the general law with limits (Theorem L).

### 6.1 First test, no limits: design

When this test was run, Theorem 2 was still a conjecture. We had already changed it once: a first version used $d_i$ where the law now has $e_i=\min(d_i,c_i)$, and that version had failed. The claim, the settings and the pass rule were therefore written to a file, `research/PREREGISTRATION.md`, before the runs.

- **Settings.** Forty cost settings $(c_1,d_1,c_2,d_2)$ were drawn at random, with $c_i$ from 1 to 6 and $d_i$ from 0 to 6. Settings used earlier and winner-takes-all settings were left out. The weaker attack costs 1 and there are two attack levels. In these and all other solved games with two attack levels in the main text, both counters of player $i$ cost $d_i$ and a charge adds 1, unless the text says otherwise. A solver needs a finite game, so there is an energy cap: $M$ in both tests, and 60 or 100 in the small examples of Sections 3, 4.1, 8 and 9. The examples solved with `src/model/exact.py` (0.763 and 0.693 in Section 3.2, $V(2,1)$ in Section 8) have no cap. The caps are choices for computing and not part of the law.
- **Measure.** For total energy $M=60$, 120 and 240, $E(M)$ is the largest distance between the solved value and the law over all states with total energy within 1 of $M$.
- **Rule.** The law counts as *supported* if $E$ falls at both doublings in all 40 settings and the median of $E(240)/E(120)$ is below 0.75. It counts as *falsified* if this ratio exceeds 0.9 in any setting and the result survives a second solution method. Anything else is inconclusive.

### 6.2 First test: result

The rule returned *supported*. The error fell at both doublings in 40 of 40 settings. The median ratio was 0.521, with a range from 0.428 to 0.670.

| Total energy | Smallest error | Median error | Largest error |
|---|---|---|---|
| 60 | 0.010 | 0.075 | 0.195 |
| 120 | 0.006 | 0.041 | 0.077 |
| 240 | 0.004 | 0.020 | 0.049 |
| 480 (added later) | 0.003 | 0.010 | 0.037 |

*Table 3. First test: worst-case error $E(M)$ over the 40 settings. The last row was not part of the frozen test.*

![Largest error of the law against total energy on logarithmic scales, one grey line for each of the 40 settings, with the median in blue. All lines fall.](figures/fig2_error_vs_stock.svg)

**Figure 4. First test: the error falls at every doubling of energy, in all 40 settings.** The shaded region at total energy 480 was added after the frozen test. The dashed line is a guide of slope $-1$ at an arbitrary height, not a bound. Theorem 2 proves the slightly slower rate $\log s/s$.

The first version of the formula fails clearly: in the 14 settings (12 distinct new games) where it differs from the law, its error at total energy 240 lies between 0.27 and 0.99.

### 6.3 What the first test does not show

- **Limited power.** We applied the same rule afterwards to laws that are wrong on purpose. It still returned *supported* for some that differ from the true law by up to 0.0125 in win probability. The test rejects gross errors, not small ones.
- **Thirty-eight games, not forty.** A counter that costs at least as much as the top attack is never needed, so two of the 40 settings duplicate other games. The verdict is the same on the 38 distinct new games.
- **Timing rests on file times.** The preregistration was not placed in a public registry or committed to version control. That it came first is shown only by the time stamps on the files.
- **Disclosures.** A first full run was stopped, before its results were read, to repair a numerical routine. Errors of four settings at total energy 30 and 60 were seen while the solver was being timed. Both points are self-reported.
- **A rule for the whole set.** The verdict *supported* applies to the 40 settings together. It is not 40 separate confirmations.

### 6.4 Second test, with limits on counters

When this test was run, the general law was a conjecture. The claim, the settings and the pass rule are in `research/PREREGISTRATION_LIMITS.md`. This file was committed to version control before any run on these settings (commit `0e4f012`). It was not placed in a public registry. The commit time comes from the local clock, and the first three commits of this work all carry the same time. So the order is self-reported here too.

- **Settings.** Twenty-four settings $(c_1,d_1,c_2,d_2,K_1,K_2)$ were drawn at random, with $c_i$ from 1 to 6, $d_i$ from 0 to 6, and $K_i$ from 0 to 5 or no limit. Settings solved earlier were left out, and so were settings that are winner-takes-all or have no limit on either side.
- **Measure.** $E(M)$ is as in Section 6.1, taken also over all starting runs, for $M=40$, 80 and 160.
- **Rule.** *Supported*: $E$ falls at both doublings in all 24 settings and the median of $E(160)/E(80)$ is below 0.75. *Falsified as stated*: any setting has a ratio above 0.9 that survives a second solution method. Anything else is inconclusive.

**Both conditions were met.** The error fell at both doublings in 24 of 24 settings, and the median ratio was 0.529. But one setting, $(6,1,1,0,0,5)$, had the ratio 0.921, and a second solution method gave the same number. The registered rule does not say which condition wins. So the test did not end cleanly, and we do not report it as a success.

| Total energy | Settings | Smallest error | Median error | Largest error |
|---|---|---|---|---|
| 40 | 24 | 0.048 | 0.177 | 0.544 |
| 80 | 24 | 0.014 | 0.105 | 0.333 |
| 160 | 24 | 0.011 | 0.055 | 0.161 |
| 320 (added later) | 24 | 0.006 | 0.029 | 0.112 |
| 640 (added later) | 16 | 0.003 | 0.017 | 0.059 |

*Table 4. Second test: worst-case error $E(M)$. The last two rows were added after the result was known. The 16 settings at 640 were chosen because they were cheap to solve.*

**Power.** The same rule was applied to three laws that are wrong on purpose.

| Law | Error falls twice | Median $E(160)/E(80)$ | Settings with a ratio above 0.9 |
|---|---|---|---|
| Theorem L | 24 of 24 | 0.529 | 1 |
| No limits | 13 of 24 | 0.966 | 17 |
| $K_i+1$ in place of $K_i$ | 18 of 24 | 0.878 | 9 |
| $K_i-1$ in place of $K_i$ | 15 of 24 | 0.905 | 13 |

*Table 5. The pass rule applied to the law and to three wrong laws.*

None of the wrong laws meets the condition for support. All of them meet the condition for rejection, but so does the law under test. So only the first condition separates them. At total energy 160 the law with $K_i+1$ had a smaller error than the law under test in two settings.

**Seen after the result.** In the setting with ratio 0.921 the error was 0.138, 0.063, 0.058, 0.020 and 0.011 at total energy 40, 80, 160, 320 and 640. In this setting the game is open only where player 2 holds little energy, and the worst states have 1, 2 and 5 units for him at the three registered stocks. So the ratio compares states of different kinds. In all 24 settings the error at 320 was below that at 160, and in the 16 settings solved at 640 it was lower again. This suggests that one ratio of largest errors is a poor reason to reject. It cannot change the outcome of the registered rule.

**Other limits.** Two of the 24 settings are the same case, and in one more setting all four laws agree. So 22 different cases can tell the law from the wrong ones. In 21 settings the solver uses values at two very small states that were proved by hand and checked by one other AI reviewer.

### 6.5 What the tests are for now

Both laws now have a written proof. The support for them rests on the proofs, not on these tests. The tests check proofs and code against each other and show the size of the error at stocks of a few hundred.

## 7. Relation to earlier work

**The share formula in other games.** That win probability equals resource share under optimal play is not a new phenomenon.

- In the *noisy duel*, two players with several bullets approach each other and decide when to fire, and every shot is heard. According to a survey by Teraoka (2012), the case of equal accuracies was treated by Karlin (1959), and Fox and Kimeldorf (1969) solved general accuracies. Their recursion, as restated by Positselskaya (2007), gives the win probability $m/(m+n)$ exactly for equal accuracies with $m$ and $n$ bullets. That closed form is a corollary we derived. We have not found it stated in print. The abstracts of Kimeldorf and Lang (1977, 1978) announce asymptotic relations among the two ammunition stocks and the value of the duel. They may already contain a large-stock share law for duels. We have not read the papers. We also could not open a series of papers on noisy duels by S. Trybuła, for example Trybuła (1988, 1995).
- In *stake-governed tug-of-war* (Fu, Hammond and Pete), players spend limited stakes to win turns, and each turn is an assumed lottery in proportion to the two stakes. If one move decides the game, each player stakes everything, and the value is the share of the total fortune. In this case the share comes directly from the assumed lottery. The remark on one move is our reading of their formula.
- In fair two-person *red-and-black*, a gambling game, the chance of winning equals the share of the money (Pontiggia 2005), as in the classical gambler's ruin problem.
- Simple attrition without any strategic choice also gives $n/(n+m)$, if each remaining unit is equally likely to be the next one lost. This is an elementary calculation made here. We found no printed source for it.

The rules of our game allow energy to be rebuilt. But in contested states with large stocks nobody does so, and the limit does not depend on it. The differences from the noisy duel are that both players move at the same moment, that a named counter exists and has a cost, and that no hit probability is assumed. All randomness comes from the players' mixed strategies.

**Contest functions.** For equal costs $c>d$ and no limit on counters, our curve has the same functional form as the relative-difference contest function of Beviá and Corchón (2015), with parameters fixed by the attack and counter costs. The economic object is different. A contest function takes efforts that the players choose. Our curve takes starting stocks that are given. It would serve as a contest function in the usual sense only if an earlier stage were added in which players buy their stocks at a cost. We do not analyse that stage. With unequal costs our curve is also not symmetric between the players, whereas Beviá and Corchón assume a symmetric form. Cubel and Sánchez-Pagés (2016) derive related forms from axioms. When exactly one counter costs at least as much as its player's top attack and the other player has no limit, the curve is linear in the energy ratio instead of the share. According to Beviá and Corchón, forms of that kind appear in Alcalde and Dahm (2007), which we have not read. Many foundations for contest functions have been proposed, among them axioms, noise, optimal design and tug-of-war (Jia, Skaperdas and Vaidya 2013; Häfner 2012). So the curve is not a new contest function, and our game is not the first strategic foundation of one.

**Contests with fixed budgets.** In economics, contests in which two players spread fixed budgets over a sequence of battles are close to our setting. Klumpp, Konrad and Solomon (2019) treat, according to Klumpp (2021), the case in which a fixed number of battle wins decides the contest. Klumpp (2021) himself treats tug-of-war, where a lead of a fixed number of wins decides it. In his equilibrium the chance of winning a single battle stays constant along the path. This can be compared with the balance argument of Section 4.1, where the worth of the state stays constant on average. In the gladiator game of Rinott, Scarsini and Yu (2012), teams divide a fixed total strength among their fighters. These papers assume a function that gives the chance of winning each battle or fight. We assume none.

**Bidding games.** In bidding games on graphs, studied in computer science, players bid for the right to move. In the all-pay versions both bids are lost, as energy is here (Avni, Ibsen-Jensen and Tkadlec 2020; Avni, Jecker and Žikelić 2021). In first-price bidding games of the poorman type (the winning bid is paid to the bank) with a long-run average payoff, the budget share acts as the bias of an equivalent random-turn game (Avni, Jecker and Žikelić 2021). That is a share result for an average payoff, not for the chance of winning. The results we read there do not state a share law for the win probability. An early relative is the *game of survival* of Milnor and Shapley (1957).

**The hand game.** Small versions have been solved or partly analysed before, mostly outside journals: by Joharapurkar, Purser and Sump (2017), Kamer (2021), Epirito (2022), KamijouToumaKun (2023) and merogame (2026). Epirito's numbers were disputed in the comments, and the author accepted a correction. The repository of KamijouToumaKun warns that some of its results are unstable. We claim no priority for solving the game.

**What may be new.** That an unpunished block leads to endless play, and that a second weapon removes this, is noted informally by Epirito (2022), where the second weapon is a stronger one. We are not aware of an earlier statement of the exact condition in Section 5, or of the case where the second attack is weaker. Nor are we aware of an earlier game-theoretic derivation in which attack and counter costs, or a limit on consecutive counters, determine the shape of the curve. This is absence of evidence after a limited search. In particular, we have not read Fox and Kimeldorf (1969, 1970), Kimeldorf and Lang (1977, 1978) or Karlin (1959) in full. They must be read before any claim of novelty is made.

## 8. Limitations

**Small stocks.** The law is about large stocks. Take three attack levels of costs 1, 2 and 3 and free counters, with no limit on counters and no cap. A player with 2 energy against 1 then wins with probability 0.744. The share formula gives 0.667. On the scale used in game theory, where a win counts $+1$ and a loss $-1$, this is a value of $V(2,1)=0.4885$ against 0.333. With two attack levels of costs 1 and 3 and free counters, the largest error over all splits of the energy is 0.158 at total energy 10, 0.099 at 20 and 0.050 at 40. With limits on counters the errors can be larger (Table 4). At such stocks the solved values should be used and not the limit. The solver in the repository takes any setting of the parameters.

**What the law assumes.** Costs are constant whole numbers, and a limit concerns counters in a row. Other rules with a memory, such as a cooldown, can follow other laws. Some of them are treated in Appendix C.3.

**Endless play.** When counters cost energy, optimal play from some very small states can go on for ever, and the equations for the value can have several solutions (Proposition 8 of the supplement). This does not affect Theorems 2 and L. They cover every solution, and they bound the chance of endless play under the explicit strategies by twice the error bound (Appendices A.4 and B.1).

**Other open points.** The rate $\log s/s$ may not be the best possible, and we do not know whether the true error grows with the limits on counters. We do not know whether every optimal strategy looks like the one in the proof. We studied two players, one resource and constant costs, and we have no data on human play.

## 9. What an experiment with people could test

The theorem says what optimal players would do. Whether people come close is an open question. We found data on rock-paper-scissors (Batzilis et al. 2019; Brockbank and Vul 2021), on one-shot matrix games (Zhu et al. 2025) and on minimax play in the laboratory (Binmore, Swierzbinski and Proulx 2001), but none on a charge, attack and counter game. Such a game would suit an experiment, because the optimal strategy can be computed for every state and the counter cost and the limit on counters are two dials. The main question would be whether the win rate steepens as counters get dearer. A second one is whether players who are ahead attack more often. That prediction holds only if both counters are cheaper than the top attacks and there is no limit on counters. In large games the rate is then close to the player's chance of winning. At 12 against 8 the solved rate is about 0.1 lower (0.56 at counter cost 0 and 0.61 at cost 1). With limits, and with both counters cheaper than the top attacks, the strategy of the proof attacks in the fractions $f_1(P)$ and $f_2(1-P)$ of the rounds, and the order can reverse. For $P=0.45$, a limit of $K_1=1$ and no limit for player 2, player 1 is behind but attacks in 0.65 of the rounds, against 0.55 for player 2. A third is whether removing the weaker attack moves play towards constant countering. Predictions should come from the solved game at the stocks used, not from the limit (Table 6). A failure would not refute the theorem. It would show that optimal play is a poor description of people in this game.

| Counter cost | Win probability, solved | Win probability, limit | Top attack in the first round, solved |
|---|---|---|---|
| 0 | 0.359 | 0.400 | 0.33 |
| 1 | 0.292 | 0.300 | 0.27 |
| 2 | 0.000 | 0.000 | not informative |

*Table 6. Predictions, without a limit on counters, for a player with 8 energy against 12. The top attack costs 3 and the weaker attack costs 1 for both players. In the last row the state is lost against a best opponent, so the solver's choice of action carries no information.*

## 10. Methods

**Solving a game.** At each state the two players face a matrix game whose entries are 1, 0 or the value of the next state. The solver updates all states again and again until the values settle. It starts once from an upper bound and once from a lower bound, so the true value stays between the two runs. At the end, the distance between them was at most $3.4\times10^{-12}$ at every state of the 120 runs of the first test. In the second test the two runs agreed within $2.5\times10^{-10}$ at every state up to total energy 160. The arithmetic is ordinary double precision, so these brackets hold up to rounding and are not formal proofs.

**Several solutions.** With costly counters, starting from the plain bounds 0 and 1 can leave a gap that never closes. The starting bounds therefore use two proved facts about small states: which states a player can hold without ever losing, and which he can win with probability arbitrarily close to 1.

**Checks of the solvers.** In the first test the solution was compared with discounted versions of the game, with a separate statement of the rules solved by a standard linear-programming routine, and with the players exchanged. An AI reviewer reported that a separately written solver reproduced all 120 errors to $1.4\times10^{-12}$. That solver is not in the repository. For the second test the rules, the solver and the law were written anew, a second program with a standard linear-programming routine checked the result, and an AI reviewer reproduced the errors with a further solver, which is not in the repository either.

**Checks of the proofs.** The strategy in the proof of Theorem 2 was tested with the proof's own constants against every action of the opponent, at 120,000 sampled states in 450 random cost settings, in 60-digit arithmetic. Condition (i) never failed. When the logarithmic penalty was removed on purpose, the checker reported failures, as it should. The strategy in the proof of Theorem L was tested in the same way, at more than 100,000 states with random costs, limits and runs, again without a violation. Strategies that were wrong on purpose failed. Such samples can expose errors but do not replace the proofs.

**Reviews of the proofs.** The history of the proof of Theorem L is given in Section 3.1. For Theorem 2, two AI reviewers separately derived the proof again. A third then audited the proof document without other material. None found a gap in Theorem 2. The first two reviewers also showed that, with costly counters, the value equations can have several solutions and optimal play need not end. Both questions had been listed as open.

**Small-stock values.** The numbers for two attack levels in Section 8, the value 0.708 in Section 3.2 and Table 6 were computed for this article with the solver of the first test, at an energy cap of 60. Three numbers come from the solver in `src/model/exact.py`, without a cap: 0.763 in Section 3.2 (a limit of two counters), 0.693 in Section 3.2 (counters of cost 0 and 1 to the weaker and to the top attack; the first solver has only one counter cost per player) and $V(2,1)$ in Section 8. Its upper and lower bounds were less than $10^{-7}$ apart. It also gives 0.708. An AI reviewer reproduced Table 6 and the errors at total energy 10 and 20 with a separately written solver, which is not in the repository. The example without a limit in Section 3 is the second row of Table 6 with the players exchanged. The error at total energy 40 has had no such second check. The example with 50 energy each in Section 4.1 was computed with the same solver at a cap of 100.

**Rerun.** For the review of this draft, an AI reviewer reran the project's own code in a separate copy. The decision script gave the same verdict. In a later pass all 120 runs of the first test were solved again; the errors agreed to $4\times10^{-15}$. The 40 runs at total energy 480 were repeated later still and agreed to $5\times10^{-15}$. All runs of the second test, with the later stocks, were made again with the stored code, and the stored errors came out the same. This checks that the results can be reproduced. It is not independent confirmation.

## 11. Data and code

Everything is in the project repository: <https://github.com/sinmentis/AlphaYun>. The code, proofs and results described here are those of commit `adfc51f` on the branch `research/energy-share-law`.

- `research/README.md`: an index of the folder, with the commands that rerun each part.
- `research/PROOFS.md`: the supplement, with the proofs of Theorems 1 to 7 and Propositions 3′ and 8.
- `research/COUNTER_LIMITS.md` and `research/limits_check/`: the second supplement, with the general law, energy caps and rules with memory, and its checks.
- `research/MECHANISM.md` and `research/GENERAL_THEOREM.md`: the proofs for Section 5 and Appendix C.2, with their review status.
- `research/PREREGISTRATION.md` and `research/law_test/`: the first test, its results (`results.csv`, `decision.csv`) and the later runs at total energy 480.
- `research/PREREGISTRATION_LIMITS.md` and `research/limit_test/`: the second test, its results (`RESULTS.md`, `results.csv`) and the later runs at 320 and 640.
- `research/proofs_check/`, `research/mechanism/` and `research/universality/`: checks and further computations.
- `src/model/exact.py` and `src/model/limit.py`: a solver for any setting of the parameters, which reports when its bounds do not meet, and the limit law where the program knows one.
- `research/paper/`: `make_figures.py` draws the figures, except Figure 2, which comes from `research/limit_test/make_figure.py`. `build.py` produces the web version of this article.

Some checks were made by AI reviewers with their own code, which is not in the repository. The text describes them as reports.

## 12. Use of AI

The proofs, solvers, tests, figures, literature search and text of this draft were produced by AI agents (Claude, by Anthropic, run in Claude Code). The "reviews" and "audits" in this article were also made by AI agents. They worked separately, but systems of the same kind can share blind spots, so their agreement is weaker evidence than that of independent human experts. No human mathematician has verified the proofs. Before submission, a human expert should check at least Appendices A and B and the proof of the condition in Section 5 (`research/MECHANISM.md`), and the human authors should confirm every statement and reference. Claude is listed as an author to show plainly who did this work. An AI system cannot take responsibility for an article, and many journals do not accept one as an author, so the author list may have to change for a submission.

**Contributions.** rlsn wrote most of the original project and its 2024 report, started this work, and decided that the limits and caps should be free parameters. sinmentis contributed code to the original project. Claude did the work described in the previous paragraph.

**Funding and competing interests.** Not yet declared.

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

## Appendix A. Proofs for games without a limit on counters

This appendix contains complete proofs of Theorem 2 and of winner-takes-all without a limit (Theorem 3). There is no limit on counters here, except in Proposition 3′. Appendix B covers all limits and uses Lemma 1. Apart from section and equation numbers and a few linking sentences, the text is that of Sections 1, 2, 4 and 5 of the supplement, which AI reviewers checked. Proposition 3′ was made more general after that. An AI referee checked its extension to limits. Its condition on costs was then weakened from "at least the cost of the top attack" to "at least the cost of the attack it stops", and this step has been tested by computer only. No human has checked the appendix. Here $T$ is the top attack, $D_T$ the counter to it, and $w_i$ the chosen weaker attack of player $i$. In Lemmas 1 and 2 the letter $z$ stands for a state and not for a share.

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

**Proposition 3′.** Let both players have the same attack costs $1\le a(1)\le\dots\le a(L)=c$, let Charge give 1, and let any cap be at
least $c$. Each player may have any limit on counters in a row, or none. Let every counter that player 2 may use cost at least as much as
the attack it stops. (If he may use no counter at all, this holds.) Then player 1 wins with probability 1 whenever $n>m$.

*Proof.* If $n\ge a(1)$, player 1 plays the strongest attack he can afford, $A_j$. Any stronger attack costs more than $n>m$, so
player 2 cannot play it. He survives only with $A_j$, at cost $a(j)$, or with $D_j$, if he may use it, at cost at least $a(j)$. So the lead $n-m$ does not
shrink, and $m$ falls by at least 1. If $n<a(1)$, player 1 charges. Player 2, with $m<n<a(1)$, can neither attack nor counter,
so he charges as well and the lead is kept. This continues until $n=a(1)>m$. At that moment player 1 attacks, and player 2 can pay for
no answer, so a phase of charging always ends with a win of player 1. Suppose the game never ended. Then there would be no charging phase, so every round would be an
attacking round, and $m$ would fall by at least 1 in each. This is impossible. Player 1 never counters, so the cost of his own counters and his
own limit do not matter. A limit for player 2 only takes replies away from him. $\square$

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

## Appendix B. Proof of the general law

This appendix proves Theorems L and L0 and Corollary 3. The text is that of the second supplement (`research/COUNTER_LIMITS.md`, Sections 1.4, 2.4, 2.5 and 3 to 6), with new numbers for sections, equations and lemmas. AI reviewers checked it, and no human has. Letters have the meaning given here and not that of Appendix A, where the two differ. For instance, $\kappa$ is now a bound on curvature, and $A$ and $D$ are constants of the proof.

### B.1 Rules and full statement

The rules and parameters are those of Section 2. All costs are whole numbers. $T$ is the top attack, $D_T$ the counter to the opponent's top attack, and $w_i$ one chosen weaker attack of player $i$, at cost $a_i\ge0$. The run is $j_i\in\{0,\dots,K_i\}$. If $K_i=\infty$ we set $j_i=0$ always. A state is $(n,m,j_1,j_2)$.

The proof uses three facts about runs only: the top attack sets the run to 0, a $D_T$ that is played raises it by exactly 1, and $D_T$ is illegal when $j_i=K_i$. Charge, the top attack and the weaker attack are never blocked by the run. What another action does to the run does not matter. The proof holds with and without the rule that a counter needs an opponent who can afford the named attack.

Endless play pays a fixed $\nu\in[0,1]$. $\underline P$ and $\overline P$ are the lower and the upper value: what player 1 can secure, and what player 2 can hold him to. We do not assume that they agree.

Let $e_i$, $\delta_i$, $f_i$ and $S_i$ be as in Sections 2 and 3.1, so that $S_i(a)=e_i+\delta_if_i(a)$. For $\delta_1+\delta_2\ge1$ and $s\ge1$ put

$$h(p)=n\,S_2(1-p)-m\,S_1(p),\qquad 0\le p\le1 .$$

For $n,m>0$ it is strictly decreasing (Lemma 3). The law is

$$\Lambda(n,m)=\begin{cases}0&h(0)\le0\\1&h(0)>0,\ h(1)\ge0\\\text{the zero of }h&\text{otherwise.}\end{cases}$$

Exchanging the players turns $\Lambda$ into $1-\Lambda$. Without limits $h(p)=A-(A+B)p$ with $A,B$ of Section 3.2, so $\Lambda=\mathrm{clip}(A/(A+B),0,1)$ if $A+B>0$.

Let $C=\max(c_1,c_2,d_1,d_2,a_1,a_2)$, where $a_i$ is left out if player $i$ has no weaker attack. Let $\bar K=1+\max K_i$ over the players with $\delta_i\ge1$ and $K_i<\infty$, and $\bar K=1$ if there is none.

**Theorem L.** *Let $\delta_1+\delta_2\ge1$. For each player whose opponent has $\delta\ge1$, let there be a weaker attack that the opponent's $D_T$ does not stop. Let there be any energy caps or none. Then for every state with $s\ge1$, every pair of starting runs and every $\nu\in[0,1]$*

$$\Lambda-E(s)\ \le\ \underline P\ \le\ \overline P\ \le\ \Lambda+E(s),\qquad E(s)=\min\left\{\frac{2^{20}C^6\bar K\,(1+\log s)}{s},\ \frac{2^{15}C^4}{\sqrt s}\right\}.$$

*For each of the two bounds, player 1 has one explicit stationary strategy that wins with probability at least $\Lambda$ minus that bound, from every state and against every strategy. Player 2 has strategies of the same kind for $1-\Lambda$.*

We do not claim one strategy that reaches the smaller of the two bounds from all states at once.

Two consequences hold under the same assumptions. First, every solution of the one-round equation with values in $[0,1]$ is within $E(s)$ of $\Lambda$. This follows from Lemma 2 of Appendix A, whose proof does not change with runs. Second, if both players use the strategies of Theorem L, play is endless with probability at most $2E(s)$, because player 1 wins with probability at least $\Lambda-E(s)$ and player 2 with probability at least $1-\Lambda-E(s)$.

**Theorem L0.** *Let $\delta_1=\delta_2=0$. If $\lfloor n/c_1\rfloor>\lfloor m/c_2\rfloor$, player 1 wins for certain. If $\lfloor n/c_1\rfloor<\lfloor m/c_2\rfloor$, he loses for certain.*

**Corollary 3.** *Let $K_i\ge1$ for both players and $\delta_1+\delta_2\ge1$. Let $\Lambda_\infty$ be the law with the same costs and no limits. Then $|\Lambda-\Lambda_\infty|\le1/(1+K_{\min})$, where $K_{\min}$ is the smaller limit among the players with $\delta_i\ge1$.*

**The certificate.** We use Lemma 1 of Appendix A, for states that contain the runs. Its proof does not change, because it uses only that $T$ costs at least 1 and that a player who does not charge never gains energy.

### B.2 Two lemmas

**Lemma 3 (one player's spending).** Drop the index $i$. First let $1\le K<\infty$ and $\delta\ge1$, so $e=d$. For $a\in[0,1]$ put $y=1-a$ and $G=1+y+\dots+y^K$. So $f=1/G$. For $0\le j\le K$ define

$$u(j)=\frac{\delta}{G}\bigl(y^{K-j+1}+\dots+y^K\bigr),\qquad \theta(j)=\frac{\delta}{G}\bigl(1+y+\dots+y^{K-j-1}\bigr).$$

For $K=\infty$ put $u=0$ and $\theta=\delta$. For $\delta=0$ put $u=\theta=0$.

$u(j)$ is what a player with run $j$ still has to spend beyond the average, because his forced attack is near. $\theta(j)$ will set how often the *opponent* uses his weaker attack.

(i) $0\le u(j)\le\delta$ and $0\le\theta(j)\le\delta$. Also $u(0)=0$, $u$ does not decrease in $j$, and $\theta(K)=0$ for finite $K$.

(ii) *Mean spending is the same at every run.* For $j<K$: $ac+(1-a)\bigl(d+u(j+1)\bigr)-u(j)=S(a)$. For $j=K$: $c-u(K)=S(a)$.

(iii) *Cost of each answer, compared with the mean.* For all $j$: $c-u(j)-S(a)=(1-a)\,\theta(j)$. For $j<K$: $S(a)-d-\bigl(u(j+1)-u(j)\bigr)=a\,\theta(j)$.

(iv) $0\le u(j+1)-u(j)\le\delta f(a)$, and $f(a)\ge a$.

(v) $\frac14\le f'(a)\le1$.

(vi) $|f''(a)|\le2\min(K+1,1/a)$, and $0\le-\partial u(j)/\partial a\le\delta\min(K+1,1/a)$.

*Proof.* Let $N=1-y^{K+1}=aG$. For $a>0$, $u(j)=\delta(y^{K-j+1}-y^{K+1})/N$, $\theta(j)=\delta(1-y^{K-j})/N$ and $S=d+\delta a/N$. The case $a=0$ follows by continuity. (i) is clear from the definition.

(ii) For $j<K$, $y\,u(j+1)-u(j)=\delta(y^{K+1}-y^{K+2})/N=\delta a y^{K+1}/N$. Adding $ac+yd=d+\delta a$ gives $d+\delta a(N+y^{K+1})/N=S$. For $j=K$, $c-u(K)=d+\delta(N-y+y^{K+1})/N=d+\delta a/N$.

(iii) $c-S=\delta(N-a)/N=\delta(y-y^{K+1})/N$. Subtracting $u(j)$ leaves $\delta(y-y^{K-j+1})/N=y\theta(j)$. Next, $S-d=\delta a/N$ and $u(j+1)-u(j)=\delta ay^{K-j}/N$. The difference is $a\theta(j)$.

(iv) The step is $\delta y^{K-j}f(a)$, and $N\le1$.

(v) Let $'$ on $G$ mean $d/dy$. As $da=-dy$, $f'(a)=G'/G^2$. Here $G'=\sum_{k=0}^{K-1}(k+1)y^k$. The coefficient of $y^k$ in $G^2$ is $k+1$ for $k\le K$ and $2K+1-k$ for $K\le k\le2K$. So $G'\le G^2$. The terms of $G^2$ with $k\ge K$ have total weight $\frac{(K+1)(K+2)}2$, so they add up to at most $\frac{(K+1)(K+2)}2y^{K-1}$. As $G'\ge\frac{K(K+1)}2y^{K-1}$, this is at most $\frac{K+2}KG'\le3G'$. So $G^2\le4G'$.

(vi) $f''(a)=2G'^2/G^3-G''/G^2$, a difference of two non-negative numbers. The first is at most $2G$, because $G'\le G^2$. The second is at most $2G$, because $G''=\sum_{k\le K-2}(k+1)(k+2)y^k$ is at most $2G^3$ term by term. And $G\le\min(K+1,1/a)$. For $u=\delta t/G$ with $t=y^{K-j+1}+\dots+y^K$, the derivative of $t/G$ in $y$ is at most $t'/G\le G'/G\le G$. It is non-negative, because a larger $y$ moves weight to the later terms. $\square$

For $K=\infty$ everything holds with $f(a)=a$ and $u=0$. For $\delta=0$, $S=c$ is constant and $u=\theta=0$.

*Consequence.* Payments corrected by $u$ stay in $[0,C]$: by (iii), $0\le c-u(j)\le c$ and $0\le d+u(j+1)-u(j)\le S\le c$.

**Lemma 4 (certain win).** Let $\rho_2(m,j_2)$ be the largest number of rounds in a row that player 2 can survive if player 1 plays $T$ every time. It may be infinite.

*(a) $\rho_2(m,j)=\max\{a+D:\ a,D\ge0,\ c_2a+d_2D\le m,\ D\le K_2(a+1)-j\}$.*

*(b) Let $𝒲_1$ be the set of states with $\lfloor n/c_1\rfloor>\rho_2(m,j_2)$. From $𝒲_1$ player 1 wins for certain by always playing $T$. If the game goes on after such a round, the new state is again in $𝒲_1$.*

*(c) Outside $𝒲_1$, with $u_2^0$ and $S_2^0$ taken at $a=0$,*

$$n\,S_2^0-c_1\bigl(m-u_2^0(j_2)\bigr)\le2C^2.\qquad(\mathrm{B}.1)$$

*Proof.* Against $T$, player 2 survives only by $T$ or $D_T$. So he never charges while he survives.

(a) If he survives with $a$ attacks and $D$ counters, the attacks cut the counters into at most $a+1$ blocks of length at most $K_2$, and the first is shorter by $j$. This gives the constraints. Conversely, given such $a,D$, he can counter as long as he may and has counters left, then attack, and so on.

(b) In each round $\lfloor n/c_1\rfloor$ falls by exactly 1 and $\rho_2$ by at least 1. Player 2 therefore fails first.

(c) Let $\mu=m-u_2^0(j_2)$. By Lemma 3(iii) at $a=0$, a survived round lowers $\mu$ by $S_2^0+\theta_2(j)$ (after $T$) or by $S_2^0$ (after $D_T$). If $\delta_2=0$ it falls by at least $c_2=S_2^0$. In all cases it falls by at least $S_2^0$, and at the end $\mu\ge-\delta_2$. So $\rho_2S_2^0\le\mu+\delta_2$. Outside $𝒲_1$ with $\rho_2<\infty$ we have $n<c_1(\rho_2+1)$. So $nS_2^0\le c_1(\mu+\delta_2+S_2^0)$, and $\delta_2+S_2^0\le2C$. If $\rho_2=\infty$, then $K_2=\infty$ and $d_2=0$. So $S_2^0=0$ and $u_2=0$, and (B.1) is trivial. $\square$

**Proof of Theorem L0.** If $\delta_2=0$, player 2 pays at least $c_2$ in each round he survives, and $T$ costs exactly that. So $\rho_2=\lfloor m/c_2\rfloor$, and (b) gives the first claim. The second is the first with the players exchanged. $\square$

### B.3 Proof of Corollary 3

By Lemma 3(v) the function $f_i(a)-a$ does not increase. It is $1/(K_i+1)$ at $a=0$ and $0$ at $a=1$. Let $q=\delta_2n+\delta_1m$ and let $h_\infty$ be $h$ without limits, a straight line of slope $-q$. If $q=0$ then $s$ sits with one player alone, and both laws are equal. Otherwise
$h-h_\infty=\delta_2n\,(f_2(1-p)-(1-p))-\delta_1m\,(f_1(p)-p)$ is at most $q/(1+K_{\min})$ in size. So the zeros of the two functions, after clipping, differ by at most $1/(1+K_{\min})$. $\square$

### B.4 Start of the proof of Theorem L

From here $\delta_1+\delta_2\ge1$. By symmetry it is enough to bound player 1's winning probability from below. $S_1,u_1$ are taken at $a=p$, and $S_2,u_2,\theta_2$ at $a=1-p$. Put $q=\delta_2n+\delta_1m$.

There are two versions of one construction. Version L gives the bound with $\log s/s$, version U the bound that does not depend on the limits.

| | penalty $\psi(x)$ for $x\ge1$ | shift $t(s)$ | curvature bound $\kappa$ |
|---|---|---|---|
| version L | $k\log x+b$, with $k=2^{15}C^5\bar K$ and $b=2^{12}C^4\bar K$ | $0$ | $\bar K$ |
| version U | $A\sqrt x$, with $A=2^{10}C^3$ | $D/\sqrt s$, with $D=2^7C^2$ | $1/t(s)=\sqrt s/D$ |

For $x<1$ put $\psi(x)=\psi(1)$.

### B.5 The function

Put

$$\Psi(z,p)=\bigl(n-u_1(j_1)\bigr)S_2-\bigl(m-u_2(j_2)\bigr)S_1-\psi(\sigma),\qquad(\mathrm{B}.2)$$

where $z=(n,m,j_1,j_2)$ is the state and $\sigma=n+m-\tfrac12u_1(j_1)$.

So the law is applied to **effective stocks**. Each stock is reduced by the spending that the present run has already made due. The penalty $\psi$ pays for errors of second order. Let

$$𝒢=\{z\notin𝒲_1:\ t<\tfrac12,\ \Psi(z,t)>0\},\qquad t=t(s).$$

We show below that on $𝒢$ the function $\Psi(z,\cdot)$ has exactly one zero $p(z)$ in $(t,1-t)$. Define

$$f=1\text{ on }𝒲_1,\qquad f=p(z)-t(s)\text{ on }𝒢,\qquad f=0\text{ elsewhere}.$$

### B.6 The strategy

On $𝒲_1$ player 1 plays $T$. Outside $𝒲_1\cup𝒢$ he charges. On $𝒢$ let $p=p(z)$, $Q_0=-\partial_p\Psi(z,p)$ and $\varepsilon=S_1\,\theta_2(j_2)/Q_0$. He plays

* if $m\ge c_2$ and he can counter usefully ($\delta_1\ge1$ and $j_1<K_1$): $T$ with probability $p$, $w_1$ with probability $\varepsilon$, and $D_T$ with probability $1-p-\varepsilon$;
* if $m\ge c_2$ and $\delta_1=0$ or $j_1=K_1$: $T$ with probability $1-\varepsilon$ and $w_1$ with probability $\varepsilon$;
* if $m<c_2$ and $\delta_2\ge1$: $T$ with probability $p$ and $w_1$ with probability $1-p$. If $m<c_2$ and $\delta_2=0$: $T$.

The weaker attack is played with a probability of order $1/s$ that depends on the **opponent's** run. It is largest when he has just attacked, and zero when he has reached his limit, because then he cannot counter. If $\delta_2=0$ it is never used.

### B.7 Size estimates

Let $z\in𝒢$. Let $J=[0,1]$ in version L and $J=[t,1-t]$ in version U. By Lemma 3(vi), on $J$ and for both players,

$$|\delta_if_i''|\le2\kappa\delta_i,\qquad|\partial u_i|\le\kappa\delta_i.\qquad(\mathrm{B}.3)$$

In version U this is where the limits drop out: on $J$, $1/a\le1/t=\kappa$ whatever $K_i$ is.

**(E1) The stocks are large.** $\Psi(z,t)>0$ gives $Cn+C^2\ge\psi(\sigma)$. In version L we have $p=t=0$ and $u_2=0$ there, so even $Cn\ge\psi(\sigma)$.

* Version L: $n\ge b/C=2^{12}C^3\bar K$. Then $\log\sigma\ge8$, and $k\log\sigma\le Cs$ gives $k/s\le C/8$.
* Version U: $\sqrt s\ge0.99A/C\ge1000C^2$. So $t\le0.13$ and $n\ge0.99A\sqrt s/C$. (For $s\le C$ the inequality $Cn+C^2\ge\psi(\sigma)$ is impossible.)

In both versions $\psi'\le0.51C$ at $\sigma$ and at every state one round later. In particular $n\ge\max(c_1,d_1,a_1)$.

**(E2) $q\ge s/(4C)$ and $q\ge1000C^2\kappa$.** If $\delta_1,\delta_2\ge1$ then $q\ge s$. If $\delta_1=0$, then $S_1=c_1$, $u_1=0$, and $\Psi(z,t)>0$ gives $c_2n>c_1m-C^2+\psi(\sigma)>c_1m$. So $s<(1+C)n$ and $q\ge n\ge s/(2C)$.
If $\delta_2=0$, then being outside $𝒲_1$ gives $n/c_1<\lfloor m/c_2\rfloor+1$. So $c_2n<c_1m+c_1c_2$, hence $s\le(1+C)m+C^2$ and $q\ge m\ge(s-C^2)/(2C)\ge s/(4C)$. The second claim follows from (E1). In version L, $s/(4C)\ge2^{10}C^2\bar K$. In version U, $1000C^2\kappa\le7.9\sqrt s\le s/(4C)$.

**(E3) $\Psi$ falls steadily on $J$.** Put $Q(z,p)=-\partial_p\Psi(z,p)$. Then

$$Q=\delta_2(n-u_1)f_2'(1-p)+\delta_1(m-u_2)f_1'(p)-|\partial u_1|S_2-|\partial u_2|S_1+\tfrac12\psi'(\sigma)|\partial u_1|.$$

By Lemma 3(v) and (B.3), $\frac q4-4C^2\kappa\le Q\le q+C^2\kappa$. The lower bound does not need (E1). By (E2), $\frac q5\le Q\le1.01q$. The bound $Q\ge q/5$ also holds at a state one round later with $q$ taken at the *old* state, because $q$ changes by at most $2C^2$.

**(E4) The right end.** At $p=1$ we have $S_1=c_1$ and $u_1=0$. So (B.1) gives $\Psi(z,1)\le2C^2-\psi(s)$ at every state outside $𝒲_1$.

* Version L: this is negative. On $𝒢$, by (E3), $1-p\ge(\psi(s)-2C^2)/(1.01q)\ge4000C^2/q$.
* Version U: going from $1$ to $1-t$ raises $\Psi$ by at most $Cts+C^2$. The main terms rise by at most $(\delta_2n+\delta_1m)t$ because $f_i'\le1$. The terms with $u_1,u_2$ do not rise, and the penalty falls by at most $\frac C2\psi'\le C^2$. So $\Psi(z,1-t)\le3C^2+CD\sqrt s-A\sqrt s<0$, as $A=8CD$. On $𝒢$, $1-p\ge t\ge60C^3/s\ge15C^2/q$.

So on $𝒢$ the zero $p(z)\in(t,1-t)$ exists and is unique. In both versions

$$1-p\ \ge\ 15\,C^2/q.\qquad(\mathrm{B}.4)$$

**(E5) The mixture is legal.** $\varepsilon\le5CS_1/q\le5C^2/q\le1-p$. So all probabilities are valid. Player 1 can pay for every action by (E1). He uses $D_T$ only when $j_1<K_1$ and $m\ge c_2$, that is, when player 2 can afford $T$. On $𝒢$ he plays $T$ with probability at least $p\ge f$ and never charges. So condition (2) of Lemma 1 holds.

### B.8 Condition (1): the easy cases

We check condition (1) of Lemma 1. Where $f=0$ there is nothing to show. On $𝒲_1$ it is Lemma 4(b). Let $z\in𝒢$. If player 2 plays anything but $T$ or $D_T$, then $T$ wins, and the expectation of $f$ is at least $p\ge f(z)$. This covers charges, weaker attacks and all other counters. The columns $T$ and $D_T$ remain.

### B.9 The change of the function

Let the round lead from $z$ to $z'=(n-x,m-y,j_1',j_2')$ by payments $x\in\{c_1,d_1\}$ and $y\in\{c_2,d_2\}$. At the *same* $p=p(z)$ put $X=\Psi(z',p)$. As $\Psi(z,p)=0$, exactly

$$X=-\bigl[x+u_1(j_1')-u_1(j_1)\bigr]S_2+\bigl[y+u_2(j_2')-u_2(j_2)\bigr]S_1+\gamma,\qquad(\mathrm{B}.5)$$

where $\gamma=\psi(\sigma)-\psi(\sigma')$ and $\sigma'$ belongs to $z'$.

Both brackets lie in $[0,C]$, and $0\le\sigma-\sigma'=x+y+\frac12(u_1(j_1')-u_1(j_1))\le2C$. So $0\le\gamma\le1.1C^2$ and $|X|\le3C^2$.

**Claim.** *There is $\xi\in J$ with $|\xi-p|\le15C^2/q$ and*

$$f(z')-f(z)\ \ge\ \frac X{Q(z',\xi)}-\bigl(t(s')-t(s)\bigr).\qquad(\mathrm{B}.6)$$

*Proof.* Write $t=t(s)$ and $t'=t(s')\ge t$.

* If $z'\in𝒲_1$, then $f(z')-f(z)\ge1-p\ge15C^2/q\ge X/Q(z',p)$ by (B.4) and (E3).
* Otherwise $\Psi(z',\cdot)$ falls on $J$ and is negative at $1-t'$ by (E4). If it is positive at $t$, it has a zero $\hat p\in(t,1-t')$. By the mean value theorem $\hat p-p=X/Q(z',\xi)$, and $f(z')=\max(\hat p-t',0)$.
* If $\Psi(z',t)\le0$, then $f(z')=0$ and $(p-t)Q(z',\xi)=\Psi(z',t)-X\le-X$. So $f(z')-f(z)=-(p-t)\ge X/Q(z',\xi)$.

In each case $|\xi-p|\le|X|/Q\le15C^2/q$. $\square$

**Changing the denominator.** Compare $Q(z',\xi)$ with $Q_0=Q(z,p)$. In the two main terms the stocks change by at most $2.1C^2$ in total weight, and the factors $f_i'$ by at most $2\kappa\cdot15C^2/q$ each. This gives at most $2.1C^2+30.1C^2\kappa$. The two terms with $|\partial u_i|$ lie in $[0,C^2\kappa]$ and change by at most $2C^2\kappa$. The last term lies in $[0,0.26C^2\kappa]$. The sum is at most $35C^2\kappa$. With $Q\ge q/5$,

$$\left|\frac1{Q(z',\xi)}-\frac1{Q_0}\right|\le\frac{875\,C^2\kappa}{q^2}.\qquad(\mathrm{B}.7)$$

### B.10 Player 2 plays the top attack or the counter to it ($m\ge c_2$)

*Base mixture.* First put the weight $\varepsilon$ back on the action it was taken from ($D_T$ if he can counter usefully, $T$ if not). Then player 1 plays $T$ with probability $\mu$ and $D_T$ with probability $1-\mu$. Here $\mu=p$ if he can counter usefully and $\mu=1$ if not. Let $\bar x=\mu c_1+(1-\mu)d_1$ be his mean payment. By Lemma 3(ii) the mean of his bracket in (B.5) is exactly $S_1$, at every run. So by Lemma 3(iii) for player 2, at $a=1-p$, the mean of $X$ is

$$\text{column }T:\ \ \overline X=S_1\bigl(c_2-u_2(j_2)-S_2\bigr)+\bar\gamma=p\,S_1\theta_2(j_2)+\bar\gamma,$$

$$\text{column }D_T:\ \ \overline X=S_1\bigl(d_2+u_2(j_2+1)-u_2(j_2)-S_2\bigr)+\bar\gamma\ \ge\ -(1-p)\,S_1\theta_2(j_2)+\bar\gamma.$$

In the second line there is equality if $\delta_2\ge1$. If $\delta_2=0$ and $D_T$ is legal for player 2, then $d_2\ge c_2=S_2$ and $\theta_2=0$.

*The weaker attack.* It loses to $T$ and wins against $D_T$. Let $\mu_k$ be the weights of the base mixture and $*$ the action that gives up the weight $\varepsilon$. All weights $\mu_k-\varepsilon1_{k=*}$ are non-negative, so (B.6) may be used in each term. The expectation of $f$ minus $f(z)$ is at least

$$\sum_k\mu_k\frac{X_k}{Q(z'_k,\xi_k)}-\varepsilon\frac{|X_*|}{Q(z'_*,\xi_*)}-𝔼\bigl[t(s')-t(s)\bigr]+\begin{cases}-\varepsilon p&\text{column }T\\+\varepsilon(1-p)&\text{column }D_T.\end{cases}$$

Now replace each denominator by $Q_0$. Since $\varepsilon=S_1\theta_2(j_2)/Q_0$, **the first-order terms cancel exactly in both columns, at every pair of runs.** What remains is the gain $\bar\gamma/Q_0$ minus errors. Put $Y=\frac12(\bar x+S_1)+y$.

*Gain.* The mean of $\sigma-\sigma'$ is $\bar x+y+\frac12(S_1-\bar x)=Y$. As $\psi$ is concave and $\sigma\le s$, $\bar\gamma\ge\psi'(s)Y$. So the gain is at least $\psi'(s)Y/(1.01q)$.

*Errors.* They are (a) $\sum\mu_k|X_k|\cdot875C^2\kappa/q^2$ from (B.7), and (b) $\varepsilon|X_*|/Q\le\frac{5CS_1}q\cdot\frac{15C^2}q=75C^3S_1/q^2$. Together they are at most $5400\,C^4\kappa\,Y/q^2$:

* If $y\ge1$ or $e_1\ge1$, then $Y\ge1$, because $\bar x\ge e_1$ and $S_1\ge e_1$. With $|X|\le3C^2$ the errors are at most $2700C^4\kappa/q^2$.
* If $y=0$ and $e_1=0$, then $d_1=0$ and $S_1=c_1f_1(p)$. The part of (a) from player 1's $T$ is at most $2625C^4\kappa\mu/q^2$, and $\mu\le\bar x$. When both players counter, nothing is paid. By Lemma 3(iv), $u_1(j_1+1)-u_1(j_1)\le S_1$, so (B.5) gives $|X|\le CS_1+\frac12\psi'(\sigma')S_1\le3C^2S_1$. The total is at most $2700C^4\kappa(\bar x+S_1)/q^2=5400C^4\kappa Y/q^2$.

The factor $\frac12$ in the definition of $\sigma$ serves the second case. It lets the penalty earn something in rounds in which no energy is spent.

*Version L.* The gain is at least $kY/(1.01qs)$. By $s/q\le4C$ it covers the errors if $k\ge21816\,C^5\bar K$, and $k=2^{15}C^5\bar K$ is larger.

*Version U.* The shift costs in addition $t(s')-t(s)\le0.51D(x+y)/s^{3/2}$. As $\bar x+y\le2Y$, its mean is at most $1.02DY/s^{3/2}$. With $\psi'(s)=A/(2\sqrt s)$ and $\kappa=\sqrt s/D$, multiply the wanted inequality by $q\sqrt s/Y$. It becomes

$$\frac A{2.02}\ \ge\ \frac{5400C^4}D\cdot\frac sq+1.02D\,\frac qs.$$

With $s/q\le4C$, $q/s\le C$ and $D=128C^2$ the right side is below $300C^3$, and the left side is above $500C^3$. So both columns hold.

### B.11 Small stock of the opponent ($m<c_2$)

Player 2 cannot play $T$. If he can play $D_T$, then $d_2\le m<c_2$ and $j_2<K_2$, so $\delta_2\ge1$. The weaker attack wins against $D_T$.

*Version L.* Suppose $S_2^0>0$. Then $S_2^0\ge1/\bar K$, and (B.1) gives $n\le3C^2\bar K$, against (E1). So $S_2^0=0$. This means $K_2=\infty$, $d_2=0$, $u_2=0$ and $S_2=c_2(1-p)$. After $T$, (B.5) gives $X\ge-C^2(1-p)$. So the expectation is at least $p\bigl(p-5C^2(1-p)/q\bigr)+(1-p)$. This is at least $p$ if $1-p\ge5C^2/q$, which is (B.4).

*Version U.* After $T$, by (B.6), $f$ falls by at most $15C^2/q+1.02DC/s^{3/2}\le61C^3/s$. So the expectation minus $f$ is at least $(1-p)^2-61C^3/s\ge t^2-61C^3/s=(2^{14}C^4-61C^3)/s>0$.

So Lemma 1 applies in both versions: **player 1 wins with probability at least $f(z)$ against every strategy of player 2.**

### B.12 Comparison with the law

On $𝒲_1$, $f=1$. Let $z\notin𝒲_1$ and $\Lambda>0$. Otherwise there is nothing to show. If $s<2^{12}C^3\bar K$ in version L, or $\sqrt s<2^{15}C^4$ in version U, the claimed error exceeds 1. So let $s$ be at least this large.

*(E2) and the lower bound in (E3) hold here, also outside $𝒢$.* Their proofs used only $z\notin𝒲_1$, the size of $s$ and, if $\delta_1=0$, the inequality $c_2n>c_1m$. The last is $h(0)>0$, which follows from $\Lambda>0$.

By definition $h(\Lambda)\ge0$, and $h$ is larger at smaller arguments. Put $\tilde P=\min(\Lambda,1-t)$. Then $\Psi(z,\tilde P)\ge-C^2-\psi(s)$. If $\tilde P\le t$, then $\Lambda-f\le t$. Otherwise the mean value theorem on $J$ with $Q\ge q/5$ gives

$$\tilde P-p(z)\le\frac{5(\psi(s)+C^2)}q\ \text{ if }z\in𝒢,\qquad \tilde P-t\le\frac{5(\psi(s)+C^2)}q\ \text{ if not}.$$

In all cases

$$\Lambda-f\ \le\ 2t+\frac{5(\psi(s)+C^2)}q\ \le\ 2t+\frac{20C(\psi(s)+C^2)}s.$$

In version L the right side is at most $2^{20}C^6\bar K(1+\log s)/s$. In version U it is at most $(256C^2+20480C^4+20C^3)/\sqrt s\le2^{15}C^4/\sqrt s$. This proves Theorem L for player 1. Exchange the players for the other half. $\square$

**What the proof uses.** Integer costs enter through $c_i\ge1$ and through "a positive cost is at least 1". The number of levels, the costs of other actions, the size of a charge and the caps enter nowhere.

## Appendix C. Further results

Nothing in the main claims depends on these results, and most of them are less settled. They could be moved to a separate paper.

### C.1 Energy caps and the value of a single state

By Theorem L no cap enters the law. A cap can still change the value of a given state, which may be small. Let one charge add $g_i\ge0$, let player $i$ have the cap $M_i$, and put $N=1+\min_i(M_i-g_i)$. If a charge adds 1, $N$ is the smaller cap.

**Theorem Cap.** *Under the assumptions of Theorem L, let $N\ge1$. At every state within the caps, with any stocks and any runs, the lower values of the game with caps and of the game without caps differ by at most $2E(N)$, and so do the upper values. Here $E$ is the error bound of Theorem L.*

*Idea of the proof.* Stop play when the total energy first reaches $N$. Until then no charge is cut off, so both games have the same stopped game. From there on Theorem L applies to both. The full proof is in the second supplement, Section 7.1.

So for every accuracy there is a sufficient cap, which depends on the rules. The caps that the theorem gives are astronomically large, because its constants are. The computed effect is far smaller, though not always small: at cap 5 the largest change in 13 solved games was 0.1. In 11 of these games a finite cap of at most 40 changed no value of any state, up to rounding. In the other two, a player can counter the weaker attack for ever at no cost, and the change fell from $3\times10^{-3}$ at cap 5 to $4\times10^{-12}$ at cap 40. We conjecture that a finite cap is enough for exact equality if, in addition to the assumptions of Theorem L, each player has a finite limit on counters or counters that cost something. An earlier version of this conjecture was false. Without a weaker attack, values near the cap changed at every cap tried.

### C.2 A theorem for finite rule tables

The idea of Section 4.1 does not depend on the particular actions of our game. Consider any finite table of actions $i$ for player 1 and $j$ for player 2. For each pair, player 1 wins at once with probability $a_{ij}$ and player 2 with probability $b_{ij}$. Otherwise the stocks fall by $D^1_{ij}$ and $D^2_{ij}$ and play goes on. A negative change is an income. All changes are fixed whole numbers, and all entries of the table are constants that do not depend on the stocks. An action is allowed exactly when the player's own stock covers its largest possible cost. It may not depend on the opponent's stock. Each player has at least one action that is always allowed, and there is no upper limit on stocks.

For a guess $p$ of player 1's win probability at share $z$, define two matrices (here $T$ is a matrix, not the top attack):

$$T_{ij}=a_{ij}(1-p)-b_{ij}\,p,$$

$$N_{ij}=(1-a_{ij}-b_{ij})\bigl(z D^2_{ij}-(1-z)D^1_{ij}\bigr).$$

The first is the expected gain from games that end now. The second gives the drift of the share. Endings count at order 1 and drift only at order $1/s$. So consider the value of the matrix game $T+\varepsilon N$ for small $\varepsilon>0$. If it is positive, $p$ is too low, and if it is negative, $p$ is too high. The point where the sign changes is the *predicted curve* $\rho(z)$. If the value is positive for every $p$ between 0 and 1, $\rho(z)=1$, and if it is always negative, $\rho(z)=0$. We call the curve *unambiguous* if the sign changes at a single $p$, in this sense, for every share strictly between 0 and 1.

Where the value of $T$ is zero, the sign is that of a one-sided derivative of the value of a matrix game. Later papers credit the formula for this derivative to Mills (1956). Attia, Oliu-Barton and Saona (2025) treat marginal values of stochastic games. We have read neither. A small linear program computes the derivative.

**Theorem G (with Corollary G0).** *If the predicted curve is unambiguous and nondecreasing in the share, end points included, then the win probability tends to $\rho(z)$ at every share $0<z<1$ where $\rho$ is continuous.*

This is Corollary G0 of `research/GENERAL_THEOREM.md`. Theorem G itself gives two separate one-sided bounds, one for each player, and each needs only its own half of the hypothesis.

The theorem does not apply directly to the game of Section 2, because counters there also depend on the opponent's stock. With one extra step for this rule, it gives the limit in Theorem 2 again, for shares strictly between 0 and 1, without a rate and without a cap on energy. It also covers changed rules. We give two examples without a limit on counters, both proved for uncapped stocks and for actions whose legality depends only on the player's own stock.

- **Leaky counters.** Let each top attack get through its counter with some positive probability, however small, on both sides. In the limit the player with the larger of $n/c_1$ and $m/c_2$ wins. Nothing is claimed when they are equal. So a tiny change in the rules changes the limit curve abruptly, unless the limit was already winner-takes-all.
- **Income from countering.** If the counter to the top attack earns energy, the formula of Theorem 2 still gives the limit for shares strictly between 0 and 1, with negative $e_i$, provided $c_1c_2>e_1e_2$ and not both $d_i\ge c_i$.

*Status.* Two AI reviewers found no gap in the main argument. The second asked for a minor revision and found a corollary with a missing hypothesis. The text was repaired, but the repaired passages have not been audited again. No human has checked the proof. We made no dedicated search for earlier versions of this theorem and claim no novelty for it.

*Tests.* We compared predictions with solved games for 20 deliberate rule changes and 32 random tables, using a separate pass rule. That the predictions came first rests on file times only, and the rule is weak: it can count a case as supported while the error is still 0.07. At total stock 240 the outcome was 26 supported, 19 open and 7 failed. Convergence can be very slow: one random table was still 0.248 away from its prediction at total stock 1920. In three random tables the end-point condition failed numerically, so the theorem gives only a one-sided bound there. Tables with a decreasing predicted curve are not covered at all. Of the 329 tables drawn, 87 were set aside for that reason. At moderate stocks the game should be solved, not predicted from the limit.

### C.3 Rules with a memory

A run of counters is one example of a memory. Others are a cooldown, or a stock of counters for the whole game. The theorem for rule tables extends to rules with any finite memory (Theorem M in the second supplement, Section 8). It gives limits without a rate and without caps, for rules in which each player's own stock decides which actions are legal. We give three consequences.

- **Each memory rule enters through one function.** In the game of Section 2 let the top attack always be allowed. Let each player always have a weaker attack that the opponent's counter to the top attack does not stop. Let each player's costs, his access to the counter and his next memory depend only on his own memory and action. Let $\sigma_i(a)$ be the least long-run average cost at which player $i$ can answer top attacks if he attacks with probability at least $a$ in every round. Let $\sigma_i$ not depend on the starting memory, and let $z\,\sigma_2(1-p)-(1-z)\,\sigma_1(p)$ be continuous and strictly decreasing in $p$ for every share $z$ strictly between 0 and 1. Then the limit solves $n/m=\sigma_1(P)/\sigma_2(1-P)$, clipped to 0 and 1. For a limit of $K_i$ counters in a row, $\sigma_i=S_i$. This gives the limit in Theorem L by a second route. The two players may have different memory rules.
- **A one-sided cooldown loses.** Suppose player 1 may not repeat his top attack for some number of rounds after using it, and player 2 has no such rule. Let player 2 have a weaker attack that player 1's counter to the top attack does not stop. Then player 1's win probability tends to 0 as both stocks grow, at every share, whatever the costs and however short the cooldown.
- **A finite stock of counters does not matter.** If a player may use only a fixed number of counters in the whole game, the limit is as if he had none, however large that number is.

*Status.* Three AI audits read these proofs, one of them in part only, and found no gap. No human has checked them. One classical fact is cited from memory. In 39 solved settings of thirteen memory rules, with predictions fixed before solving by the same AI agent, 38 were supported and 1 stayed open. Of 16 random memory tables 13 were supported, 2 stayed open and 1 failed. In the failed table the limit appears to depend on the starting memory.
