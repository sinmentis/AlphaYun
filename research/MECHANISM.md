# Which rules the law depends on

`PROOFS.md` proves the general law for games in which each player has a top attack and a second, weaker attack.
This file asks what happens when the weaker attack is missing, when a counter also stops it, or when counters may not be
used too often in a row. It collects the statements, the full proofs and the computed evidence from `research/mechanism/`.

**Later results.** `COUNTER_LIMITS.md` now proves Law KL (Section 8 below) for all limits, all whole-number costs and any energy caps, as its Theorem L. It also proves the case of Theorem LK without a cap that is called open below (its Section 8.5). Only AI agents have checked these proofs. In this file a limit on counters is a parameter, and no value of it is special.

## 0. Summary

**When is the weaker attack needed?** It is needed to punish a counter. Player 2's weaker attack matters exactly when player 1's
counter is cheaper than player 1's own top attack ($d_1<c_1$). If the counter costs at least as much as the top attack, player 1 loses
nothing by never countering, and there is nothing to punish. The same holds with the players exchanged.

| | $d_2<c_2$ | $d_2\ge c_2$ |
|---|---|---|
| $d_1<c_1$ | both weaker attacks are needed | only player 2's is needed |
| $d_1\ge c_1$ | only player 1's is needed | the law does not apply; winner takes all (Theorem 3 of `PROOFS.md`) |

If a needed weaker attack is missing or stopped, the law of `PROOFS.md` fails and a different law, LK, takes its place.

| Label | Statement | Status |
|---|---|---|
| Lemma M1 | More own energy, or less energy for the opponent, never hurts | proved |
| Lemma M2 (dominance) | If $d_1\ge c_1$, player 1's counters can be deleted without changing the value | proved |
| Theorem W | A player whose counter stops everything beats an opponent who must pay for each answer | proved, explicit bound |
| Theorem A | Free counters on both sides, one weaker attack: its owner wins in the limit | proved, for a finite cap on the opponent |
| Theorem O | The law with exactly one effective weaker attack | proved, constants of one half not explicit |
| Theorem LK | The replacement law | proved from the results above and `PROOFS.md`, jumps excluded. If both counters are free and exactly one weaker attack is effective, a finite cap is also assumed (Section 7). The case without a cap is proved in `COUNTER_LIMITS.md`, Section 8.5 |
| Corollary N | Exact condition under which the original law holds | proved, under the same assumptions as Theorem LK |
| Proposition R | Certain loss under a limit on consecutive counters | proved |
| Proposition Z | Certain loss with zero energy under such a limit, if every attack of that player costs at least 1 | proved; corrected after the audit |
| Law KL | Full law with counter limits | no proof in this file; **proved in `COUNTER_LIMITS.md`** (Theorem L), checked by AI only. Its frozen test met the condition for support and also, in one setting, the condition for falsification (`limit_test/RESULTS.md`) |
| Formula BL | Shape of the smoothed jump at finite stock | **conjecture**, formal derivation and computed support |
| Section 9 | Grid of 162 rule variants, slow cells, optimal mixing | computed |

**Who checked the proofs.** Only AI agents. No human has checked them. The checks came in two stages.

* *Before the audit.* An AI reviewer checked the counter-limit argument of Proposition R line by line, and gave the argument of Proposition Z independently. The other proofs, and the share formula in Corollary R1, were written after that review.
  While writing this file, a second AI agent worked through every step. It added explicit constants to Theorem W, wrote out the choice of constants in Theorem O(2), and stated some assumptions that had been implicit.
* *The audit.* A further AI agent then audited the file without access to the working notes. It found one false statement (Proposition Z, which lacked an assumption on costs) and one misleading numerical claim (Section 9.4).
  It found no gap in the other proofs, but asked for several assumptions to be stated. Section 12 lists what it covered, what it did not cover, and every change made in response.

---

## 1. Setting

The game is that of `PROOFS.md`, Section 1. Two players hold energy $n$ and $m$. In each round both choose at once: Charge, an attack, or a counter
to one named attack. An attack that is not beaten, cancelled or stopped wins. The **top attack** $T$ beats every other attack. For player $i$ it costs $c_i\ge1$, and the counter to it, $D_T$, costs $d_i\ge0$. Weaker attacks may cost 0. Costs are integers. Put

$$e_i=\min(d_i,c_i),\qquad \alpha=c_2-e_2,\qquad \beta=c_1-e_1,\qquad s=n+m .$$

A charge adds $g_i\ge1$. Endless play pays $\kappa\in[0,1]$ to player 1, and $\kappa=\frac12$ in all computations. The **share** is $n/s$. Cost settings are written $(c_1,d_1,c_2,d_2)$.

$P$ is player 1's win probability. More precisely, "player 1 wins with probability at least $p$" means that he has a strategy that does so against every strategy of player 2.
All limits below hold for the lower and for the upper value, so they do not presuppose that a value exists.

**Naming.** A counter may be chosen only if the player can pay for it and the opponent can afford the attack it names.

**Covering.** Without covering, a counter stops only the attack it names. We say that a player's counters **cover** if each of his counters, not only $D_T$, stops the attack it names and every attack of a lower level.
For a player whose counters cover we assume that all his counters cost the same. These are the only two rules considered here, and each player may have either one.

**Effective weaker attack.** Put $w_i=1$ if player $i$ has some weaker attack that the opponent's $D_T$ does not stop. Otherwise put $w_i=0$. There are two ways to get $w_i=0$:

* player $i$ has only one attack level;
* the opponent's counters cover.

If $w_2=0$, then $D_T$ of player 1 stops everything player 2 can do. If player 2 cannot afford $T$, player 1 cannot name $T$. He then counters the best attack
player 2 can afford, or charges if there is none. We call this the **substitute** for $D_T$. It costs no more than $D_T$, because covering counters all cost the same.

**Two results used from `PROOFS.md`.**

* *Lemma 1.* Let $f$ take values in $[0,1]$ and let a stationary strategy satisfy: (1) the expected value of $f$ after one round is at least $f$, against every action; (2) where $f>0$, the player never charges
  and plays $T$ with probability at least $f$. Then he wins with probability at least $f$.
* *Theorem 3(a).* If $e_2\ge1$ and $\lfloor n/c_1\rfloor>\lfloor m/e_2\rfloor$, player 1 wins for certain by always playing $T$. This needs no weaker attack. The mirror image holds for player 2.

---

## 2. The replacement law

Let $k_i$ be the cost at which player $i$'s top attack counts:

$$k_1=\begin{cases}c_1&w_2=1\\ e_1&w_2=0\end{cases}\qquad k_2=\begin{cases}c_2&w_1=1\\ e_2&w_1=0\end{cases}\qquad A=k_2n-e_1m,\qquad B=k_1m-e_2n .$$

**Law LK.** $P$ tends to $1$ if $B\le0<A$, to $0$ if $A\le0<B$, and to $A/(A+B)$ if $A,B>0$. If $A=B=0$ at every state, the limit is $\kappa$, a draw. This last case arises only if both counters are free and neither weaker attack is effective.

In words: if the opponent has no effective weaker attack, a player's top attack counts as if it cost only as much as his cheapest answer to a top attack. He hardly ever needs to attack, because his counter is safe.

If $d_1\ge c_1$ then $e_1=c_1$, so $k_1=c_1$ whatever $w_2$ is. If $k_1=c_1$ and $k_2=c_2$, LK is the law of Theorem 2 of `PROOFS.md`. We call that law **C2**.

**Example.** Setting $(3,1,3,1)$, share 0.4. The entries at stock 240 are computed.

| Effective weaker attacks | Limit | Solved, $s=240$ |
|---|---|---|
| both | 0.300 | 0.298 |
| player 1 only | 0.750 | 0.654 |
| player 2 only | 0 | 0.015 |
| neither | 0 | 0.054 |

---

## 3. Two lemmas that hold at every state

These lemmas are exact. They need no large stocks. They assume that there is no limit on consecutive counters.

**Lemma M1 (monotonicity). Proved.** The value does not fall when player 1's energy rises or player 2's energy falls. This holds for any costs and charge gains, for either covering rule of Section 1 (with equal counter costs for a player whose counters cover), and with or without caps.

*Proof.* We compare a real game at $(n,m)$ with an imagined game at $(\hat n,\hat m)$, where $n\ge\hat n$ and $m\le\hat m$. Player 1 has a strategy for the imagined game. He uses it in the real game as follows.

*Player 1's actions.* His attacks and charges are copied, and he can pay for them. A counter is copied if it is legal. It may be illegal because player 2 cannot really afford the named attack. Then:

* if his counters do not cover, he charges. In the imagined game his counter would have lost to every attack that player 2 can really make, so he does no worse;
* if his counters cover, he counters the highest attack player 2 can really afford, or charges if there is none. This stops every attack player 2 can really make, and it costs the same.

*Player 2's actions.* His real attacks and charges are copied into the imagined game. A counter is copied if it is legal there. It may be illegal because player 1 cannot afford the named attack at $\hat n$. Then:

* if his counters do not cover, it is read as a charge. It named an attack that player 1 is not playing, so it stopped nothing;
* if his counters cover, it is read as the counter to player 1's highest attack affordable at $\hat n$, or as a charge if there is none. The imagined counter stops at least every attack of player 1 that the real one stops.

So in each round the real outcome is at least as good for player 1 as the imagined one. If both games go on, $n\ge\hat n$ and $m\le\hat m$ still hold, since player 1's energy changes by at least as much as in the imagined game, and player 2's by at most as much.
Caps preserve the order too. Hence whatever player 1 can guarantee at $(\hat n,\hat m)$ he can guarantee at $(n,m)$. Exchanging the players gives the same for player 2. $\square$

**Lemma M2 (dominance). Proved.** Let every counter of player 1 cost $d_1\ge c_1$. Then all his counters can be deleted without changing the value at any state.

*Proof.* Deleting actions cannot help player 1. For the converse, use the coupling of Lemma M1, but replace each counter in player 1's imagined strategy by $T$ in the real game. This is legal, since $n\ge\hat n\ge d_1\ge c_1$. Look at player 2's action.

* Charge, a weaker attack, or a counter that does not stop $T$: $T$ wins in the real game.
* $T$: the real game goes to $(n-c_1,m-c_2)$. The imagined one goes to $(\hat n-d_1,\hat m-c_2)$, or is lost if the counter named another attack.
* $D_T$: the real game goes to $(n-c_1,m-d_2)$, the imagined one to $(\hat n-d_1,\hat m-d_2)$.

In every case the order $n\ge\hat n$, $m\le\hat m$ is kept, because $c_1\le d_1$. $\square$

*Consequence.* If $d_1\ge c_1$, it makes no difference at any state whether player 1's counters cover. The two games have the same value.

*Computed check.* In 5 settings with $d_1\ge c_1$, removing the counters or changing the covering rule alters the solved values by at most $10^{-15}$. In 6 games the largest violation of monotonicity is $7\cdot10^{-16}$ (`check_dominance.log`).

---

## 4. Theorem W: a counter that stops everything

**Theorem W. Proved.** Let $w_2=0$, $d_1<c_1$ and $e_2\ge1$. Let $0<\varepsilon\le\frac12$, and let $N\ge0$ be an integer with $N(e_1+2\varepsilon\beta)\le n$. Put $x=(e_2N-m)/(e_2+g_2)$. If $x>0$, player 1 wins with probability at least
$$1-(1-\varepsilon)^x-e^{-\varepsilon N/3}.$$

*Proof.* For $N$ rounds player 1 plays $T$ with probability $\varepsilon$, independently in each round. Otherwise he plays $D_T$, or its substitute from Section 1 if player 2 cannot afford $T$.

*He cannot lose while he can pay.* Nothing beats $T$, and $D_T$ stops everything.

*He can pay, with high probability.* The expected number of uses of $T$ is $\varepsilon N$. By Chernoff's bound it exceeds $2\varepsilon N$ with probability at most $e^{-\varepsilon N/3}$. If it does not, he spends at most $Ne_1+2\varepsilon N\beta\le n$.

*Player 2 must expose himself.* Call a round **safe** for player 2 if he plays $T$ or $D_T$ in it, and **exposed** otherwise. A safe round costs him at least $e_2$. An exposed round brings him at most $g_2$. If he is still alive after $N$ rounds, of which $k$ were exposed, then
$m-e_2(N-k)+g_2k\ge0$, so $k\ge x$.

*Exposure is punished.* Player 2 chooses without seeing player 1's current draw. In an exposed round $T$ wins. So the probability that he is still alive after at least $x$ exposed rounds is at most $(1-\varepsilon)^x$. Adding the two failure probabilities gives the claim. $\square$

**Corollary W1 (explicit form). Proved.** Under the same assumptions let $D=e_2n-e_1m>0$. Then player 1 wins with probability at least
$$1-3\exp\Bigl(-\frac{D^2}{12\,c_1\max(\beta,e_2)(e_2+g_2)\,s}\Bigr).$$

*Proof.* Note $\beta\ge1$. Take $\varepsilon=\min(\frac12,\frac{D}{4\beta s})$ and $N=\lfloor n/(e_1+2\varepsilon\beta)\rfloor$. Since $2\varepsilon\beta m\le D/2$ and $e_1+2\varepsilon\beta\le c_1$,
$$e_2N-m\ \ge\ \frac{D-2\varepsilon\beta m}{e_1+2\varepsilon\beta}-e_2\ \ge\ \frac{D}{2c_1}-e_2,\qquad\text{so}\qquad x\ge\frac{D}{2c_1(e_2+g_2)}-1 .$$
Put $y=\varepsilon D/(2c_1(e_2+g_2))$. If $x>0$, then $(1-\varepsilon)^x\le e^{-\varepsilon x}\le e^{1/2}e^{-y}$. If $x\le0$, then $y\le\varepsilon\le\frac12$, so $e^{1/2}e^{-y}\ge1$ and the claim is trivial. Also $n\ge D/e_2$ gives $N\ge D/(c_1e_2)-1$, so
$e^{-\varepsilon N/3}\le e^{1/6}\exp(-\varepsilon D/(3c_1e_2))$. Finally $\varepsilon D\ge D^2/(4\max(\beta,e_2)s)$: this is clear if $\varepsilon=D/(4\beta s)$, and if $\varepsilon=\frac12$ it follows from $D\le e_2s$. Insert this. Both exponents are at least the one in the claim, and $e^{1/2}+e^{1/6}<3$. $\square$

**Corollary W2. Proved.** Let $w_2=0$, $d_1<c_1$, $e_2\ge1$.

1. If $e_2n\ge e_1m+\eta s$ with a fixed $\eta>0$, then $1-P\le3e^{-\text{const}\cdot s}$.
2. If counters are free for player 1 ($e_1=0$), then $P\to1$ as $n\to\infty$, uniformly in $m$ and in the caps.

*Proof.* (1) is Corollary W1 with $D\ge\eta s$. For (2), $N$ is not restricted by the cost of counters. Take $\varepsilon=n/(2c_1N)$ and let $N\to\infty$ with $n$ and $m$ fixed. Then $(1-\varepsilon)^x$ tends to $\exp\bigl(-\frac{n}{2c_1}\frac{e_2}{e_2+g_2}\bigr)$.
Player 1 runs out of energy only if he uses $T$ more than $\lfloor n/c_1\rfloor$ times. The number of uses tends to a Poisson variable with mean $n/(2c_1)$, so this probability tends to $\Pr(\mathrm{Poisson}(\frac n{2c_1})>\lfloor\frac n{c_1}\rfloor)$. Both terms are free of $m$ and tend to 0 as $n\to\infty$. $\square$

If $d_1\ge c_1$, Theorem W does not apply, but Theorem 3(a) gives a certain win under the corresponding condition $\lfloor n/c_1\rfloor>\lfloor m/e_2\rfloor$.

---

## 5. Theorem A: free counters on both sides, one weaker attack

If player 2's counters are free as well, waiting costs him nothing and Theorem W fails. The weaker attack of player 1 then does the work.

**Theorem A. Proved.** Let $d_1=0$, $w_2=0$, $w_1=1$, and let player 2's energy have a finite cap. Let $a_1$ be the cost of an effective weaker attack $W$ of player 1. Assume that every attack of player 2 that beats $W$ costs at least 1. Put $J=\lfloor n/\max(c_1,a_1)\rfloor$. Then for every $m$ and every such cap, the lower value of the game is at least
$$1-(1-\kappa)\,2^{-J},\qquad\text{which is } 1-2^{-(J+1)}\text{ for }\kappa=\tfrac12 .$$
Player 1 *wins* with probability at least $1-2^{-J}-\rho$ for every $\rho>0$. There is no condition on $d_2$.

*Proof.* Fix $0<r\le\frac12$. Player 1 makes at most $J$ attacks in the whole game. While he has attacks left and player 2 holds $m$, he attacks with probability $\varepsilon_m=r^{m+1}$. An attack is $T$ or $W$ with probability $\frac12$ each. Otherwise he plays $D_T$, or its substitute, for free. After $J$ attacks he only counters.
He can pay for all of this.

*He almost never loses.* He can lose only in a round in which $W$ meets a stronger attack, and player 2 pays $y\ge1$ for that attack. Put
$$h(m)=2K-Kr^{m+1},\qquad K=\frac{r}{1-r}\le2r .$$
Then $h$ is non-decreasing and $K\le h\le2K$. We show that $h(m_t)$, set to 1 after a loss of player 1 and to 0 after a win, does not rise on average. It suffices to look at each action of player 2.

* *An attack that costs $y\ge1$.* If play goes on, $h$ falls by $h(m)-h(m-y)=Kr^{m+1}(r^{-y}-1)\ge Kr^{m+1}\frac{1-r}{r}=r^{m+1}=\varepsilon_m$. The probability that player 1 loses now is at most $\varepsilon_m$.
* *An attack that costs 0.* It does not beat $W$, by assumption. So player 1 does not lose, and $h$ does not rise.
* *A charge.* If player 1 attacks, he wins. Otherwise $h$ rises by at most $Kr^{m+1}\le\varepsilon_mh(m)$. So the mean of $h$ after the round is at most $(1-\varepsilon_m)(1+\varepsilon_m)h(m)\le h(m)$.
* *A counter.* Player 1 does not lose, and $m$ does not rise.

After the last attack player 1 cannot lose. So he ever loses with probability at most $h\le2K\le4r$.

*The game is decided.* No action of player 2 survives both $T$ and $W$. So each attack of player 1 ends the game with probability at least $\frac12$. By the cap $\varepsilon_m$ is bounded below. So with probability 1 either the game ends or all $J$ attacks are made. The game is still undecided after $J$ attacks with probability at most $2^{-J}$. From then on player 1 only counters and gets at least $\kappa$.

Together the payoff is at least $1-4r-(1-\kappa)2^{-J}$, and the probability of a win is at least $1-4r-2^{-J}$. Let $r\to0$. $\square$

**The cap is used.** Without a cap player 2 could charge for ever, $\varepsilon_m$ would tend to 0, and the $J$ attacks might never be made. Whether the result holds without a cap is open.

*Computed check.* The best response of player 2 was computed in exact rational arithmetic in 6 small games with $J=1,\dots,5$. The bound $1-4r-2^{-(J+1)}$ holds in all of them (`proof_lk.log`).

---

## 6. Theorem O: exactly one effective weaker attack

**Theorem O. Proved.** Let $w_1=1$, $w_2=0$, $1\le d_1<c_1$ and $d_2<c_2$. Then LK reads
$$A=c_2n-e_1m,\qquad B=e_1m-e_2n,\qquad q=A+B=\alpha n,\qquad \Lambda=\mathrm{clip}(A/q,0,1),$$
and

1. player 2 wins with probability at least $1-\Lambda-O(1/s)$;
2. player 1 wins with probability at least $\Lambda-O(\sqrt{\log s/s})$.

So $P\to\Lambda$, uniformly over the states with $n+m=s$. The error is one-sided: $P$ can exceed $\Lambda$ only by $O(1/s)$. The bound for the other direction is weaker.

### 6.1 Proof of (1)

Let $C$ bound $c_1,c_2,d_1,d_2$, and let $b=4C^3$. Let $\mathcal W_2$ be the set of states with $e_1\lfloor m/c_2\rfloor>n$. There player 2 wins for certain by playing $T$ (Theorem 3(a) with the players exchanged). Define for player 2
$$f=1\text{ on }\mathcal W_2,\qquad f=p=\frac{B-b}{q}\text{ outside }\mathcal W_2\text{ where }B>b,\qquad f=0\text{ elsewhere.}$$

*Strategy.* On $\mathcal W_2$ he plays $T$. Where $f=p>0$ he plays $T$ with probability $p$ and $D_T$ otherwise. Elsewhere he charges.

*It is legal.* Outside $\mathcal W_2$ we have $n\ge e_1\lfloor m/c_2\rfloor>e_1(m/c_2-1)$, so $A>-e_1c_2\ge-C^2$. Hence $1-p=(A+b)/q>0$. From $B>b$ we get $m>b/e_1\ge4C^2$ and then $n>4C^2-C\ge C+1$. So both players can afford every action used, and player 2 may name $T$.

*One round.* If player 1 plays anything but $T$ or $D_T$, player 2's $T$ wins, and he gets at least $p$. If player 1 plays $T$ or $D_T$, he pays $\xi\in\{c_1,e_1\}$ and the game goes on. Player 2 pays $c_2$ with probability $p$ and $e_2$ otherwise, on average $e_2+\alpha p$. The new $q$ is $q'=\alpha(n-\xi)>0$, whatever player 2 played.
The expected new value of the formula $p$ is therefore exactly
$$\mathbb E\,p'=\frac{pq+e_2\xi-e_1(e_2+\alpha p)}{q'}=p+\frac{(\xi-e_1)(e_2+\alpha p)}{q'}\ \ge\ p .$$
At the new state $A'+b\ge-2C^2+4C^3>0$, so $p'<1$, and thus $f\ge p'$ there. So condition (1) of Lemma 1 holds. On $\mathcal W_2$ it holds because $T$ wins or keeps the state in $\mathcal W_2$. Condition (2) is clear from the strategy.

*Conclusion.* Player 2 wins with probability at least $f$. On $\mathcal W_2$ this is 1. Outside $\mathcal W_2$ we have $A>-C^2$, so $n$ is at least a constant times $s$ minus a constant. There $1-\Lambda\le\max(B,0)/q$ and hence $f\ge1-\Lambda-b/q=1-\Lambda-O(1/s)$. $\square$

### 6.2 Proof of (2)

*Constants.* Now let $C\ge1$ bound all costs and both charge gains. Constants $C_3,C_4,C_5$ will depend only on $C$. The constant $K$ is chosen last and is large. Put
$$\psi(s)=K\sqrt{s\log s},\qquad g=\frac{A-\psi(s)}{q},\qquad u=1-g=\frac{B+\psi(s)}{q}.$$

*Four regions.*

* $\mathcal W_1$: $e_2\lfloor n/c_1\rfloor>m$. Player 1 wins for certain by playing $T$. Put $F=1$.
* $\mathcal H$: outside $\mathcal W_1$, $B<-\psi/2$. Then $e_2\ge1$ and $D=e_2n-e_1m=-B>\psi/2$. By Corollary W1 player 1 wins with probability at least $F:=1-3s^{-\theta K^2}$, where $\theta=1/(48c_1\max(\beta,e_2)(e_2+g_2))$.
  At small $s$ this $F$ can be negative. That does no harm. At a starting state in $\mathcal H$ the bound is then empty, and play enters $\mathcal H$ from $\mathcal G$ only where $s$ is large.
* $\mathcal G$: outside $\mathcal W_1$, $B\ge-\psi/2$ and $A>\psi$. Put $F=g$.
* Elsewhere $A\le\psi$. Put $F=0$.

*Facts on $\mathcal G$.* Since $A>0$, $c_2n>e_1m\ge m$, so $n\ge s/(2C)$. Since $\psi<A\le Cs$, we have $s/\log s\ge(K/C)^2$. So $s$ is as large as we like if $K$ is large. Also $n\le q\le Cn$, and $\frac{\psi}{2q}\le u$, and $0<g<1$.

*Change of $g$ in a round.* Suppose player 1 pays $\xi$, player 2 pays $y$ (with $y=-g_2$ for a charge), and play goes on. As in formula (5.1) of `PROOFS.md`,
$$g'-g=\frac{e_1y-\xi\lambda+\delta\psi}{q'},\qquad\lambda=c_2-\alpha g=e_2+\alpha u,\qquad\delta\psi=\psi(s)-\psi(s'),\qquad q'=\alpha(n-\xi).\tag{6.1}$$
Because $K\sqrt{\log s/s}\le C$ on $\mathcal G$, $|\delta\psi|\le4C^2$. Hence $|g'-g|\le C_4/n$ with $C_4$ independent of $K$. If $\xi+y\ge1$, concavity of $\psi$ gives $\delta\psi\ge\psi'(s)\ge\frac K2\sqrt{\log s/s}$.

**Case $m\ge c_2$.** Player 1 plays

* the effective weaker attack with probability $\varepsilon=e_1/n$,
* $T$ with probability $\tau=C_3/(nu)$, where $C_3=C_4+C$,
* $D_T$ otherwise. It costs $e_1=d_1$.

Since $nu\ge\psi/(2C)$, $\varepsilon+\tau\le\frac12$ for large $K$. We compare the expected new value of $g$ (1 after a win, 0 after a loss) with $g$.

*Player 2 plays $T$.* The weaker attack loses, which contributes $-\varepsilon g$. $D_T$ changes $g$ by $(e_1\alpha g+\delta\psi)/q'\ge\varepsilon g+\delta\psi/q$. $T$ contributes at least $-\tau C_4/n$. The sum is at least
$$\frac{\delta\psi}{2q}-C_5\Bigl(\frac1{n^2}+\frac{\tau}{n}\Bigr).\tag{6.2}$$

*Player 2 plays $D_T$.* The weaker attack wins, which contributes $+\varepsilon u$. $D_T$ changes $g$ by $(-e_1\alpha u+\delta\psi)/q'$, and $e_1\alpha u/q'\le\varepsilon u(1+2C/n)$. $T$ contributes at least $-\tau C_4/n$. The sum is again at least (6.2).

*(6.2) is non-negative for large $K$.* In both columns $\xi+y\ge e_1\ge1$, so $\frac{\delta\psi}{2q}\ge\frac{K}{4Cn}\sqrt{\frac{\log s}{s}}$. On the other side $\frac1n\le\frac{2C}{s}$ and $\tau\le\frac{2CC_3}{K\sqrt{s\log s}}$. After multiplying by $n\sqrt{s/\log s}$, the left side is $K/(4C)$ and the right side stays bounded as $K$ grows.

*Player 2 plays anything else.* $T$ wins, which contributes $\tau u=C_3/n$. The weaker attack contributes at least $-C/n$, and $D_T$ at least $-C_4/n$. The sum is non-negative by the choice of $C_3$. This is where $D_T$ must stop every other attack of player 2, that is, where $w_2=0$ is used.

**Case $m<c_2$.** Player 2 cannot pay for $T$. If $e_2\ge1$, the state would lie in $\mathcal W_1$, because $n$ is large. So $e_2=d_2=0$, $\alpha=c_2$ and $\lambda=c_2u$. Player 1 plays $T$ with probability $g$ and the effective weaker attack with probability $u$. Against $D_T$ the weaker attack wins, and the sum is at least $u^2-gu\,c_1c_2/q'$.
This is non-negative because $u\ge\psi/(2q)$ and $\psi$ is large. Against anything else $T$ wins, which gives at least $g$.

**The value $F$ at the new state is at least $g'$.** In $\mathcal G$ they are equal. Where $A'\le\psi(s')$, $g'\le0$. In $\mathcal W_1$, $F=1$, and $g'<1$ because $B'\ge B-2C^2$ and hence $B'+\psi(s')\ge\psi(s)/4>0$. In $\mathcal H$ the same estimate gives
$1-g'=(B'+\psi(s'))/q'\ge\psi(s)/(8Cs)=\frac K{8C}\sqrt{\log s/s}$. For large $K$ this exceeds $3s'^{-\theta K^2}$.

*How large $K$ must be for this step.* If $e_2\ge1$, the last comparison needs $\theta K^2\ge\frac12$, that is
$$K^2\ \ge\ 24\,c_1\max(\beta,e_2)(e_2+g_2).\tag{6.3}$$
If (6.3) fails, $3s^{-\theta K^2}$ decays more slowly than $\sqrt{\log s/s}$. The step then fails at states on the edge between $\mathcal G$ and $\mathcal H$ for arbitrarily large $s$, not only for small $s$.
The right side of (6.3) can be of order $C^3$. So $K$ must sometimes grow like $C^{3/2}$, and no fixed multiple of the largest cost is enough for all settings. Condition (6.3) is necessary for this step. We do not claim that it is sufficient for the whole proof.
The proof takes $K$ large after $C_3,C_4,C_5$ are fixed, so it is not affected.

**Conclusion.** Player 1 uses this strategy until the state leaves $\mathcal G$, and then the winning strategy for $\mathcal W_1$ or $\mathcal H$. Until then $g$ is a bounded submartingale.
Lemma 1 cannot be quoted here. Its condition (2) asks for $T$ with probability at least $g$, but for $m\ge c_2$ player 1 plays $T$ only with probability $\tau$. The following argument replaces that condition.
In $\mathcal G$ he never charges. If $m\ge c_2$, he plays $D_T$ with probability at least $\frac12$, and it costs $d_1\ge1$. If $m<c_2$, he plays $T$ with probability $g$, and it costs $c_1\ge1$. So in every round he pays at least 1 with conditional probability at least $\min(g,\frac12)$. With finite energy he cannot do this for ever unless $g\to0$. So play that stays in $\mathcal G$ for ever contributes a limit of 0.
Hence he wins with probability at least $g=\frac Aq-\frac\psi q=\Lambda'-O(\sqrt{\log s/s})$ with $\Lambda'=A/q\ge\Lambda$. In $\mathcal W_1$ and $\mathcal H$ the claim is clear. Where $A\le\psi$, either $\Lambda=0$ or $\Lambda\le\psi/q=O(\sqrt{\log s/s})$, so nothing more is needed. $\square$

**What is not explicit.** The proof shows that a suitable $K$ exists. It does not compute one. Condition (6.3) is a lower limit on it. The choice of $K$ has a visible effect in the checks (Section 9.4).

---

## 7. The replacement law and the exact condition

**Theorem LK. Proved.** Assume not both $d_1\ge c_1$ and $d_2\ge c_2$. Let $n,m\to\infty$ with $n/s\to z\in(0,1)$, where $z$ is not a jump of LK. If $w_1=1$, $w_2=0$ and $d_1=d_2=0$, assume also that player 2's energy has a finite cap, which may grow along the sequence, and that his attacks that beat player 1's weaker attack cost at least 1. Make the same assumption with the players exchanged.
Then the lower and the upper value tend to the value given by LK.

The proof below leaves the case of two free counters and exactly one effective weaker attack open without a cap, because Theorem A uses the cap. `COUNTER_LIMITS.md`, Section 8.5, treats that case without a cap.

*Proof.*

**Case 0: $k_1=c_1$ and $k_2=c_2$.** LK is C2. In the proof of Theorem 2 of `PROOFS.md`, player 1's weaker attack has weight $\varepsilon=\alpha\lambda_1/q$, which is 0 if $d_2\ge c_2$. Its only other use is at states with $m<c_2$ (Section 5.6 there), and those states need $e_2=0$, which is impossible if $d_2\ge c_2\ge1$.
So player 1 needs an effective weaker attack only if $d_2<c_2$, and in Case 0 he has one then. The same holds for player 2. So Theorem 2 applies.

In all other cases at least one weaker attack is not effective.

**$w_1=w_2=0$.** Now $A=e_2n-e_1m=-B$.

* If $e_1=e_2=0$, both counters are free and stop everything. Each player can counter for ever, so neither can be made to lose. The value is $\kappa$ at every state.
* Otherwise suppose $e_2z>e_1(1-z)$, so $e_2\ge1$. If $d_1<c_1$, Corollary W2(1) gives $P\to1$. If $d_1\ge c_1$, Theorem 3(a) gives $P=1$ for large $s$. The case $e_2z<e_1(1-z)$ is the mirror image. The only jump is at $n/e_1=m/e_2$.

**$w_1=1$, $w_2=0$.** We may assume $d_1<c_1$, since otherwise $k_1=c_1$ and we are in Case 0.

* $d_1=0$, $e_2\ge1$: LK is 1. Use Corollary W2(2).
* $d_1=0$, $e_2=0$: LK is 1. Use Theorem A. Here $J\to\infty$, and the bound does not depend on the cap.
* $d_1\ge1$, $d_2\ge c_2$: LK jumps from 0 to 1 at $n/e_1=m/c_2$. Above the jump use Corollary W2(1), below it Theorem 3(a) for player 2.
* $d_1\ge1$, $d_2<c_2$: Theorem O.

**$w_1=0$, $w_2=1$.** Exchange the players. $\square$

**Corollary N (exact condition for C2). Proved.** Assume not both $d_1\ge c_1$ and $d_2\ge c_2$, and make the cap assumption of Theorem LK where it applies. The law C2 gives the limit at every fixed share (jumps of LK aside) **if and only if**, for each player $i$,

> $d_i\ge c_i$, **or** the opponent of player $i$ has a weaker attack that player $i$'s counter to the top attack does not stop.

*Proof.* If the condition holds, $k_1=c_1$ and $k_2=c_2$, and LK is C2. Suppose it fails for player 1: $d_1<c_1$ and $w_2=0$, so $k_1=e_1<c_1$. Since $e_1e_2<c_1c_2$, there is an open interval of shares on which both C2 quantities $A_0=c_2n-e_1m$ and $B_0=c_1m-e_2n$ are positive, so C2 lies strictly between 0 and 1.
If $k_2=c_2$, LK has the same $A$ and a smaller $B$, so LK is strictly larger than C2 on the whole interval. If $k_2=e_2<c_2$, LK takes only the values 0, 1 and $\kappa$ away from its jump, while C2 is strictly increasing in the share there. So the two agree at one share at most. $\square$

**Reading the corollary.**

* The weaker attack is **necessary** for a player whose opponent has a counter cheaper than the top attack. This includes the original rules, where counters are free. There both weaker attacks are needed, with a finite cap on energy. The cap is used when exactly one of the two is removed. If both are removed, the game is a draw with or without a cap.
* It is **not necessary** for a player whose opponent's counter costs at least as much as the opponent's top attack. Example: in $(2,3,4,1)$ player 2's weaker attack can be removed and C2 still holds. Removing player 1's breaks it.
* One weaker attack is enough. Further levels do not change the limit.
* With one attack level and at least one cheap counter ($d_i<c_i$ for some $i$), C2 always fails. The limit is winner-takes-all at $n/e_1=m/e_2$, or a draw if both counters are free.
* Charge gains, the cost of the weaker attack and the caps do not change the limit when C2 holds. They change the error at finite stocks.

**Relation to `PROOFS.md`.** Section 5.8 and item 4 of Section 10 in the version of `PROOFS.md` that was audited say that for one attack level with $d>0$ the failure of C2 is computed and not proved. The case $w_1=w_2=0$ of Theorem LK and Corollary N now prove it.
They also treat counters that stop weaker attacks. On these points this file replaces those remarks.

Epirito (2022, a LessWrong post) notes informally that an unpunished block leads to endless play and that a second, stronger weapon removes this. We are not aware of an earlier statement that a second, weaker attack is needed for a share law. This rests on a limited search. Fox and Kimeldorf (1969, 1970), Kimeldorf and Lang (1977, 1978) and Karlin (1959) were not read in full.

---

## 8. Limits on consecutive counters

Now each player $i$ may use at most $K_i$ counters in a row. After that he must charge or attack before he may counter again. $K_i$ is a parameter: 0, any whole number, or none. In this section $K$ is player 1's limit and is finite.

**Proposition R (certain loss). Proved.** Put
$$R=\max\{a+D:\ a,D\ge0\text{ integers},\ c_1a+d_1D\le n,\ D\le K(a+1)\}.$$
If $\lfloor m/c_2\rfloor\ge R+1$, player 2 wins for certain. Costs, gains, levels and limits may differ between the players.

*Proof.* Player 2 plays $T$ in each of the first $\lfloor m/c_2\rfloor$ rounds. He can pay for all of them. Player 1 survives such a round only by $T$, at cost $c_1$, or by $D_T$, at cost $d_1$. So while he survives he never charges. Suppose he has survived with $a$ top attacks and $D$ counters. Then $c_1a+d_1D\le n$.
The $a$ attacks separate the counters into at most $a+1$ runs, each of length at most $K$, so $D\le K(a+1)$. Counters already used at the start only shorten the first run. So he survives at most $R$ rounds, which is fewer than player 2 can play. $\square$

**Corollary R1. Proved.** As stocks grow, $R/n\to(K+1)/(c_1+Ke_1)$. Hence at every fixed share
$$\frac{n}{n+m}\ <\ z_0=\frac{c_1+Ke_1}{c_1+Ke_1+(K+1)c_2}$$
player 1 loses for certain once the stocks are large. With free counters and equal top attack costs $z_0=1/(K+2)$. In general $z_0$ is not $1/(K+2)$. The two are equal exactly when $c_1+Ke_1=c_2$, for example for $c_1=2$, $d_1=1$, $K=1$, $c_2=3$.

*Proof.* If $d_1<c_1$, counters are the cheaper way to survive, so $R$ is reached, up to a bounded error, with $D=K(a+1)$ and $a\approx n/(c_1+Kd_1)$. Then $R\approx(K+1)a$. If $d_1\ge c_1$, attacking is at least as cheap, and $R\approx n/c_1$, which is the same formula with $e_1=c_1$. The condition of Proposition R becomes $m/c_2>R$, up to a bounded error. $\square$

**Consequence.** Let $d_1<c_1$, and let both weaker attacks be effective. Without a limit C2 is positive for all shares above $e_1/(e_1+c_2)$, and this is below $z_0$. So **every finite limit on player 1's counters breaks C2** on the interval between these two shares. With free counters and equal costs, the plain share law fails for all shares below $1/(K+2)$.

**Proposition Z (zero energy). Proved, corrected after the audit.** Let counters be free, let player 1 be limited to $K$ counters in a row, let every attack of player 1 cost at least 1, and let player 2 have an attack of cost 1. If player 1 has 0 energy, has not yet used a counter, and faces $m\ge K+1$, he loses for certain.

*Proof.* Player 2 plays the attack of cost 1 in $K+1$ rounds. With 0 energy player 1 cannot attack, because each of his attacks costs at least 1. Charging loses. So he must counter in every round, and his energy stays at 0. After $K$ counters he may not counter again. $\square$

*The assumption on player 1's attacks is needed.* The first version of this file left it out, and the statement was then false. An attack that costs 0 cancels player 2's attack of the same level for free and ends the run of counters.
Example: player 1's attacks cost 0 and 2, player 2's cost 1 and 2, all counters are free, and both players have the limit $K$. With player 1 at 0 energy the solved win probabilities are as follows.

| Limit $K$ | $m=2$ | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| 1 | 0.333 | 0.205 | 0 | 0 | 0 |
| 2 | 0.429 | 0.282 | 0.094 | 0.051 | 0 |

The false version claimed 0 from $m=K+1$ on. In this example Proposition R still gives certain loss from $m=(K+1)c_2$ on, that is from $m=4$ and $m=6$. This agrees with the table. The corrected proposition covers every rule in which no attack is free, for example attack costs 1, 2 and 3.

**Law KL. A conjecture when this section was written, since proved** as Theorem L of `COUNTER_LIMITS.md`, with an error bound. Let both players have an effective weaker attack. Let player $i$ attack with probability $p$ whenever he may still counter, and for certain when he has reached his limit. The mean number of rounds from one attack to the next is $\sum_{j=0}^{K_i}(1-p)^j$. So he attacks in a fraction
$$f_i(p)=\frac{p}{1-(1-p)^{K_i+1}}\qquad(f_i(p)=p\text{ without a limit})$$
of the rounds. His mean spending per round is $S_i(p)=c_if_i(p)+e_i(1-f_i(p))$. The claim is that $P$ tends to the solution of
$$\frac nm=\frac{S_1(P)}{S_2(1-P)},$$
clipped to 0 and 1, and that the counters already used at the start do not matter in the limit.

*Why it is plausible.* Without limits this equation is C2 (`PROOFS.md`, Section 4). Its solution reaches $P=0$ at the share $z_0$ of Corollary R1, because $f_1(0)=1/(K+1)$. So it agrees with what is proved. In the contested region this file has only the spending argument above and computation. The proof is in `COUNTER_LIMITS.md`, Sections 3 to 6.

For free counters and equal top attack costs the law reads $n/m=f_1(P)/f_2(1-P)$. With $K_1=K_2=K$:

| Limit $K$ | $P$ at share 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|
| 1 | 0 | 0 | 0.200 | 0.5 |
| 2 | 0 | 0.121 | 0.322 | 0.5 |
| 4 | 0.073 | 0.244 | 0.379 | 0.5 |
| 10 | 0.182 | 0.296 | 0.399 | 0.5 |
| none | 0.2 | 0.3 | 0.4 | 0.5 |

---

## 9. Computed evidence

All numbers in this section are **computed**, not proved. $s$ is the total stock. An error is a largest absolute difference between the solved win probability and a law, over the states with total energy within 1 of $s$ or, in some later runs, equal to $s$.

### 9.1 Solver and order of events

The solver (`mech.c`) records the duality gap of every one-round game. The largest gap on the grid is $2.9\cdot10^{-8}$. It iterates from above and from below, which brackets the value. An AI reviewer wrote a second solver, which agreed on the 11 grid cells it re-solved.

With costly counters the bracket does not always close, because play can cycle at low energy for ever (Proposition 8 of `PROOFS.md`). In 37 of the 92 cells in which LK equals C2, the bracket at $s=240$ is at least as wide as the reported error. For all 37 a discounted version of the game was solved at stock 40. Its value approaches the reported number as the discount vanishes. If the bracket width is added to the error, all 92 cells still pass.

The predictions were written to `PREDICTIONS.txt` before the grid was solved, and those for the later tests to `PREDICTIONS2.txt`. The only evidence for this order is file times and a hash written by the same agent. Nothing was committed to version control. This is separate from the frozen test in `PREREGISTRATION.md`.

### 9.2 The grid

There are 9 cost settings and 18 rule variants, so 162 cells, at $s=60,120,240$. A law **holds** in a cell if its error falls at both doublings and $E(240)\le0.8\,E(120)$, or if $E(240)<0.001$. It **fails** if $E(240)\ge0.9\,E(120)$. Otherwise the cell is **unclear**. For LK, shares within 0.1 of a jump were left out. This was part of the rule from the start.

| Cells | Holds | Unclear | Fails | Bracket too wide to judge |
|---|---|---|---|---|
| LK equals C2 (92) | 92 | 0 | 0 | 0 |
| LK differs from C2 (70), scored for LK | 47 | 8 | 1 | 14 |

Only the second row can tell the two laws apart, so the numerical support for LK is 47 of 70 cells, not 139 of 162. In all 56 cells of that row whose bracket closed, the error of C2 rises from $s=120$ to $s=240$, even after the bracket width is subtracted.

The first guess was that C2 needs both weaker attacks in every case. The grid contradicts it in two cells, both in $(2,3,4,1)$. One of these is no separate evidence, because by Lemma M2 it is the same game value as the base cell.

Each of the 162 limits now also follows from a proof: 90 from Theorem 2, 2 from Case 0, 26 from Theorem O, 36 from Theorem W with Theorem 3(a), 4 from Theorem A (with a finite cap), and 4 are draws.

### 9.3 The slow cells

The eight unclear cells and the failing one were solved again at larger stocks. The error of LK keeps falling. The failure is therefore read as slow convergence, which fits the weak rate in Theorem O(2).

| Setting | Variant | $s=240$ | 480 | 960 |
|---|---|---|---|---|
| (4,3,3,1), the failing cell | weaker attack for player 2 only | 0.561 | 0.475 | 0.380 |
| (4,3,3,1) | player 2's counters cover | 0.628 | 0.513 | 0.401 |
| (4,3,3,1) | weaker attack for player 1 only | 0.055 | 0.044 | 0.034 |
| (4,3,3,1) | player 1's counters cover | 0.058 | 0.045 | 0.034 |
| (3,1,3,2) | player 1's counters cover | 0.455 | 0.352 | 0.264 |
| (3,1,3,2) | weaker attack for player 1 only | 0.418 | 0.333 | 0.255 |
| (3,1,3,2) | weaker attack for player 2 only | 0.065 | 0.050 | 0.038 |
| (4,2,4,2) | weaker attack for player 1 only | 0.182 | 0.141 | 0.106 |

The ninth cell is the mirror image of the last row. In the failing cell the error is 0.292 at $s=1920$, and the reviewer's solver gave 0.218 at $s=3840$. These errors are still large. For this cell the limit rests on the proof, and the numbers only fail to contradict it.

The one-sidedness of Theorem O is visible. For $(4,2,4,2)$ with the weaker attack for player 1 only, $P$ exceeds LK by at most 0.0244, 0.0123 and 0.0062. This halves at each doubling, as $O(1/s)$ predicts. In the slow direction the numbers suggest an error of about $1/\sqrt s$. The proof gives $\sqrt{\log s/s}$.

### 9.4 Checks of the proofs

* *Theorem O(1).* The inequality holds at every state with $s\le2500$ in 8 settings, up to rounding.
* *Theorem O(2), stored check (`proof_lk.log`).* It covers random states only, in 8 settings. With $K$ equal to 5 times the largest cost, all margins at the sampled states are positive at stocks $10^6$ and $10^8$. With 1.5 times, some are slightly negative, and in one earlier sample two states at the edge of $\mathcal G$ failed badly.
  This check does not test the $F$ of Section 6.2. In $\mathcal H$ it uses the best bound of Theorem W over a grid of $\varepsilon$, which is sharper than the bound $1-3s^{-\theta K^2}$ of the proof.
* *Theorem O(2), edge to $\mathcal H$, with the $F$ of the proof.* With $K$ equal to 5 times the largest cost **the inequality fails** at this edge in many settings. The audit's example is $(5,1,4,2)$ with charge gain 1, $K=25$ and state $(348820,651180)$. There $g=0.9334$. After $D_T$ against $T$ the state $(348819,651176)$ lies in $\mathcal H$, where $F=0.8504$. The expected change is about $-0.08$.
  Here $\theta K^2=0.217$, so (6.3) is violated.
* *New check after the audit.* States next to the edges of $\mathcal G$ and random states inside it were tested in 11 settings, all in the case $m\ge c_2$, with charge gain 1 and stocks between $10^6$ and $2\cdot10^{10}$. With $K$ equal to 5 times the largest cost the inequality failed at the edge to $\mathcal H$ in 8 of the 11 settings, always with $\theta K^2<\frac12$.
  With $K$ at least 1.05 times the smallest $K$ that (6.3) allows, and at least 5 times the largest cost, there was no violation. With the sharper bound of the stored check there was none at this edge either, at stocks from $10^6$ to $2\cdot10^8$ in the 10 settings with $e_2\ge1$. These are samples, not a proof. The scripts are not stored in the repository.
* *Theorems W and O(1) against solved games.* In 7 cells at $s=240$ the solved brackets never violate the proved bounds.
* *While this file was written*, the bound of Theorem W was compared with an exact best response of player 2 in 253 random small cases, 168 of them with a non-trivial bound. Corollary W1 was compared with the bound of Theorem W at about 204,000 random states. The step in 6.1 was checked in exact fractions at 11,232 random states. The condition in Corollary N was checked against the two formulas for 3,300 combinations of costs and $w_1,w_2$. $R$ was compared with the exact longest survival for $n<60$ in 5 settings. There was no violation. This script is not stored in the repository.
* *Theorems W and A in the slow cells of the grid.* For free counters the 10 cells with one-sided limits did not converge, so the solver gives lower bounds only. At stock 120 and share 0.1 the weakest is 0.742, against a limit of 1.

### 9.5 Where the weaker attack is not necessary

Six further settings with $d_1\ge c_1$ and $d_2<c_2$ were solved. Without player 2's weaker attack C2 still holds, with errors of 0.029 to 0.059 at $s=240$ that fall at each doubling. Without player 1's weaker attack the error of C2 grows in all six, to between 0.33 and 0.92 at $s=240$. One of these six, $(3,3,3,0)$, has a wide bracket, so its number is not reliable.

### 9.6 Finite stocks without an effective weaker attack

**Formula BL. Conjecture.** Let $w_1=w_2=0$ because each player has only one attack level, and let $0<d_i<c_i$. Then LK is a jump. At finite stock it is smoothed over a lead of order $\sqrt s$. Put
$$a=(c_1-d_1)(g_2+d_2),\quad b=(c_2-d_2)(g_1+d_1),\quad V=2P-1,\quad V_0=\frac{b-a}{a+b},\quad \Phi(V)=-a\ln(1-V)-b\ln(1+V),$$
$$\zeta=\frac{d_2n-d_1m}{\sqrt{\frac12\left(\frac n{d_1}+\frac m{d_2}\right)}} .\qquad\text{Then}\qquad \frac{\zeta^2}4=d_1d_2\bigl(\Phi(V)-\Phi(V_0)\bigr),\quad \operatorname{sign}\zeta=\operatorname{sign}(V-V_0).$$
On the line $n/d_1=m/d_2$ this gives $P=b/(a+b)$, which is $\frac12$ only if $a=b$. For equal costs $c,d$ and gains $g$ it reduces to $|V|=\sqrt{1-\exp\bigl(-\frac{d(n-m)^2}{2(c-d)(g+d)s}\bigr)}$. Here the charge gain does matter.

*Formal derivation.* Suppose that both players mostly counter and mix in rare attacks and charges. Player 1 is indifferent between his counter and $T$ if player 2 charges with probability $(c_1-d_1)V_n/(1-V)$. He is indifferent between his counter and a charge if player 2 attacks with probability $(g_1+d_1)V_n/(1+V)$.
Then $d_1V_n+d_2V_m=V_nV_m\bigl[\frac a{1-V}-\frac b{1+V}\bigr]$, and $V=F(\zeta)$ gives the formula. Error terms were not controlled, so this is not a proof.

*Evidence.* The formula was first found for equal costs and gains. The general form was then written down and tested on six cells with unequal costs or gains. The largest error over all shares falls from between 0.09 and 0.48 at $s=60$ to between 0.021 and 0.056 at $s=960$. For two of the six cells the author already knew the share at which $P=\frac12$.

### 9.7 How optimal play changes

If both weaker attacks are effective and $d_i<c_i$, solved play at large stock uses the top attack with probability about $P$ and the counter with probability about $1-P$. The weaker attack has probability of order $1/s$, and nobody charges in contested states. For $(3,0,3,0)$ the largest difference between $P$ and the probability of the top attack is 0.047, 0.023 and 0.011 at $s=60,120,240$.

If only player 1 has an effective weaker attack, his top attack becomes rare. At share 0.4 its probability is 0.101, 0.065, 0.039 for $(4,2,4,2)$ and 0.092, 0.071, 0.055 for $(5,1,3,2)$ at the same stocks. This fits the reading in Section 2: he can sit behind a safe counter.

If $d_1>c_1$, player 1's top attack has probability close to 1. If $d_1=c_1$ it ties with the counter and is not determined. One line of `PREDICTIONS.txt` treated these two cases alike and is wrong for $d_1=c_1$.

### 9.8 Counter limits

*Certain loss.* In 6 games every state covered by Proposition R has solved upper bound 0. The reviewer found the same in 6 further games with unequal costs and limits.

*Law KL, equal players, starting with no counters used.* The error falls at every step to a larger stock in every game tested. The table gives it at the largest stock.

| Attack costs, counter cost | $K$ | Largest $s$ | Error of KL | Error of the law without limits |
|---|---|---|---|---|
| 1, 2; free | 1 | 240 | 0.012 | 0.331 |
| 1, 2; free | 2 | 240 | 0.011 | 0.247 |
| 1, 2; free | 4 | 180 | 0.013 | 0.162 |
| 1, 2, 3; free | 1 | 240 | 0.015 | 0.332 |
| 1, 2, 3; free | 2 | 240 | 0.013 | 0.247 |
| 1, 2, 3; free | 4 | 180 | 0.015 | 0.162 |
| 1, 2, 3; free | 8 | 100 | 0.014 | 0.098 |
| 1, 3; cost 1 | 2 | 240 | 0.009 (bracket 0.014) | 0.214 |

*Law KL, unequal players.* These four cells were predicted before solving. Each player is written as (top attack cost, counter cost, limit).

| Player 1 | Player 2 | Errors, doubling from $s=30$ |
|---|---|---|
| (2, 1, 3) | (3, 0, 1) | 0.099, 0.049, 0.027 |
| (4, 1, 2) | (3, 2, none) | 0.090, 0.048, 0.025, 0.013 |
| (2, 3, 2) | (3, 0, 2) | 0.129, 0.063, 0.044, 0.021 |
| (4, 0, 3) | (3, 1, 1) | 0.085, 0.044, 0.027 |

Over all possible starting counters the error is larger but also falls, for example 0.021 against 0.013 in the second cell at $s=240$. In that cell the bracket is about as wide as the error.

*One example rule*: free counters, attacks of cost 1 to 3 and the limit $K=4$ for both players.

| Share | 0.2 | 0.3 | 0.4 |
|---|---|---|---|
| KL | 0.073 | 0.244 | 0.379 |
| Solved, $s=180$ | 0.081 | 0.246 | 0.379 |

With 0 energy against $m=1,2,3,4$ the win probability is 0.179, 0.069, 0.024, 0.010. From $m=5$ on it is 0, as Proposition Z says. These numbers are the same at the two caps tried, 8 and 60.

*One attack level with a limit.* With free counters and no limit this game is a draw. With a finite limit it tends to winner-takes-all at $n=m$ in every case solved. For attack cost 1 and $K=1$, $P$ at share 0.4 is 0.040, 0.008, 0.0003 at $s=60,120,240$. For $K=4$ it is 0.210 and 0.131 at $s=60,120$. This is computed only.

---

## 10. What is open

1. **Law KL** in the contested region. *Since proved in `COUNTER_LIMITS.md`* (Theorem L; AI checks only). This file proves only the region of certain loss.
2. **Formula BL.** Only a formal derivation exists. The case of fully covered weaker attacks was treated for equal costs and gains only.
3. **Theorem A without a cap** on player 2's energy. Theorem LK and Corollary N inherit this gap when both counters are free and exactly one weaker attack is effective. *Since proved without a cap*, by another argument, in `COUNTER_LIMITS.md`, Section 8.5.
4. **Explicit constants and the true rate in Theorem O(2).** The proof gives $\sqrt{\log s/s}$. The numbers suggest $1/\sqrt s$. Condition (6.3) shows how large $K$ must be for one step only.
5. **One attack level with a counter limit.** Winner-takes-all is computed here, not proved. *`COUNTER_LIMITS.md`, Section 8.5, now proves it* without caps, for rules in which the opponent's stock does not decide which counters are legal.
6. **Lemmas M1 and M2 with counter limits.** They are stated without limits. Lemma S of `COUNTER_LIMITS.md`, Section 7.3, proves the monotonicity in own and opposing stock with limits, for counters that do not cover. Lemma M2 with limits is still open.
7. **A human check** of all proofs in this file, above all of Section 6.2. So far only AI agents have checked them.

## 11. Files

All in `research/mechanism/`.

| Content | Files |
|---|---|
| Original proofs of W, A, O and LK, with checks | `proof_lk.py`, `proof_lk.log` |
| Monotonicity and dominance | `check_dominance.py`, `check_dominance.log` |
| Counter limit: proof, checks, example rule | `check_limit.py`, `check_limit.log`, `run_limit.py`, `limit.log` |
| Frozen predictions | `PREDICTIONS.txt`, `PREDICTIONS2.txt` and their `.sha256` files |
| Grid of 162 cells and scoring | `cells.py`, `run_grid.py`, `score.py`, `score.txt` |
| Tests added after review | `run_repair.py`, `repair_*.log` |
| Slow cells at $s=1920$ | `run_layer.py`, `onesided2.log`, `run_narrow.py`, `narrow.log` |
| Free counters, one-sided | `check_free_onesided.py`, `check_free_onesided.log`, `check_free_onesided2.log` |
| Optimal play | `run_mixing.py`, `mixing.log`, `mixing_more.log`, `check_strict.log` |
| Formulas of all laws | `laws.py` (KL is `limlaw2`, BL is `layer2`) |
| Solver | `mech.c`, `mech.py` |

## 12. The audit and the changes made after it

The auditor was an AI agent that had this file but not the working notes. The first three lists below report what it said. Its scripts are not stored here.

**Derived again and found correct.** Lemmas M1 and M2, Theorem W, Corollaries W1 (all constants) and W2, Theorem A, Theorem O(1), Theorem O(2) for large $K$, every case of Theorem LK, Corollary N, Proposition R and the limit in Corollary R1. Also the agreement of KL with C2 and with $z_0$, and the formal derivation of BL.
KL and BL were conjectures at that time. BL still is one. For KL see the note at the top.

**Tested numerically with its own code.** It reports no violation in these tests:

* Lemmas M1 and M2 in 60 random games. One deviation of $10^{-5}$ came from a run that had not converged.
* The bounds of Theorem W and Corollary W1 at 55,014 states.
* Theorem O(1) at 116,724 states in exact fractions.
* Theorem O(2) at 8,000 random states, with $K$ equal to 10 and 40 times the largest cost.
* Best responses for Theorem A with $J=1,2,3$.

It also reproduced the table in Section 2, the entries 0.182 and 0.561 at $s=240$ in Section 9.3, the table of KL in Section 8, and the numbers for the example rule with $K=4$ at zero energy.

**Not checked by the auditor.** The grid counts of Section 9.2, the numbers in Section 9.7, and the KL results for unequal players in Section 9.8.

**Changed after the audit.**

| Where | Change |
|---|---|
| Proposition Z | It was false as stated. The assumption that every attack of player 1 costs at least 1 was added, with a counterexample to the old version |
| Section 9.4, Theorem O(2) | The old text suggested that $K$ equal to 5 times the largest cost is enough. That is wrong for the $F$ of the proof. The failure at the edge to $\mathcal H$ is now reported, with a new check |
| Section 6.2 | Condition (6.3) was added. The text now says why Lemma 1 cannot be quoted, which actions cost at least 1, and why a negative $F$ in $\mathcal H$ does no harm. The mathematics is unchanged |
| Sections 0, 7, 10 | The finite cap and the excluded jumps are now named wherever Theorem LK and Corollary N are summarised |
| Corollary R1 | "In other settings $z_0$ is different" was false. The exact condition for $z_0=1/(K+2)$ replaces it |
| Section 1, Lemma M1 | Three conventions are now stated: weaker attacks may cost 0, when a counter may be named, and what covering means |
| Section 7 | A note says which remarks in `PROOFS.md` are out of date |

No statement had to be turned into a conjecture.

**Checked again while making the changes.** The agent that made them solved the counterexample to Proposition Z with the solver in `research/mechanism/`. Starts from above, below and the middle agree. It tested the corrected proposition in 60 random games with energy cap 7 and found a win probability of 0 at all 296 states covered. It also ran the new check in Section 9.4.
The new text itself has not been audited.
