# Proofs

This file proves four statements about charge/attack/counter games. There is no limit on consecutive counters here, except in Proposition 3′, which allows any. `COUNTER_LIMITS.md` proves the general law for any limits, of which Theorem 2 is the special case without one.

| Label | Statement | Status here |
|---|---|---|
| C1 | Free defence: win probability is the energy share, with error $L(2+\log s)/(2s)$ | Theorem 1, proved |
| C2 | Costly defence: win probability tends to $\mathrm{clip}(A/(A+B),0,1)$ | Theorem 2, proved with error $O(\log s/s)$ |
| C3 | Both counters at least as dear as the attacks they stop: the longer-lasting player wins for certain | Theorem 3, proved, unequal costs included |
| C5 | Finite cap, free defence: unique fixed point, every stage-optimal stationary strategy is optimal, play ends | Theorems 4 to 6, proved for free defence |
| C5 for costly defence | Uniqueness of the fixed point and certain termination | **False** in general: Proposition 8 |

"Proved" means that a complete argument is written below. The proof of Theorem 2 is new in this file. It
and the other proofs were then checked by two further AI reviewers working separately. They found no gap in Theorem 2, one loose sentence
in Proposition 3′ (now repaired) and the counterexample in Proposition 8. A third AI audit, given only this file, also found no gap in Theorem 2. This is not a substitute for a human expert, who should still read them. Section 9
lists what was checked by computer, and Section 10 what remains open.

---

## 1. The game

### 1.1 Rules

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

The **original rules** (free defence) are: $A_k$ costs $k$ for both players and every counter is free. Then $c_i=L$ and
$d_i=e_i=0$.

### 1.2 Payoffs and values

Winning pays 1, losing pays 0, and endless play pays a fixed number $\kappa\in[0,1]$. The project uses $\kappa=\tfrac12$.
Theorems 1 to 3 hold for every $\kappa$. Strategies may be random and may depend on the whole history. Let

$$\underline P(n,m)=\sup_\sigma\inf_\tau \mathbb E[\text{payoff}],\qquad
\overline P(n,m)=\inf_\tau\sup_\sigma \mathbb E[\text{payoff}],\qquad \underline P\le\overline P .$$

If the two agree, the common number $P$ is the value. Theorems 1 to 3 bound $\underline P$ from below and $\overline P$ from
above. They therefore do not presuppose that a value exists, and they hold with or without an energy cap. Section 8 says
what is known about existence. In Sections 6 and 7 we use $V=2P-1$ with $\kappa=\frac12$: a win pays $1$, a loss $-1$ and
endless play $0$.

### 1.3 The tool: sub-solutions

**Lemma 1.** Let $f$ map states to $[0,1]$, extended by $f=1$ at a win and $f=0$ at a loss of player 1. Let $\sigma$ be a
stationary strategy of player 1 such that

1. for every state $z$ and every legal action $b$ of player 2, the expected value of $f$ after one round of $(\sigma(z),b)$ is
   at least $f(z)$;
2. in every state with $f(z)>0$, $\sigma$ never charges and plays $T$ with probability at least $f(z)$.

Then from every state $z$, against every strategy of player 2, player 1 **wins** with probability at least $f(z)$.

*Proof.* Let $z_t$ be the state after $t$ rounds, frozen once the game ends. Given the history, player 2's current action
is independent of player 1's current randomisation, so (1) says that $f(z_t)$ is a submartingale. It is bounded, hence it
converges almost surely and in mean to some $f_\infty$ with $\mathbb E f_\infty\ge f(z)$.

Suppose that with positive probability the game never ends and $f_\infty>0$. On that event $f(z_t)>f_\infty/2>0$ from some
time on. From then on player 1 never charges, so his energy never rises, and in every round he plays $T$ with conditional
probability at least $f_\infty/2$. By the conditional Borel–Cantelli lemma he plays $T$ infinitely often. Each such round
costs him $c_1\ge1$. This is impossible with finite energy. Hence $f_\infty=0$ almost surely when play is endless.
Also $f_\infty=0$ after a loss and $1$ after a win. So $\Pr(\text{win})=\mathbb E f_\infty\ge f(z)$. $\square$

In states with $f(z)=0$ condition (1) is empty, and $\sigma$ may do anything legal, for instance Charge. A finite or infinite
cap plays no role.

**Lemma 2 (fixed points).** Let $U$ be any function with values in $[0,1]$ that solves the one-round equation
$U(z)=\mathrm{val}\,[\,\mathbb E\,U(\text{next state})\,]$ for all $z$, with $U=1$ at a win and $0$ at a loss. If $f,\sigma$ are as
in Lemma 1, then $U\ge f$ everywhere.

*Proof.* In each stage game let player 2 use an action mix that is optimal for $U$. Against it every action of player 1 yields at most
$U(z)$, so $U(z_t)$ is a bounded supermartingale when player 1 uses $\sigma$, while $f(z_t)$ is a submartingale. Let
$U_\infty,f_\infty$ be the limits. They coincide when the game ends, and $f_\infty=0\le U_\infty$ when it does not. Hence
$f(z)\le\mathbb E f_\infty\le\mathbb E U_\infty\le U(z)$. $\square$

Lemma 2 matters for computation. A solver that converges to *some* fixed point in $[0,1]$ returns numbers that obey the bounds
of Theorems 1 to 3. This is needed, because with costly counters the equation can have many solutions (Proposition 8).

---

## 2. Certain wins (C3)

**Theorem 3.** (a) If $e_2\ge1$ and $\lfloor n/c_1\rfloor>\lfloor m/e_2\rfloor$, player 1 wins with probability 1 by always
playing $T$.
(b) In particular, if $d_1\ge c_1$ and $d_2\ge c_2$, player 1 wins for certain when $\lfloor n/c_1\rfloor>\lfloor m/c_2\rfloor$, and
player 2 wins for certain when $\lfloor n/c_1\rfloor<\lfloor m/c_2\rfloor$.

*Proof.* (a) Player 1 can pay for $T$ in each of the first $\lfloor n/c_1\rfloor$ rounds. Against $T$, player 2 loses at once
unless he plays $T$, at cost $c_2$, or $D_T$, at cost $d_2$. So every round he survives costs him at least $e_2$. As he only pays and
never charges in those rounds, he survives at most $\lfloor m/e_2\rfloor$ of them, which is fewer than player 1 can play.
(b) If $d_2\ge c_2$ then $e_2=c_2$, and (a) is the first claim. The second is (a) with the players exchanged, using
$e_1=c_1$. $\square$

We write $\mathcal W_1$ for the set of states in (a), with $\mathcal W_1=\varnothing$ if $e_2=0$. If the state is in
$\mathcal W_1$, player 1 plays $T$ and the game does not end, then the new state is again in $\mathcal W_1$. Indeed,
$\lfloor n/c_1\rfloor$ falls by exactly 1 and $\lfloor m/e_2\rfloor$ by at least 1.

**What happens when the floors are equal.** Theorem 3(b) says nothing then, and nothing uniform can be said: the leftover
energy decides. Take $c_1=2$, $c_2=3$, weak attacks of cost 1 and counters of cost 3. All of $(1,0)$, $(0,1)$ and $(1,1)$ have both
floors equal to 0. Their values are 1 (the weak attack wins at once), 0 (its mirror image) and $\kappa$ (Proposition 8). If the two players have the same costs, the tie can be resolved.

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

*Added later.* The first version had no limits and asked that every counter of both players cost at least $c$. An AI referee checked the
extension to limits. The weaker condition on the costs came after that and has been checked by computer only (Section 9).

---

## 3. Free defence (C1)

**Theorem 1.** Under the original rules with $L\ge2$, with any energy cap or none, for all states with $s=n+m\ge1$,

$$\Bigl|\,P-\frac{n}{n+m}\Bigr|\le\frac{L(2+\log s)}{2s},\qquad\text{equivalently}\qquad
\Bigl|\,V-\frac{n-m}{n+m}\Bigr|\le\frac{L(2+\log s)}{s},$$

where $P$ may be read as $\underline P$ or as $\overline P$. Moreover each player has an explicit stationary strategy that wins with at least
his energy share minus $L(2+\log s)/(2s)$, against every strategy of the opponent.

*Proof.* Put $\varphi(s)=\frac L2(2+\log s)$ and

$$\hat g(n,m)=\frac{n-\varphi(s)}{s},\qquad f=\max(\hat g,0),\qquad f(0,0)=0 .$$

Then $\hat g=1-(m+\varphi)/s<1$. We verify the hypotheses of Lemma 1. Let $g=f(n,m)>0$. Then $n>\varphi(s)\ge L$, so all attacks are
affordable for player 1, and $s>L$.

**Strategy.** If $m\ge L$: play $A_L$ with probability $g$, $A_1$ with probability $\varepsilon=gL/(s-L)$, and $D_L$ otherwise. If $m<L$: play $A_L$ with probability $g$ and
$A_1$ otherwise.

This is legal. For $m\ge L$ we have $gs=n-\varphi\le s-2L$ and $1-g\ge(m+L)/s\ge 2L/s$. Hence
$\varepsilon\le L(s-2L)/(s(s-L))\le L/s\le 1-g$. Condition (2) of Lemma 1 holds by construction. It remains to check (1).

**Player 2 plays anything except $A_L$ and $D_L$.** Then $A_L$ wins at once, so the expectation is at least $g$.

**Player 2 plays $D_L$, and $m\ge L$.** The three actions of player 1 lead to $(n-L,m)$, to a win, and to $(n,m)$. Put
$\delta_1=\varphi(s)-\varphi(s-L)>0$. Since $n=gs+\varphi(s)$,

$$\hat g(n-L,m)=\frac{gs-L+\delta_1}{s-L}=g-\frac{L(1-g)-\delta_1}{s-L}\ge g-\frac{L(1-g)}{s-L}.$$

The expectation of $f$ minus $g$ is therefore at least $-g\frac{L(1-g)}{s-L}+\varepsilon(1-g)=0$.

**Player 2 plays $D_L$, and $m<L$.** The expectation is at least $g\,\hat g(n-L,m)+(1-g)$. By the same formula this is at least $g$ as soon as
$1-g\ge gL/(s-L)$, that is, $(m+\varphi)(s-L)\ge L(n-\varphi)$. This is true because $\varphi\ge L$ and $s-L\ge n-\varphi$.

**Player 2 plays $A_L$.** Then $m\ge L$, and $s>2L$. The three actions of player 1 lead to $(n-L,m-L)$, to a loss, and to
$(n,m-L)$. With $\delta_2=\varphi(s)-\varphi(s-2L)$,

$$\hat g(n-L,m-L)=g+\frac{2gL-L+\delta_2}{s-2L},\qquad \hat g(n,m-L)=g+\frac{gL+\delta_1}{s-L}.$$

The expectation of $f$ minus $g$ is at least
$$g\,\frac{2gL-L+\delta_2}{s-2L}-\varepsilon g+(1-g-\varepsilon)\frac{gL+\delta_1}{s-L}.$$
Insert $\varepsilon=gL/(s-L)$ and multiply by $(s-L)(s-2L)>0$. The terms without $\delta_1$, $\delta_2$ or a second factor $\varepsilon$ combine to
$-gL^2(1-2g)$, and we get

$$Q=-gL^2(1-2g)+g\,\delta_2(s-L)+(1-g)\delta_1(s-2L)-gL(gL+\delta_1)\frac{s-2L}{s-L}.$$

Now $\log\frac{1+u}{1-u}\ge2u$ with $u=\frac{L}{s-L}$ gives $\delta_2=\frac L2\log\frac{s}{s-2L}\ge\frac{L^2}{s-L}$. So
$g\,\delta_2(s-L)\ge gL^2$. The last term of $Q$ is at least $-g^2L^2-\varepsilon\,\delta_1(s-2L)$. Therefore

$$Q\ge 2g^2L^2-g^2L^2+(1-g-\varepsilon)\,\delta_1(s-2L)\ge0 .$$

So Lemma 1 applies: player 1 wins with probability at least $f\ge \frac ns-\frac{L(2+\log s)}{2s}$, and $\underline P$ has this lower bound.
Exchanging the players, player 2 wins with probability at least $\frac ms-\frac{L(2+\log s)}{2s}$. Hence
$\overline P\le\frac ns+\frac{L(2+\log s)}{2s}$. $\square$

**One attack level.** For $L=1$ the statement fails. A player who always plays $D_1$ (or Charge when the opponent cannot attack) never
loses, so either side can force endless play.

---

## 4. The general law (C2): statement

Put
$$A=c_2n-e_1m,\qquad B=c_1m-e_2n,\qquad \alpha=c_2-e_2\ge0,\qquad \beta=c_1-e_1\ge0,\qquad q=A+B=\alpha n+\beta m .$$

Assume **not both** $d_1\ge c_1$ and $d_2\ge c_2$, that is, $\alpha+\beta\ge1$. For $s\ge1$ define the law

$$\Lambda(n,m)=\begin{cases}0&A\le0\\ 1&B\le0\\ A/(A+B)&A>0,\ B>0.\end{cases}$$

This is well defined. If $A\le0$ and $B\le0$ with $n,m>0$, then $c_1c_2\le e_1e_2$, contrary to $\alpha+\beta\ge1$. If $n=0$ or $m=0$ and
$s\ge1$, one of $A,B$ is positive. When $q>0$, $\Lambda$ equals $\mathrm{clip}(A/(A+B),0,1)$. Exchanging the players exchanges $A$
with $B$ and turns $\Lambda$ into $1-\Lambda$. Let $C=\max(c_1,c_2,d_1,d_2,a_1,a_2)$.

**Theorem 2.** Let $L\ge2$, let $c_i\ge1$ and $d_i\ge0$ be integers with $\alpha+\beta\ge1$, and let there be any energy cap or none. For every state with $s=n+m\ge1$,

$$\Lambda(n,m)-E(s)\ \le\ \underline P(n,m)\ \le\ \overline P(n,m)\ \le\ \Lambda(n,m)+E(s),\qquad E(s)=\frac{64\,C^5(1+3C\log s)}{s}.$$

More precisely:

1. player 1 has an explicit stationary strategy that **wins** with probability at least $\Lambda(n,m)-E(s)$ against every strategy, and
   player 2 has one that wins with probability at least $1-\Lambda(n,m)-E(s)$;
2. if $e_2\ge1$ and $\lfloor n/c_1\rfloor>\lfloor m/e_2\rfloor$ then $\underline P=\overline P=1$ exactly; if $e_1\ge1$ and $\lfloor m/c_2\rfloor>\lfloor n/e_1\rfloor$
   then $\underline P=\overline P=0$ exactly;
3. every $[0,1]$-valued solution $U$ of the one-round equation of Lemma 2, for any cap or none, satisfies $|U-\Lambda|\le E(s)$.

So the win probability converges to $\Lambda$, uniformly in the direction $n:m$, at rate $O(\log s/s)$. The result does not
depend on the worth $\kappa\in[0,1]$ of endless play. If both players use the strategies in (1), play is endless with
probability at most $2E(s)$.

**Where the law comes from.** Suppose player 1 plays $T$ with probability $g$ and otherwise holds (counters, or attacks if that is
cheaper). His mean spending per round is $\lambda_1=c_1g+e_1(1-g)$. Player 2 attacks with probability $1-g$ and spends on average
$\lambda_2=c_2(1-g)+e_2g$. The law is the solution of $n/m=\lambda_1/\lambda_2$: along equilibrium play both stocks shrink in proportion, and
the win probability stays constant. This is motivation only. The proof does not use it.

---

## 5. Proof of Theorem 2

Part 2 is Theorem 3(a). For part 1 it suffices to treat player 1, since the other half follows by exchanging the players. We build $f$ and
$\sigma$ for Lemma 1. Two devices remove the difficulties at the ends of the law. Where the law is clipped to 1, player 1 wins with certainty
by Theorem 3, so no smoothing is needed at that corner. The error is put into $A$ as a slowly growing penalty.

### 5.1 The function and the strategy

Let
$$K=48\,C^5,\qquad b=16\,C^4,\qquad \psi(s)=K\log s+b\quad(s\ge1),\qquad \hat g(n,m)=\frac{A-\psi(s)}{q}\ \ (q>0).$$

Let $\mathcal G$ be the set of states outside $\mathcal W_1$ with $s\ge1$ and $A>\psi(s)$. Define $f=1$ on $\mathcal W_1$, $f=\hat g$ on $\mathcal G$, and
$f=0$ elsewhere.

**Facts about $\mathcal G$.** Let $(n,m)\in\mathcal G$.

* **(F1) Stocks are large.** $Cn\ge A>b$, so $n>16C^3$ and $s>16C^3$. In particular $n\ge c_1$ and $n\ge a_1$, and $n\ge d_1$ if $d_1<c_1$.
* **(F2) $q\ge s/(4C)>4C^2$.** If $\alpha,\beta\ge1$ then $q\ge s$. If $\beta=0$ then $e_1=c_1$ and $\alpha\ge1$, and $A>0$ gives $c_2n>c_1m$. So
  $n>\frac{c_1}{c_1+c_2}s\ge\frac{s}{1+C}\ge\frac{s}{2C}$ and $q=\alpha n\ge s/(2C)$. If $\alpha=0$ then $e_2=c_2\ge1$ and $\beta\ge1$. Being outside
  $\mathcal W_1$ gives $\frac n{c_1}<\frac m{c_2}+1$, hence $m>\frac{c_2}{c_1+c_2}(s-c_1)\ge\frac{1}{1+C}\cdot\frac s2\ge\frac s{4C}$. So
  $q=\beta m\ge s/(4C)$.
* **(F3) $B\ge-C^2$.** If $e_2\ge1$, being outside $\mathcal W_1$ gives $\frac n{c_1}<\frac m{e_2}+1$, so $B>-c_1e_2$. If $e_2=0$, then $B=c_1m\ge0$.
* **(F4) $0<\hat g<1$**, because $1-\hat g=(B+\psi)/q$ and $\psi\ge16C^4>C^2$.
* **(F5) If $m<c_2$, then $e_2=0$.** Otherwise $n<c_1(1+m/e_2)\le C(1+C)\le2C^2$ by (F3), which contradicts (F1).

In particular $f$ takes values in $[0,1]$. Write $g=f(n,m)$ and
$$\lambda_1=c_1g+e_1(1-g)=e_1+\beta g,\qquad \lambda_2=c_2(1-g)+e_2g=c_2-\alpha g .$$
Both lie in $[0,C]$.

**The strategy $\sigma$.** On $\mathcal W_1$ play $T$. Outside $\mathcal W_1\cup\mathcal G$ charge. On $\mathcal G$:

* if $m\ge c_2$: play $T$ with probability $g$, the weak attack $w_1$ with probability $\varepsilon=\alpha\lambda_1/q$, and **hold** with the remaining probability $1-g-\varepsilon$.
  To hold means to play $D_T$ if $d_1<c_1$, and to play $T$ if $d_1\ge c_1$. Either way holding costs $e_1$;
* if $m<c_2$: play $T$ with probability $g$ and $w_1$ with probability $1-g$.

*Legality.* By (F1) player 1 can pay for each action. $D_T$ is used only when $m\ge c_2$, that is, when player 2 can afford $T$. The
probabilities are valid: by (F3), $\alpha\lambda_1\le C^2\le B+\psi$, which is $\varepsilon\le1-g$. Also $\varepsilon\le C^2/q\le\frac14$ by (F2). The
weight $\varepsilon$ is never negative, and it is zero when $\alpha=0$ (that is, $d_2\ge c_2$).

Condition (2) of Lemma 1 holds. On $\mathcal W_1$ player 1 plays $T$ with probability 1, on $\mathcal G$ with probability at least $g$, and he charges in neither.

### 5.2 Condition (1): the easy cases

*States with $f=0$.* Nothing to prove.

*States in $\mathcal W_1$.* Player 1 plays $T$. By the remark after Theorem 3 he wins or stays in $\mathcal W_1$, so the expectation is 1.

*States in $\mathcal G$, player 2 plays anything other than $T$ or $D_T$* (Charge, a weaker attack, or a counter to a weaker attack). Then $T$ wins at once, so the
expectation is at least $g$. Nothing about these actions enters, neither their cost nor the size of a charge.

There remain the columns $T$ and $D_T$ on $\mathcal G$.

### 5.3 How $\hat g$ changes in one round

Suppose that in a round starting in $\mathcal G$ player 1 pays $x\in\{c_1,e_1\}$ and player 2 pays $y\in\{c_2,d_2\}$, both affordably, and the game goes
on. Put $s'=s-x-y$, $\varsigma=\alpha x+\beta y$ and $q'=q-\varsigma$, the value of $q$ at the new state. By (F1) and (F2), $s'\ge16C^3-2C\ge1$ and
$\varsigma\le2C^2\le q/2$, so $q'\ge q/2>0$.

**Exact formula.** From $A-\psi(s)=gq$ the new numerator is $gq-c_2x+e_1y+\psi(s)-\psi(s')$, and $gq=gq'+g\varsigma$. Hence

$$\hat g(n-x,m-y)=g-\Delta_{x,y}+\gamma_{x,y},\qquad \Delta_{x,y}=\frac{x\lambda_2-y\lambda_1}{q'},\qquad \gamma_{x,y}=\frac{K\log(s/s')}{q'} .\tag{5.1}$$

Here we used $c_2x-e_1y-g(\alpha x+\beta y)=x(c_2-\alpha g)-y(e_1+\beta g)$.

**$f\ge\hat g$ at the new state.** Outside $\mathcal W_1$, $f=\max(\hat g,0)$ there, since $q'>0$. Inside $\mathcal W_1$, $f=1$, so we need $\hat g\le1$. The new value of $B$ is
$B-c_1y+e_2x\ge-2C^2$, and $\psi(s')\ge16C^4$. So $1-\hat g=(B'+\psi(s'))/q'>0$.

**Estimates.** Since $|x\lambda_2-y\lambda_1|\le C^2$ and $\frac1{q'}=\frac1q+\frac{\varsigma}{qq'}$,

$$\Delta_{x,y}=\frac{x\lambda_2-y\lambda_1}{q}+\rho_{x,y},\qquad|\rho_{x,y}|\le\frac{C^2\cdot2C^2}{q\cdot q/2}=\frac{4C^4}{q^2},\qquad
|\Delta_{x,y}|\le\frac{2C^2}{q}.\tag{5.2}$$

Since $\log\frac{s}{s-k}\ge\frac ks$ and $q'\le q$,
$$\gamma_{x,y}\ge\frac{K(x+y)}{s\,q}.\tag{5.3}$$

### 5.4 Player 2 plays the top attack ($m\ge c_2$)

$T$ against $T$ leads to $(n-c_1,m-c_2)$, the weak attack loses, and holding leads to $(n-e_1,m-c_2)$. By (5.1) the expectation of $f$ minus $g$ is at least

$$R_T=g\,\gamma_{c_1,c_2}+(1-g-\varepsilon)\gamma_{e_1,c_2}-\bigl[g\Delta_{c_1,c_2}+(1-g)\Delta_{e_1,c_2}\bigr]+\varepsilon\Delta_{e_1,c_2}-\varepsilon g .$$

The first-order part of the bracket is
$$\frac{(gc_1+(1-g)e_1)\lambda_2-c_2\lambda_1}{q}=\frac{\lambda_1(\lambda_2-c_2)}{q}=-\frac{\alpha\lambda_1g}{q}=-\varepsilon g,$$
which cancels the last term exactly. By (5.2) and $\varepsilon\le C^2/q$, what remains is at least $-\frac{4C^4}{q^2}-\frac{2C^4}{q^2}$. By (5.3), with
$x+y\ge c_2\ge1$ and $\varepsilon\le\frac12$, the two $\gamma$ terms are together at least $(1-\varepsilon)\frac{K}{sq}\ge\frac{K}{2sq}$. Thus

$$R_T\ge\frac{K}{2sq}-\frac{6C^4}{q^2}\ge0,\qquad\text{because }K=48C^5\ge12C^4\cdot\frac sq\ \text{ by (F2)}.\tag{5.4}$$

### 5.5 Player 2 plays the counter to the top attack ($m\ge c_2$, $m\ge d_2$)

$T$ against $D_T$ leads to $(n-c_1,m-d_2)$, the weak attack wins, and holding leads to $(n-e_1,m-d_2)$. The expectation of $f$ minus $g$ is at least

$$R_D=g\,\gamma_{c_1,d_2}+(1-g-\varepsilon)\gamma_{e_1,d_2}-\bigl[g\Delta_{c_1,d_2}+(1-g)\Delta_{e_1,d_2}\bigr]+\varepsilon\Delta_{e_1,d_2}+\varepsilon(1-g).$$

The first-order part of the bracket is $\lambda_1(\lambda_2-d_2)/q$, and it is at most $\varepsilon(1-g)$:

* if $d_2\le c_2$, then $e_2=d_2$ and $\lambda_2-d_2=\alpha(1-g)$, so there is equality;
* if $d_2>c_2$, then $\alpha=0$, $\varepsilon=0$, $\lambda_2=c_2<d_2$, and the first-order part is not positive.

So $R_D$ is at least the two $\gamma$ terms minus $g|\rho_{c_1,d_2}|+(1-g)|\rho_{e_1,d_2}|+\varepsilon|\Delta_{e_1,d_2}|$.

* If $e_1+d_2\ge1$, every pair $(x,y)$ has $x+y\ge1$, and $R_D\ge\frac{K}{2sq}-\frac{6C^4}{q^2}\ge0$ as in (5.4).
* If $e_1=d_2=0$, holding changes nothing, so $\Delta_{e_1,d_2}=\rho_{e_1,d_2}=\gamma_{e_1,d_2}=0$. Then
  $R_D\ge g\bigl(\frac{Kc_1}{sq}-\frac{4C^4}{q^2}\bigr)\ge0$.

### 5.6 Small stock of the opponent ($m<c_2$)

By (F5), $e_2=0$. Hence $d_2=0$, $\alpha=c_2$ and $\lambda_2=c_2(1-g)$. Player 2 cannot play $T$. If he plays $D_T$, then $T$ leads to $(n-c_1,m)$ and the weak attack wins.
By (5.1), dropping $\gamma_{c_1,0}\ge0$, the expectation of $f$ is at least $g(g-\Delta_{c_1,0})+(1-g)$ with $\Delta_{c_1,0}=c_1c_2(1-g)/q'$. This is at least $g$ if and only if
$(1-g)^2\ge g\,c_1c_2(1-g)/q'$, and it is enough that $1-g\ge c_1c_2/q'$. Now $c_1c_2/q'\le2C^2/q$, while $1-g=(B+\psi)/q\ge16C^4/q$. So the
column holds.

A small stock $n$ of player 1 needs no separate treatment: by (F1) such states have $f=0$ or lie in $\mathcal W_1$.

### 5.7 Conclusion

Lemma 1 applies, and player 1 wins with probability at least $f(n,m)$. It remains to compare $f$ with $\Lambda-E(s)$.

* If $s\le16C^3$, then $E(s)\ge64C^5/s\ge4C^2>1$ and nothing is claimed. Let $s>16C^3$.
* If $A\le0$, then $\Lambda=0$. On $\mathcal W_1$, $f=1$.
* Otherwise the state is outside $\mathcal W_1$ and $A>0$. The proof of (F2) used only these two facts and $s\ge2c_1$, so $q\ge s/(4C)$. Since $A>0$ and $q>0$,
  $\Lambda=\min(1,A/q)\le A/q$. Therefore $f\ge\frac{A-\psi(s)}q\ge\Lambda-\frac{\psi(s)}{q}$, and
  $$\frac{\psi(s)}q\le\frac{4C(48C^5\log s+16C^4)}{s}=E(s).$$

This proves the claim for player 1. Exchanging the players gives the claim for player 2: he wins with probability at least $1-\Lambda-E(s)$, so
$\overline P\le\Lambda+E(s)$, whatever $\kappa\in[0,1]$ is. Part 3 is Lemma 2 applied to both players (for player 2, to $1-U$). If both use their strategies, the
probabilities of the two wins add up to at least $1-2E(s)$. $\square$

### 5.8 Remarks

**Which rules matter.** The proof uses only the following. Each player has a top attack that beats every action except itself and its counter. The counter to the top
attack does not stop some other attack. Costs are constant integers with $c_i\ge1$. Hence the number of further levels, the costs of weaker attacks and of
their counters, the size of a charge and the caps affect neither the limit nor the order of the error (the cost $a_i$ enters only through $C$). Player 1's bound needs a weak
attack of player 1, and player 2's bound one of player 2.

**The role of the weak attack.** It is used once, in the column $D_T$: it gives the gain $\varepsilon(1-g)$ that pays for the energy lost on attacks that are
countered. Without it the argument breaks there. With free defence and a single level the law is false (end of Section 3). For a single level and $d>0$ the failure is
proved in `MECHANISM.md`, Section 7 (Theorem LK and Corollary N), under the assumptions stated there.

**Constants.** $K$ and $b$ are not optimised and make $E(s)$ useless at the stocks reached by the solvers. For ten cost settings a computer check
over all states with $s\le1500$ found that $\psi(s)=K(2+\log s)$ already works with some $K$ between $0.1\,C^2$ and $C^2$ (Section 9). The order $\log s/s$ is what the proof
gives. We do not prove that it is best possible.

**Consistency.** For free defence, $A/(A+B)=n/(n+m)$. For equal costs $c>d$ and share $z=n/s$, $A/(A+B)=\frac{(c+d)z-d}{c-d}$. When $\alpha$ and $\beta$ are both small compared with the costs, the
interval of shares on which $0<\Lambda<1$ is a short one around the point $n/c_1=m/c_2$, in agreement with Theorem 3(b).

---

## 6. Finite cap, free defence (C5): the fixed point

From here on we use the original rules, $V$-units and $\kappa=\frac12$ (win $1$, loss $-1$, endless play $0$). The cap $S$ satisfies $2\le S\le\infty$, and $S<\infty$ unless we say
otherwise. A charge at the cap leaves the energy at $S$. Levels above $S$ can never be played, so we may assume $2\le L\le S$. For a function $U$ on states
let $G_U(s,o)$ be the stage matrix at state $(s,o)$, where $s$ now denotes player 1's own energy and $o$ his opponent's. Its entries are $\pm1$ when the round ends the game, and $U(\text{next state})$ otherwise. Let
$MU(s,o)=\mathrm{val}\,G_U(s,o)$. The mirror map $U\mapsto U^*$, $U^*(s,o)=-U(o,s)$, commutes with $M$.
"Monotone" means weakly increasing in $s$ and weakly decreasing in $o$.

**Lemma 3.** If $U$ is monotone with values in $[-1,1]$, so is $MU$. More precisely, if $x$ is optimal for player 1 in $G_U(s,o)$ and $s<S$, then $x$
is legal at $(s+1,o)$ and yields at least $MU(s,o)$ against **every** column of $G_U(s+1,o)$, including the new column $D_{s+1}$ when $s+1\le L$.

*Proof.* Player 1's counters depend only on $o$, and his attacks remain affordable, so $x$ is legal. Player 2's columns at $(s+1,o)$ are those at $(s,o)$ and, if
$s+1\le L$, also $D_{s+1}$. In an old column each entry either ends the game in the same way in both matrices, or leads to a state in which player 1 has at least as much energy and player 2 the same. So
the payoff of $x$ does not fall.

*New column, $s\ge1$.* Compare $D_{s+1}$ at $(s+1,o)$ with $D_1$ at $(s,o)$. Rows used by $x$: an attack $A_a$ with $a\le s$ wins against $D_{s+1}$, and
$1$ is at least the entry against $D_1$. Charge gives $U(\min(s+2,S),o)\ge U(s+1,o)$. A counter gives $U(s+1,o)\ge U(s,o)$. So $D_{s+1}$ pays player 1 at least what $D_1$ paid.

*New column, $s=0$.* Compare $D_1$ at $(1,o)$ with Charge at $(0,o)$. Player 1 has no attack in $x$. Charge gives $U(2,o)\ge U(1,\min(o+1,S))$, and a counter gives
$U(1,o)\ge U(0,\min(o+1,S))$.

Monotonicity in $o$ follows by the mirror map. $\square$

**Lemma 4.** If $U=MU$ has values in $[-1,1]$, then $-1<U<1$ everywhere. This also holds for $S=\infty$.

*Proof.* Suppose $U(s,o)=-1$. Against the uniform mix of player 1 some column $b$ pays $-1$, so **every** row pays $-1$ against $b$.

* $b=A_k$: the legal row $D_k$ leads to $(s,o-k)$, so $U(s,o-k)=-1$.
* $b$ = Charge: impossible if $s\ge1$, since $A_1$ wins. If $s=0$, the row Charge gives $U(1,\min(o+1,S))=-1$.
* $b=D_k$, which needs $s\ge1$: impossible if $s\ge2$, since player 1 has a second attack level, which wins. If $s=1$, the row Charge gives $U(2,o)=-1$.

Follow these implications. While $s$ is unchanged, $o$ falls strictly, and at $o=0$ there is no attack column. So the chain passes from $s=0$ to $s=1$ and
from $s=1$ to $s=2$. At $s=2$ only $b=A_k$ is possible, $o$ falls to 0, and then no column is left. Contradiction. The mirror map excludes $+1$. $\square$

**Lemma 5.** Every monotone solution $U=MU$ in $[-1,1]$ is strictly monotone: $U(s+1,o)>U(s,o)$ for $s<S$ and $U(s,o+1)<U(s,o)$ for $o<S$. This also holds for $S=\infty$.

*Proof.* By the mirror map only the first claim is needed. Let $\mathcal E$ be the set of states with $s<S$ and $U(s+1,o)=U(s,o)$, and suppose $\mathcal E\neq\varnothing$.

*What equality implies.* Let $(s,o)\in\mathcal E$ with common value $c$. Then $|c|<1$ by Lemma 4. Let $x$ be optimal for player 1 at $(s,o)$, $y$ optimal for player 2 at $(s+1,o)$,
$G=G_U(s,o)$ and $G'=G_U(s+1,o)$. By Lemma 3 every column of $G'$, including $D_{s+1}$, pays at least $c$ against $x$, while $xG'y\le c$. Hence $xG'y=c$, and:

* (E1) every column in $\operatorname{supp}y$ pays exactly $c$ against $x$. If the column also exists in $G$, then $c\le xG\le xG'=c$ in that column. As $G\le G'$ entry by entry, the entries of $G$ and $G'$
  agree on every row of $\operatorname{supp}x$;
* (E2) every row in $\operatorname{supp}x$ earns exactly $c$ against $y$ in $G'$.

*No state $(0,o)$ is in $\mathcal E$.* Otherwise take $o$ minimal. Suppose $A_k\in\operatorname{supp}y$. In $G$ this column pays at least $c>-1$ against $x$. Player 1 has no attack at energy 0, so
$D_k\in\operatorname{supp}x$. By (E1), $U(1,o-k)=U(0,o-k)$, against the choice of $o$. So $y$ uses only Charge and $D_1$. Player 1's reply $A_1$ at $(1,o)$ earns
$y(\text{Charge})+y(D_1)U(0,o)\le c$, so $y(\text{Charge})=0$ and $y=D_1$. The reply Charge then earns $U(2,o)\le c$, so $U(2,o)=U(1,o)=U(0,o)=c$.

Now let $y''$ be optimal for player 2 at $(2,o)$. Applying Lemma 3 twice, or by direct comparison, $x$ yields at least $c$ against every column at $(2,o)$. (Old columns do not fall. Against $D_1$ or $D_2$, Charge
gives $U(\min(3,S),o)\ge c$ and a counter gives $U(2,o)=c$.) So again every column of $\operatorname{supp}y''$ pays exactly $c$. If $A_k\in\operatorname{supp}y''$, the entries for the row $D_k\in\operatorname{supp}x$
agree at energies 0 and 2, so $U(2,o-k)=U(0,o-k)$. By monotonicity $(0,o-k)\in\mathcal E$, against the choice of $o$. So $y''$ uses only Charge, $D_1$ and $D_2$. The reply $A_1$ wins unless
$D_1$ is played, and then it leads to $U(1,o)=c$. As it earns at most $c<1$, $y''(D_1)=1$. The reply $A_2$ wins unless $D_2$ is played, and then it leads to $U(0,o)=c$. So $y''(D_2)=1$.
Contradiction.

*No state with $s\ge1$ is in $\mathcal E$.* Otherwise take $(s,o)\in\mathcal E$ with $s+o$ minimal. All states of $\mathcal E$ have $s\ge1$.

Suppose $y$ has no attack of level at least 2. The reply $A_1$ at $(s+1,o)$ leads to $U(s,o-1)\ge c$ against $A_1$, to $U(s,o)=c$ against $D_1$, and wins against everything else. As it earns at most
$c<1$, $y$ uses only $A_1$ and $D_1$. Then the reply $A_2$, affordable since $s+1\ge2$, wins for certain, against $c<1$.

So let $k\ge2$ be the largest attack level in $\operatorname{supp}y$. In $G$ the column $A_k$ pays at least $c>-1$ against $x$, so $\operatorname{supp}x$ contains $D_k$, $A_k$ or some $A_j$ with $j>k$.

* $D_k$: by (E1) $U(s+1,o-k)=U(s,o-k)$, so $(s,o-k)\in\mathcal E$, against minimality.
* $A_k$: by (E1) $U(s+1-k,o-k)=U(s-k,o-k)$, so $(s-k,o-k)\in\mathcal E$, against minimality.
* $A_j$, $j>k$: by (E2) this row earns $c<1$ against $y$, so $y$ contains an action to which $A_j$ does not win. No attack in $y$ has level $\ge j$, so this is $D_j$. As $j\le s$,
  the column $D_j$ exists in $G$, and by (E1) $U(s+1-j,o)=U(s-j,o)$. So $(s-j,o)\in\mathcal E$, against minimality. $\square$

**Theorem 4 (uniqueness).** For $2\le S<\infty$ and $L\ge2$ the operator $M$ has exactly one fixed point $V$ with values in $[-1,1]$. Value iteration from any start in $[-1,1]$ converges to $V$. Moreover
$V(o,s)=-V(s,o)$.

*Proof.* $M$ is order-preserving and continuous. Iterating from the constants $\pm1$ gives monotone sequences with limits $U_+\ge U_-$, the greatest and the least
fixed point in $[-1,1]$. Constants are monotone functions, so by Lemma 3 $U_\pm$ are monotone, and by Lemma 5 strictly monotone. Also $U_-=(U_+)^*$. Suppose
$\delta=\max(U_+-U_-)>0$, and let $X$ be the set where the maximum is attained. In each state let $x$ be optimal for player 1 with respect to $U_+$, and $y$ optimal for player 2
with respect to $U_-$. For $z\in X$,
$$U_+(z)\le \mathbb E_{x,y}[U_+(\text{next})],\qquad U_-(z)\ge\mathbb E_{x,y}[U_-(\text{next})],$$
where terminal results count $\pm1$ in both. Subtracting, $\delta\le\mathbb E[(U_+-U_-)(\text{next});\ \text{no end}]\le\delta$. So all inequalities are equalities: from $X$, play under $(x,y)$ never
ends and never leaves $X$, and $U_+$, $U_-$ are harmonic. Let $K\subseteq X$ be a recurrent class. On $K$, $U_-$ is a constant $c$ and $U_+$ the constant $c+\delta$. We
show that $K$ cannot exist. Take $(s,o)\in K$.

*Step 1: no attack is played in $K$.* If $A_a\in\operatorname{supp}x$, then $\operatorname{supp}y\subseteq\{A_a,D_a\}$ as play does not end. $D_a\in\operatorname{supp}y$ would lead to
$(s-a,o)\in K$, where $U_-$ is strictly smaller. So $y=A_a$. As $y$ is optimal for $U_-$, the reply $D_a$ gives $U_-(s,o-a)\le c$, against strict monotonicity. The case $A_b\in\operatorname{supp}y$
is the mirror image, with $U_+$ in place of $U_-$.

*Step 2: nobody charges below the cap in $K$.* Let Charge $\in\operatorname{supp}x$ and $s<S$. By Step 1 $y$ has no attack. A counter in $\operatorname{supp}y$ would lead to $(s+1,o)\in K$, where $U_-$
is strictly larger. So $y$ is Charge. If $s\ge1$, the reply $A_1$ would win, giving $1\le c$, against Lemma 4. So $s=0$. If $o=S$, the next state is $(1,S)$, where $U_-$ is strictly
larger. If $o<S$, player 2 charges below his cap, and by the mirror argument player 1 plays only Charge and $o=0$. The state is then $(0,0)$ and the next one $(1,1)$. As no attack is
played in $K$, energies never fall, so $(0,0)$ is not recurrent. All cases are contradictory. The case of player 2 charging is the mirror image.

*Step 3.* So in $K$ both only counter, or charge at the cap, and the state stays put. If $s<S$, player 2 plays no attack, and he does not charge below his cap. The reply Charge of player 1 therefore leads to
$(s+1,o)$ for certain, and $U_-(s+1,o)>c$ contradicts the optimality of $y$. If $o<S$, the mirror argument applies. So the state is $(S,S)$. From $U_-=(U_+)^*$ we get
$c=-(c+\delta)$, so $c<0$. Choose $a\in\{1,2\}$ with $y(D_a)\le\frac12$. Against $y$, which has no attack, $A_a$ earns at least $\frac12+\frac12U_-(S-a,S)>0>c$ by Lemma 4. This is a contradiction.

Hence $U_+=U_-$. Every start in $[-1,1]$ is squeezed between the iterates from $-1$ and from $+1$. Antisymmetry follows from uniqueness. $\square$

For $L=1$ uniqueness fails: every constant in $[-1,1]$ is a fixed point.

---

## 7. Optimal strategies and termination (C5)

**Theorem 5.** Let $2\le S<\infty$ and $L\ge2$. The fixed point $V$ is the value of the undiscounted game, and **every** stationary strategy that is optimal in each stage game $G_V(s,o)$ is optimal in
the whole game, against all history-dependent strategies.

*Proof.* Let $\sigma$ be stage-optimal for player 1 and let player 2 play anything. $V(z_t)$, with terminal values $\pm1$, is a bounded submartingale, so
it converges almost surely and in mean. We show:

> (N) Almost surely, if play never ends, then $\lim V(z_t)\le0$.

Given (N), player 1's expected payoff is at least $\mathbb E\lim V(z_t)\ge V(z_0)$, since endless play pays 0. The mirror argument bounds what player 1 can get
against a stage-optimal player 2. So $V$ is the value.

*Proof of (N).* Suppose that with positive probability play is endless with $\lim V(z_t)>0$. There are finitely many states and actions, so on this event $V(z_t)$ is
eventually a constant $c>0$. Consider the pairs $(z,b)$, state and action of player 2, that occur infinitely often. Whenever $(z,b)$ occurs, player 1's action is drawn from $\sigma(z)$ independently of
the past and of $b$. So almost surely every action in $\operatorname{supp}\sigma(z)$ is drawn infinitely often together with $b$. It follows that there are a non-empty set $K$ of states with $V=c>0$ on
$K$, and for each $z\in K$ an action $b$ such that every $a\in\operatorname{supp}\sigma(z)$, played against $b$, continues the game into $K$. We exclude this, using strict monotonicity (Lemma 5). Let $z=(s,o)\in K$.

* $b=A_k$. Then $\operatorname{supp}\sigma\subseteq\{A_k,D_k\}$. $D_k$ would lead to $(s,o-k)$, where $V>c$. So $\sigma=A_k$, and the column $D_k$ pays only $V(s-k,o)<c$, against optimality.
* $b=D_k$. An attack other than $A_k$ ends the game, $A_k$ leads to a strictly smaller value, and Charge below the cap to a strictly larger one. So $\sigma$ uses only counters, and Charge if $s=S$. If $o<S$,
  the column Charge pays $V(s,o+1)<c$, against optimality. If $o=S$, then $V(s,S)\le V(S,S)=0$, against $c>0$.
* $b$ = Charge and $o=S$. Again $V(s,S)\le0$.
* $b$ = Charge and $o<S$. An attack would end the game. A counter, or Charge at $s=S$, leads to $(s,o+1)$, where $V<c$. So $\sigma$ is Charge and $s<S$. If $o\ge1$, the column $A_1$ pays $-1<c$, against
  optimality. So $o=0$, and $V(s+1,1)=c=V(s,0)$. If $s=0$, then $c=V(0,0)=0$, a contradiction. If $s\ge1$, let player 1 play $A_1$ with a small probability $\eta$ and Charge otherwise. Player 2's columns at $(s,0)$ are
  Charge, which now pays $(1-\eta)c+\eta>c$, and counters $D_d$, which pay at least $(1-\eta)V(s+1,0)+\eta V(s-1,0)$. Since $V(s+1,0)>c$, this exceeds $c$ for small $\eta$. So the stage value exceeds $c$, a
  contradiction. $\square$

*Converse.* A stationary strategy that is optimal from every state is stage-optimal. If player 2 plays $b$ once and then optimally, the payoff is at most the expectation of $V$ after that round, so this expectation is at least
$V(z)$ for every $b$.

**Theorem 6 (play ends).** Let $2\le S<\infty$ and $L\ge2$. If both players use optimal stationary strategies, the game ends with probability 1. So $P=(1+V)/2$ is player 1's probability of winning, not only a
payoff that counts a draw as one half.

*Proof.* Let $x,y$ be the two strategies. They are stage-optimal, so $V$ is harmonic along play. If play could be endless, the finite Markov chain would have a recurrent class $K$ of non-terminal states, with $V$ constant
on $K$. Steps 1 and 2 of the proof of Theorem 4 apply word for word with $U_+=U_-=V$ and $\delta=0$, since they use only the optimality of $x$ and $y$, strict monotonicity and Lemma 4. So does Step 3
up to the state $(S,S)$. There the constant is $V(S,S)=0$ by antisymmetry, and the last display of Step 3 shows that some $A_a$ earns more than 0 against $y$, a contradiction. $\square$

Theorem 6 concerns two *optimal* players. Against an arbitrary opponent an optimal strategy guarantees the payoff $V$, but play may be endless. The explicit strategies of Theorems 1 and 2 guarantee more,
namely a probability of winning.

### 7.1 Costly counters: uniqueness and termination fail

Theorems 4 and 6 do not extend to costly counters. This subsection uses the general game of Section 1, win probabilities in $[0,1]$ and any worth $\kappa\in[0,1]$ of endless play.

**Proposition 8.** Let every attack and every counter of both players cost at least 1, and let Charge give 1. Suppose that there is a level $j$ that costs exactly 1 for both players, while all higher levels cost at least 2
for both. Let the cap be at least 1, or let there be none. Then:

1. for every $c\in[0,1]$ the one-round equation of Lemma 2 has a $[0,1]$-valued solution $U$ with $U(0,0)=U(1,1)=c$;
2. the value at $(0,0)$ and at $(1,1)$ is $\kappa$, and there are optimal stationary strategies for these two starting states under which play never ends.

*Proof.* At $(0,0)$ both players can only charge, so $(0,0)$ leads to $(1,1)$. At $(1,1)$ no level above $j$ can be paid for. Let player 1 play $A_j$ there. He wins at once unless player 2 plays $A_j$ or $D_j$. In the case of $D_j$
this counter must cost exactly 1, since otherwise player 2 could not pay for it. In both cases both players pay 1 and the next state is $(0,0)$. The same holds with the players exchanged.

(1) Let $\mathcal F_c$ be the set of functions $U$ from states to $[0,1]$ with $U(0,0)=U(1,1)=c$, and let $M$ be the one-round operator. For $U\in\mathcal F_c$ we have $MU(0,0)=U(1,1)=c$. In the stage game at $(1,1)$ every entry
of the row $A_j$ is $1$ or $c$, and every entry of the column $A_j$ is $0$ or $c$. So $(A_j,A_j)$ is a saddle point and $MU(1,1)=c$, whatever $U$ is elsewhere. Hence $M$ maps $\mathcal F_c$ into itself. $M$ preserves order and $\mathcal F_c$ is a
complete lattice, so $M$ has a fixed point in $\mathcal F_c$ by the Knaster–Tarski theorem.

(2) Start at $(0,0)$ or $(1,1)$, and let player 1 play Charge at $(0,0)$ and $A_j$ at $(1,1)$. As long as the game lasts it stays in these two states. So it ends with a win of player 1 or never ends, and the payoff is at least
$\kappa$. The mirror strategy of player 2 holds it to at most $\kappa$. If both use these strategies, play never ends. $\square$

The simplest cases are two attack levels of costs $1<c_i$ with counters $d_1,d_2\ge1$, for instance $(c_1,d_1,c_2,d_2)=(3,1,3,1)$. Three consequences:

* **Theorem 2 is not affected.** Under its assumption (not both $d_i\ge c_i$) all these solutions lie within $E(s)$ of the law by Theorem 2(3), so any two of them differ by at most $2E(s)$. In solved examples the largest and the smallest solution differ by
  about $1.5/s$ to $6/s$ near the cap (Section 9). This is not much smaller than the distance to the law at the same stocks.
  If both $d_i\ge c_i$, Theorem 2 does not apply, and the solutions can differ by 1 at large stocks: for $(3,3,3,3)$ this was computed at states with $n+m$ close to the cap.
* **Solvers.** Value iteration from 0 and from 1 can converge to different solutions, and a small residual does not show that the value has been found. Under the hypotheses of Proposition 8 the solution
  sought has $U(0,0)=U(1,1)=\kappa$. With these two states set to $\frac12$, iteration from below and from above agreed in all examples of Section 9. That this condition always singles out one solution is not proved.
* **Win probability.** For costly counters $(1+V)/2$ is a payoff that counts a draw as one half. We may not call it a probability of winning, because optimal play can be endless. The explicit strategies of Theorem 2(1) do win,
  with the probabilities stated there.

---

## 8. Is there a value when energy is unbounded?

**Finite cap.** The game is a finite recursive game. For free defence Theorem 5 constructs the value. For general costs the existence of the value and of near-optimal stationary strategies is a classical result of Everett
(*Recursive games*, 1957). The value solves the one-round equation, but with costly counters it need not be the only solution (Proposition 8). By Theorem 2(3) this does not affect the law.

**No cap, any costs.** Theorems 1 and 2 bound the lower value $\underline P$ and the upper value $\overline P$ and show that they differ by $O(\log s/s)$ at most, without assuming that they agree. In fact they agree. The game has countably many states, finitely many actions
in each, and a payoff that is a bounded Borel function of the history. Existence of the value for such games follows from Martin's theorem on Blackwell games (*The determinacy of Blackwell games*, Journal of Symbolic Logic 63,
1998). Both citations in this section are from memory and must be checked against the sources before publication. No theorem in this file depends on them.

**No cap, free defence.** Here a direct proof is available.

**Theorem 7.** Let $L\ge2$ and let $V_S$ be the value with cap $S$. As $S\to\infty$, $V_S$ converges pointwise to a function $V_\infty$, which is the value of the game without a cap, and
$$\max_{0\le s,o\le S}|V_S(s,o)-V_\infty(s,o)|\le\frac{2L(2+\log S)}{S}\qquad(S\ge\max(L,2)).$$

*Proof.* Write $h(t)=L(2+\log t)/t$, which decreases for $t\ge1$. By diagonal extraction, $(V_S)$ has pointwise limit points. Each one is a monotone antisymmetric fixed point of the uncapped operator, with values
in $[-1,1]$, and satisfies $|U-\frac{s-o}{s+o}|\le h(s+o)$ by Theorem 1. By Lemmas 4 and 5 it is strictly monotone. Let $U_1,U_2$ be two limit points and suppose $\sup(U_1-U_2)>0$. Since $|U_1-U_2|\le2h(s+o)\to0$, the supremum is attained, on a finite set
$X$. The proof of Theorem 4 applies with $U_+=U_1$ and $U_-=U_2$. There is no cap, so in Step 3 the reply Charge always leads to a contradiction, and the relation $U_-=(U_+)^*$ is not needed. So $U_1\le U_2$, and by symmetry
$U_1=U_2=:V_\infty$. Hence $V_S\to V_\infty$.

*Rate.* Let $\delta=\max(V_S-V_\infty)>0$ over $0\le s,o\le S$, attained on $X$. If some state of $X$ has $s=S$ or $o=S$, both functions are within $h(S)$ of the same number there, so $\delta\le2h(S)$. Otherwise all states of $X$ have
$s,o<S$. There the capped and uncapped stage games have the same successors, all inside the square, and Steps 1 to 3 give a contradiction. The same holds for $V_\infty-V_S$.

*Value.* Given $N$, let player 1 play stage-optimally for $V_\infty$ until $s+o\ge N$ for the first time, and from then on the strategy of Theorem 1. Until that time $V_\infty(z_t)$ is a submartingale on a finite set
of states. The proof of (N) applies, without its cap cases, and shows that if play is endless inside that set, the limit of $V_\infty$ is at most 0. At the switching time player 1 secures at least $\frac{s-o}{s+o}-h(s+o)\ge V_\infty-2h(N)$. So he
secures $V_\infty(z_0)-2h(N)$ in total, and $N$ is arbitrary. The mirror argument completes the proof. $\square$

We do not know whether an exactly optimal stationary strategy exists without a cap.

---

## 9. Computer checks

These checks look for errors in the proofs. They are not part of them. The scripts are in `research/proofs_check/`. Cost settings are written $(c_1,d_1,c_2,d_2)$.

| Check | Script and arguments | Result |
|---|---|---|
| Theorem 2: every action of player 2, played out from the rules, with the constants of the proof. 60-digit arithmetic. 300 random cost settings, $c_i\in\{1,\dots,6\}$, $d_i\in\{0,\dots,7\}$, weak attack costs 0 to 6, charge 1, 2 or 5. 90,000 states with $0<f<1$ and $10^5\le s\le10^{14}$, of which 6,461 have $m<\max(c_2,d_2)$, and many lie next to the edges $f\approx0$ and $\mathcal W_1$ | `check_c2.py 11 150 300`, `check_c2.py 12 150 300` | no violation, all actions legal |
| The same at small stocks: 150 further settings with all costs at most 1, 2, 3 or 7, and 30,000 states with $s$ between $s_0$ and $30s_0$, where $s_0$ is about the smallest stock with $f>0$ possible. The smallest $s$ tested is 289, and 2,802 states have $m<\max(c_2,d_2)$ | `check_c2.py 21 150 200 low` | no violation, all actions legal |
| The first checker with the term $K\log s$ removed, as a test of the checker | `check_c2.py 3 10 100 nolog` | 287 violations reported, as it should |
| Theorem 1: every action, every state with $s\le160$, $L=2,3,4,5,7$, 40 digits | `check_c1.py 160` | no violation in 54,685 states with $f>0$ |
| Theorem 3(a): solved games with cap 9, random costs | `solve.py win 1 6`, `solve.py win 5 20` | value exactly 1 or 0 at every state covered |
| Proposition 3′: six cost lists, caps 8 and 9 | `solve.py equal` | value 1 for $n>m$, and $\frac12$ for $n=m$ |
| Proposition 3′ with limits: 150 random rules, 1 to 3 levels, limits 0 to 3 or none for each player, player 2's counters at least as dear as the attacks they stop, or forbidden (88 rules have a counter cheaper than $c$) | `check_prop3.py` | value 1 up to rounding at all 17,121 states with $n>m$, all runs |
| Theorems 4 and 6, Lemma 5: $(L,S)=(2,2),(2,3),(3,3),(2,5),(3,5)$ | `solve.py c5` | iteration from three starts agrees to $5\cdot10^{-11}$; all monotone steps are strictly positive; the non-terminating part of the optimal chain has spectral radius below 0.77 |
| Proposition 8: weak attacks of cost 1, settings $(3,1,3,1)$, $(2,1,2,1)$, $(4,3,4,3)$, $(2,3,4,1)$, $(5,2,3,1)$, $(4,3,3,1)$, $(2,1,2,4)$, caps 60, 120, 240, iteration from 0 and from 1 | `nonunique.py "[60,120,240]" "[(3,1,3,1),...]"` | two different solutions each time, with values 0 and 1 at $(0,0)$ and $(1,1)$. For $(3,1,3,1)$ and $n+m$ within 1 of the cap they differ by up to 0.034, 0.017 and 0.0084. Over all seven settings the difference at cap 240 is between 0.006 and 0.024. With the two states set to $\frac12$, both starts agree to $10^{-13}$. For $(3,3,3,3)$, outside Theorem 2, the two solutions differ by 1 near the cap |
| Smaller constants: $\psi(s)=K(2+\log s)$, all states with $s\le1500$, double precision, $K/C^2$ tried on a grid from 0.05 upwards. Settings $(3,1,3,1)$, $(2,3,4,1)$, $(5,2,3,1)$, $(4,0,5,2)$, $(2,1,2,4)$, $(1,0,1,0)$, $(4,1,3,1)$, $(6,5,2,1)$, $(3,3,5,2)$, $(6,0,1,1)$ | `smallK.py "[(3,1,3,1),...]"` | the inequalities hold with $K/C^2=0.4,\,0.15,\,0.2,\,0.4,\,0.1,\,1,\,0.3,\,0.1,\,0.15,\,0.1$ in this order. For $(3,1,3,1)$, $K=3.6$ works and the resulting error bound at $s=240$ is 0.056. Nothing is claimed for $s>1500$ |

The two reviewers also wrote their own checkers of Theorem 2 with the constants of the proof, one in double precision and one in 75-digit interval arithmetic, and report no violation. Those scripts are not in this folder, and their
runs were not repeated here.

A limit of the C2 checks: they sample states and do not exhaust them. A limit of the solver checks: they are floating-point runs at small caps.

---

## 10. What is not proved

1. **Sharp rate and constants in Theorem 2.** The bound is $O(\log s/s)$ with large constants. That the logarithm is really there is only supported by a formal expansion and numerics in the symmetric free-defence case: there the
   correction to $P$ appears to be $L\,z(1-z)(2z-1)\log s/s$ (conjecture).
2. **The shape of optimal strategies.** The proof exhibits a near-optimal strategy: top attack with probability close to one's own win probability, weak attack with probability of order $1/s$, otherwise the counter (or
   the top attack if that is not dearer). That *every* optimal strategy looks like this at large stocks is a conjecture.
3. **Fixed points and exactly optimal play with costly defence.** Uniqueness and certain termination are false in general (Proposition 8). Open: whether the value at the states of Proposition 8 determines the solution,
   for which costs uniqueness does hold, whether every strategy that is stage-optimal for the *value* is optimal, and how likely a draw is at large stocks when both players use exactly optimal strategies.
4. **One attack level with $d>0$**, and counters that also stop weaker attacks. Theorem 2 does not cover them. They are treated in `MECHANISM.md`, Section 7 (Theorem LK, Corollary N).
5. **Limits on consecutive counters.** No theorem here covers them. They are treated in `COUNTER_LIMITS.md`: Theorem L gives the law for any limit, any whole-number costs and any caps (proved, checked by AI only).
6. **Winner-takes-all with equal floors and unequal costs.** Theorem 3(b) leaves these states open.
