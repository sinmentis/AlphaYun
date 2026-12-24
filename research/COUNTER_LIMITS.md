# Limits on counters, energy caps, and rules with memory

This file proves the law that `MECHANISM.md`, Section 8, first stated as a conjecture (Law KL). It then says when an energy cap matters, and it extends the law to rules with a finite memory.

**No number is special here.** A limit of 4 counters in a row and an energy cap of 8 are examples of settings. In every statement below the limits $K_1,K_2$ are arbitrary (0, any whole number, or none), the caps are arbitrary (any whole numbers, or none), and the costs are arbitrary whole numbers.

**Labels.** *Proved*: a complete argument is written here. *Computed*: a numerical result for the cases listed. *Conjectured*: neither.

| Statement | Label | Section |
|---|---|---|
| Theorem L: the law for all limits, all costs, all starting runs and all caps, with error $O(\bar K\log s/s)$, and with error $O(1/\sqrt s)$ that does not depend on the limits | proved | 1, 3 to 6 |
| Theorem 2 of `PROOFS.md`, winner-takes-all and certain loss as special cases | proved | 2 |
| A limit of $K$ moves the law by at most $1/(K+1)$ | proved | 2.4 |
| Theorem Cap: how far any cap can change any state's value, under the assumptions of Theorem L | proved | 7.1 |
| Theorem N: under the assumptions of Theorem L, nobody charges in optimal play in contested states with large stocks | proved. Part (ii), Lemma S and the corollary were added after the first two audits. The third audit derived them again and found no gap | 7.3 |
| Under the assumptions of Theorem L, and if each player has $d_i\ge1$ or a finite limit, the values do not change at all beyond some finite cap | conjectured | 7.4 |
| Without a weaker attack the values near the cap change at every cap tried | computed | 7.4 |
| Theorem M: the limit for rules with a finite memory | proved | 8.1 to 8.3 |
| Theorem D: memory rules under which the stocks stop mattering | proved | 8.6 |
| Tests on solved games | computed | 9 |

**How far to trust this.** One AI system wrote the proofs of Theorems L and M in two separate attempts. A second pass, for this file, worked through every step again, repaired the wording where a step was loose, and added Theorems Cap and N and Section 2.4. Three further AI passes then audited the file with code of their own. They found no gap in Theorems L, M, D and Cap. The first two found one false conjecture and several statements that claimed too much. The third read the corrected file and asked only for small changes of wording. Section 12 lists what was audited and what was changed. No human has checked any of it. The two attempts reach the same limit law by different routes, which is some protection against error. No careful search for earlier work was made.

---

## 1. The game and the law

### 1.1 Rules

Player 1 holds the stock $n$, player 2 the stock $m$, both non-negative integers. Put $s=n+m$. In each round both players choose at the same time one of the following.

* **Charge.** The own stock rises by a fixed whole number (1 in the original game), up to a cap if there is one.
* **Attack** at one of the levels $1,\dots,L$. A higher attack beats a lower one, and equal attacks cancel. $T=L$ is the **top attack**.
* **Counter** $D_k$. It stops the attack of level $k$ and nothing else. $D_T$ is the counter to the top attack.

An attack that is not beaten, cancelled or stopped wins the game. Otherwise both players pay for what they played and the game goes on. An action is legal only if the player can pay for it. There may also be the rule that $D_k$ needs an opponent who can afford level $k$. The results hold with and without it, unless stated.

For player $i$ the top attack costs $c_i\ge1$, the counter $D_T$ costs $d_i\ge0$, and one chosen weaker attack $w_i$ costs $a_i\ge0$. All costs are integers.

**Limit on counters.** Player $i$ may play at most $K_i\in\{0,1,2,\dots\}\cup\{\infty\}$ counters in a row. $K_i=\infty$ means no limit. His **run** $j_i\in\{0,\dots,K_i\}$ is the number of counters he has just played in a row. If $K_i=\infty$ we set $j_i=0$ always. A state is $(n,m,j_1,j_2)$.

The proof of Theorem L uses three facts about runs only: the top attack sets the run to 0, a $D_T$ that is played raises it by exactly 1, and $D_T$ is illegal when $j_i=K_i$. Charge, the top attack and the weaker attack are never blocked by the run. What a charge, a weaker attack or another counter does to the run does not matter for Theorem L. Section 7.2 and part (ii) of Theorem N use the full rule: every counter raises the run by 1, and every other action sets it to 0.

**Payoffs.** A win of player 1 pays 1, a loss 0, and endless play a fixed $\nu\in[0,1]$. $\underline P$ and $\overline P$ are the lower and upper values: what player 1 can secure, and what player 2 can hold him to. No theorem assumes that they agree. "Player 1 wins with probability at least $x$" is stronger than $\underline P\ge x$, because endless play then counts as a failure.

### 1.2 Mean spending

For each player put
$$e_i=\begin{cases}\min(d_i,c_i)&K_i\ge1\\ c_i&K_i=0,\end{cases}\qquad\delta_i=c_i-e_i\ge0,\qquad
f_i(a)=\frac{a}{1-(1-a)^{K_i+1}},\qquad S_i(a)=e_i+\delta_if_i(a),$$
with $f_i(0)=1/(K_i+1)$, and $f_i(a)=a$ if $K_i=\infty$.

*Meaning.* Let player $i$ attack with probability $a$ whenever he may still counter, and for certain when he has reached his limit. The mean number of rounds from one attack to the next is $1+(1-a)+\dots+(1-a)^{K_i}$. So he attacks in a fraction $f_i(a)$ of the rounds, and $S_i(a)$ is his mean spending per round. If $\delta_i=0$, his spending is $c_i$ and does not depend on $a$. This happens when $d_i\ge c_i$ or $K_i=0$.

This is Law KL as frozen in `PREREGISTRATION_LIMITS.md`. For $K_i=0$ that file writes $e_i=\min(d_i,c_i)$, which gives the same $S_i=c_i$ because then $f_i=1$.

### 1.3 The law

Let $\delta_1+\delta_2\ge1$ and $s\ge1$. Put
$$h(p)=n\,S_2(1-p)-m\,S_1(p),\qquad 0\le p\le1 .$$
For $n,m>0$ it is strictly decreasing (Lemma 1). Let
$$\Lambda(n,m)=\begin{cases}0&h(0)\le0\\1&h(0)>0,\ h(1)\ge0\\\text{the zero of }h&\text{otherwise.}\end{cases}$$
So $P=\Lambda$ solves $\dfrac nm=\dfrac{S_1(P)}{S_2(1-P)}$, clipped to 0 and 1. Along such play both stocks fall in the same proportion on average. Exchanging the players turns $\Lambda$ into $1-\Lambda$.

### 1.4 The theorem

Let $C=\max(c_1,c_2,d_1,d_2,a_1,a_2)$, where $a_i$ is left out if player $i$ has no weaker attack. Let $\bar K=1+\max K_i$, where the maximum is over the players with $\delta_i\ge1$ and $K_i<\infty$; $\bar K=1$ if there is none.

**Theorem L (proved).** *Let $\delta_1+\delta_2\ge1$. For each player whose opponent has $\delta\ge1$, let there be a weaker attack that the opponent's $D_T$ does not stop. Let there be any energy caps or none. Then for every state with $s\ge1$, every pair of starting runs and every $\nu\in[0,1]$*
$$\Lambda-E(s)\ \le\ \underline P\ \le\ \overline P\ \le\ \Lambda+E(s),\qquad
E(s)=\min\left\{\frac{2^{20}C^6\bar K\,(1+\log s)}{s},\ \frac{2^{15}C^4}{\sqrt s}\right\}.$$
*Player 1 has an explicit stationary strategy that wins with probability at least $\Lambda-E(s)$ against every strategy, and player 2 has one that wins with probability at least $1-\Lambda-E(s)$. The strategy may depend on the starting state.*

*Which strategy.* $E(s)$ is the smaller of two bounds, and each bound has its own strategy (versions L and U in Section 4). Each version is **one** stationary strategy that reaches its own bound from all states. We do not claim one strategy that reaches the smaller bound from all states at once.

**Theorem L0 (the degenerate case, proved).** *Let $\delta_1=\delta_2=0$: for each player, $d_i\ge c_i$ or $K_i=0$. If $\lfloor n/c_1\rfloor>\lfloor m/c_2\rfloor$ player 1 wins for certain. If $\lfloor n/c_1\rfloor<\lfloor m/c_2\rfloor$ he loses for certain.* No weaker attack is needed.

**What the constants mean.** They come from a proof, not from the size of the actual error. With $C=2$ the first bound says something only for $s$ above about $10^9$. In the solved games of the frozen test the error was at most $5.3\,(1+\log s)/s$ (Section 9.2).

---

## 2. Special cases

All of these are proved, as consequences of Theorems L and L0 and of Lemma 2.

### 2.1 No limits: Theorem 2 of `PROOFS.md`

Let $K_1=K_2=\infty$. Then $S_1(P)=e_1+\delta_1P$ and $S_2(1-P)=c_2-\delta_2P$. With $A=c_2n-e_1m$ and $B=c_1m-e_2n$ we get $h(p)=A-(A+B)p$. So $\Lambda=A/(A+B)$, clipped to $[0,1]$. Here $\bar K=1$ and the error is $O(\log s/s)$, as in Theorem 2. The constants in Theorem 2 are better. With free counters and $c_1=c_2$ this is the energy share $n/(n+m)$.

### 2.2 Winner-takes-all

If no player's spending depends on $P$, Theorem L0 applies. The winner is the player who can pay for more top attacks. This covers counters that cost at least as much as the attack they stop, a limit of zero counters, and any mixture of the two. In the limit $P$ jumps from 0 to 1 at $n/c_1=m/c_2$. Nothing uniform can be said when the two floors are equal (`PROOFS.md`, Section 2).

### 2.3 Certain loss and certain win

$S_i(0)=\dfrac{c_i+K_ie_i}{K_i+1}$ is the least mean cost of surviving the opponent's top attack for ever ($e_i$ if $K_i=\infty$). So Theorem L says that $\Lambda=0$ exactly when
$$\frac nm\le\frac{S_1(0)}{c_2},\qquad\text{that is, at shares }\frac n{n+m}\le z_0=\frac{S_1(0)}{S_1(0)+c_2}.$$
This is the share $z_0$ of Corollary R1 in `MECHANISM.md`. With free counters and equal attack costs $z_0=1/(K_1+2)$. Lemma 2 gives more than a limit: the loss is **certain**, not only likely, wherever
$$\Bigl\lfloor\frac m{c_2}\Bigr\rfloor>\max\{a+D:\ a,D\ge0,\ c_1a+d_1D\le n,\ D\le K_1(a+1)-j_1\}.$$
By (3.1) with the players exchanged, this holds at every state with $m\,S_1(0)-c_2n>2C^2$. So if $S_1(0)>0$, the value is exactly 0 on the whole region $\Lambda=0$, except on a strip of bounded width at its edge.

### 2.4 How much a limit matters

**Corollary 3 (proved).** *Let $K_i\ge1$ for both players and $\delta_1+\delta_2\ge1$. Let $\Lambda_\infty$ be the law with the same costs and no limits. Then*
$$|\Lambda-\Lambda_\infty|\le\frac1{1+K_{\min}},$$
*where $K_{\min}$ is the smaller limit among the players with $\delta_i\ge1$.*

*Proof.* By Lemma 1(v) the function $f_i(a)-a$ does not increase. It is $1/(K_i+1)$ at $a=0$ and $0$ at $a=1$. Let $q=\delta_2n+\delta_1m$ and let $h_\infty$ be $h$ without limits, a straight line of slope $-q$. If $q=0$ then $s$ sits with one player alone, and both laws are equal. Otherwise
$h-h_\infty=\delta_2n\,(f_2(1-p)-(1-p))-\delta_1m\,(f_1(p)-p)$ is at most $q/(1+K_{\min})$ in size. So the zeros of the two functions, after clipping, differ by at most $1/(1+K_{\min})$. $\square$

The bound is nearly sharp. With free counters, equal attack costs and equal limits, $\Lambda_\infty-\Lambda=1/(K+2)$ at the share $1/(K+2)$. So a limit may be ignored to accuracy $\varepsilon$ in the law once $K\ge1/\varepsilon$. No value of $K$ marks a change of behaviour.

### 2.5 Further consequences

1. *The limits may grow with the stocks.* The second bound in $E(s)$ does not contain $K_1,K_2$. So $P-\Lambda\to0$ also along sequences of games in which the limits change with $s$ in any way.
2. *The starting runs do not matter in the limit.* Theorem L holds from every pair of runs, so values from two different pairs differ by at most $2E(s)$. At small stocks they can differ a lot.
3. *Every fixed point obeys the law.* By Lemma 2 of `PROOFS.md`, every $[0,1]$-valued solution of the one-round equation is within $E(s)$ of $\Lambda$. So a solver that converges to any fixed point is a fair test.
4. *Draws are rare.* If both players use the strategies of Theorem L, play is endless with probability at most $2E(s)$.

---

## 3. Three lemmas

### Lemma 0 (sub-solutions)

*Let $f$ map states to $[0,1]$, with $f=1$ after a win of player 1 and $f=0$ after a loss. Let $\sigma$ be a stationary strategy of player 1 such that (1) at every state, against every legal action of player 2, the expected value of $f$ after one round is at least $f$; (2) where $f>0$, $\sigma$ never charges and plays $T$ with probability at least $f$. Then player 1 wins with probability at least $f(\text{start})$.*

*Proof.* This is Lemma 1 of `PROOFS.md`, and runs change nothing in it. By (1), $f$ along play is a bounded submartingale and converges to some $f_\infty$ with mean at least $f(\text{start})$. Suppose play is endless and $f_\infty>0$. From some time on player 1 never charges and plays $T$ with conditional probability at least $f_\infty/2$. So he plays it infinitely often (conditional Borel–Cantelli lemma), and each time he pays $c_1\ge1$. This is impossible. So $f_\infty=0$ on endless play and after a loss, and the mean of $f_\infty$ is the probability of a win. $\square$

A cap plays no role in this lemma.

### Lemma 1 (one player's spending)

Drop the index $i$. First let $1\le K<\infty$ and $\delta\ge1$, so $e=d$. For $a\in[0,1]$ put $y=1-a$ and $G=1+y+\dots+y^K$. So $f=1/G$. For $0\le j\le K$ define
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

### Lemma 2 (certain win)

Let $\rho_2(m,j_2)$ be the largest number of rounds in a row that player 2 can survive if player 1 plays $T$ every time. It may be infinite.

*(a) $\rho_2(m,j)=\max\{a+D:\ a,D\ge0,\ c_2a+d_2D\le m,\ D\le K_2(a+1)-j\}$.*

*(b) Let $\mathcal W_1$ be the set of states with $\lfloor n/c_1\rfloor>\rho_2(m,j_2)$. From $\mathcal W_1$ player 1 wins for certain by always playing $T$. If the game goes on after such a round, the new state is again in $\mathcal W_1$.*

*(c) Outside $\mathcal W_1$, with $u_2^0$ and $S_2^0$ taken at $a=0$,*
$$n\,S_2^0-c_1\bigl(m-u_2^0(j_2)\bigr)\le2C^2.\tag{3.1}$$

*Proof.* Against $T$, player 2 survives only by $T$ or $D_T$. So he never charges while he survives.

(a) If he survives with $a$ attacks and $D$ counters, the attacks cut the counters into at most $a+1$ blocks of length at most $K_2$, and the first is shorter by $j$. This gives the constraints. Conversely, given such $a,D$, he can counter as long as he may and has counters left, then attack, and so on.

(b) In each round $\lfloor n/c_1\rfloor$ falls by exactly 1 and $\rho_2$ by at least 1. Player 2 therefore fails first.

(c) Let $\mu=m-u_2^0(j_2)$. By Lemma 1(iii) at $a=0$, a survived round lowers $\mu$ by $S_2^0+\theta_2(j)$ (after $T$) or by $S_2^0$ (after $D_T$). If $\delta_2=0$ it falls by at least $c_2=S_2^0$. In all cases it falls by at least $S_2^0$, and at the end $\mu\ge-\delta_2$. So $\rho_2S_2^0\le\mu+\delta_2$. Outside $\mathcal W_1$ with $\rho_2<\infty$ we have $n<c_1(\rho_2+1)$. So $nS_2^0\le c_1(\mu+\delta_2+S_2^0)$, and $\delta_2+S_2^0\le2C$. If $\rho_2=\infty$, then $K_2=\infty$ and $d_2=0$. So $S_2^0=0$ and $u_2=0$, and (3.1) is trivial. $\square$

**Proof of Theorem L0.** If $\delta_2=0$, player 2 pays at least $c_2$ in each round he survives, and $T$ costs exactly that. So $\rho_2=\lfloor m/c_2\rfloor$, and (b) gives the first claim. The second is the first with the players exchanged. $\square$

---

## 4. Proof of Theorem L: function, strategy, size estimates

From here $\delta_1+\delta_2\ge1$. By symmetry it is enough to bound player 1's winning probability from below. $S_1,u_1$ are taken at $a=p$, and $S_2,u_2,\theta_2$ at $a=1-p$. Put $q=\delta_2n+\delta_1m$.

There are two versions of one construction. Version L gives the bound with $\log s/s$, version U the bound that does not depend on the limits.

| | penalty $\psi(x)$ for $x\ge1$ | shift $t(s)$ | curvature bound $\kappa$ |
|---|---|---|---|
| version L | $k\log x+b$, with $k=2^{15}C^5\bar K$ and $b=2^{12}C^4\bar K$ | $0$ | $\bar K$ |
| version U | $A\sqrt x$, with $A=2^{10}C^3$ | $D/\sqrt s$, with $D=2^7C^2$ | $1/t(s)=\sqrt s/D$ |

For $x<1$ put $\psi(x)=\psi(1)$.

### 4.1 The function

$$\Psi(z,p)=\bigl(n-u_1(j_1)\bigr)S_2-\bigl(m-u_2(j_2)\bigr)S_1-\psi(\sigma),\qquad\sigma=n+m-\tfrac12u_1(j_1),\qquad z=(n,m,j_1,j_2).\tag{4.1}$$
So the law is applied to **effective stocks**. Each stock is reduced by the spending that the present run has already made due. The penalty $\psi$ pays for errors of second order. Let
$$\mathcal G=\{z\notin\mathcal W_1:\ t<\tfrac12,\ \Psi(z,t)>0\},\qquad t=t(s).$$
We show below that on $\mathcal G$ the function $\Psi(z,\cdot)$ has exactly one zero $p(z)$ in $(t,1-t)$. Define
$$f=1\text{ on }\mathcal W_1,\qquad f=p(z)-t(s)\text{ on }\mathcal G,\qquad f=0\text{ elsewhere}.$$

### 4.2 The strategy

On $\mathcal W_1$ player 1 plays $T$. Outside $\mathcal W_1\cup\mathcal G$ he charges. On $\mathcal G$ let $p=p(z)$, $Q_0=-\partial_p\Psi(z,p)$ and $\varepsilon=S_1\,\theta_2(j_2)/Q_0$. He plays

* if $m\ge c_2$ and he can counter usefully ($\delta_1\ge1$ and $j_1<K_1$): $T$ with probability $p$, $w_1$ with probability $\varepsilon$, and $D_T$ with probability $1-p-\varepsilon$;
* if $m\ge c_2$ and $\delta_1=0$ or $j_1=K_1$: $T$ with probability $1-\varepsilon$ and $w_1$ with probability $\varepsilon$;
* if $m<c_2$ and $\delta_2\ge1$: $T$ with probability $p$ and $w_1$ with probability $1-p$. If $m<c_2$ and $\delta_2=0$: $T$.

The weaker attack is played with a probability of order $1/s$ that depends on the **opponent's** run. It is largest when he has just attacked, and zero when he has reached his limit, because then he cannot counter. If $\delta_2=0$ it is never used.

### 4.3 Size estimates

Let $z\in\mathcal G$. Let $J=[0,1]$ in version L and $J=[t,1-t]$ in version U. By Lemma 1(vi), on $J$ and for both players,
$$|\delta_if_i''|\le2\kappa\delta_i,\qquad|\partial u_i|\le\kappa\delta_i.\tag{4.2}$$
In version U this is where the limits drop out: on $J$, $1/a\le1/t=\kappa$ whatever $K_i$ is.

**(E1) The stocks are large.** $\Psi(z,t)>0$ gives $Cn+C^2\ge\psi(\sigma)$. In version L we have $p=t=0$ and $u_2=0$ there, so even $Cn\ge\psi(\sigma)$.

* Version L: $n\ge b/C=2^{12}C^3\bar K$. Then $\log\sigma\ge8$, and $k\log\sigma\le Cs$ gives $k/s\le C/8$.
* Version U: $\sqrt s\ge0.99A/C\ge1000C^2$. So $t\le0.13$ and $n\ge0.99A\sqrt s/C$. (For $s\le C$ the inequality $Cn+C^2\ge\psi(\sigma)$ is impossible.)

In both versions $\psi'\le0.51C$ at $\sigma$ and at every state one round later. In particular $n\ge\max(c_1,d_1,a_1)$.

**(E2) $q\ge s/(4C)$ and $q\ge1000C^2\kappa$.** If $\delta_1,\delta_2\ge1$ then $q\ge s$. If $\delta_1=0$, then $S_1=c_1$, $u_1=0$, and $\Psi(z,t)>0$ gives $c_2n>c_1m-C^2+\psi(\sigma)>c_1m$. So $s<(1+C)n$ and $q\ge n\ge s/(2C)$.
If $\delta_2=0$, then being outside $\mathcal W_1$ gives $n/c_1<\lfloor m/c_2\rfloor+1$. So $c_2n<c_1m+c_1c_2$, hence $s\le(1+C)m+C^2$ and $q\ge m\ge(s-C^2)/(2C)\ge s/(4C)$. The second claim follows from (E1). In version L, $s/(4C)\ge2^{10}C^2\bar K$. In version U, $1000C^2\kappa\le7.9\sqrt s\le s/(4C)$.

**(E3) $\Psi$ falls steadily on $J$.** Put $Q(z,p)=-\partial_p\Psi(z,p)$. Then
$$Q=\delta_2(n-u_1)f_2'(1-p)+\delta_1(m-u_2)f_1'(p)-|\partial u_1|S_2-|\partial u_2|S_1+\tfrac12\psi'(\sigma)|\partial u_1|.$$
By Lemma 1(v) and (4.2), $\frac q4-4C^2\kappa\le Q\le q+C^2\kappa$. The lower bound does not need (E1). By (E2), $\frac q5\le Q\le1.01q$. The bound $Q\ge q/5$ also holds at a state one round later with $q$ taken at the *old* state, because $q$ changes by at most $2C^2$.

**(E4) The right end.** At $p=1$ we have $S_1=c_1$ and $u_1=0$. So (3.1) gives $\Psi(z,1)\le2C^2-\psi(s)$ at every state outside $\mathcal W_1$.

* Version L: this is negative. On $\mathcal G$, by (E3), $1-p\ge(\psi(s)-2C^2)/(1.01q)\ge4000C^2/q$.
* Version U: going from $1$ to $1-t$ raises $\Psi$ by at most $Cts+C^2$. The main terms rise by at most $(\delta_2n+\delta_1m)t$ because $f_i'\le1$. The terms with $u_1,u_2$ do not rise, and the penalty falls by at most $\frac C2\psi'\le C^2$. So $\Psi(z,1-t)\le3C^2+CD\sqrt s-A\sqrt s<0$, as $A=8CD$. On $\mathcal G$, $1-p\ge t\ge60C^3/s\ge15C^2/q$.

So on $\mathcal G$ the zero $p(z)\in(t,1-t)$ exists and is unique. In both versions
$$1-p\ \ge\ 15\,C^2/q.\tag{4.3}$$

**(E5) The mixture is legal.** $\varepsilon\le5CS_1/q\le5C^2/q\le1-p$. So all probabilities are valid. Player 1 can pay for every action by (E1). He uses $D_T$ only when $j_1<K_1$ and $m\ge c_2$, that is, when player 2 can afford $T$. On $\mathcal G$ he plays $T$ with probability at least $p\ge f$ and never charges. So condition (2) of Lemma 0 holds.

---

## 5. Proof of Theorem L: one round

We check condition (1) of Lemma 0. Where $f=0$ there is nothing to show. On $\mathcal W_1$ it is Lemma 2(b). Let $z\in\mathcal G$. If player 2 plays anything but $T$ or $D_T$, then $T$ wins, and the expectation of $f$ is at least $p\ge f(z)$. This covers charges, weaker attacks and all other counters. The columns $T$ and $D_T$ remain.

### 5.1 The change of the function

Let the round lead from $z$ to $z'=(n-x,m-y,j_1',j_2')$ by payments $x\in\{c_1,d_1\}$ and $y\in\{c_2,d_2\}$. At the *same* $p=p(z)$ put $X=\Psi(z',p)$. As $\Psi(z,p)=0$, exactly
$$X=-\bigl[x+u_1(j_1')-u_1(j_1)\bigr]S_2+\bigl[y+u_2(j_2')-u_2(j_2)\bigr]S_1+\gamma,\qquad\gamma=\psi(\sigma)-\psi(\sigma').\tag{5.1}$$
Both brackets lie in $[0,C]$, and $0\le\sigma-\sigma'=x+y+\frac12(u_1(j_1')-u_1(j_1))\le2C$. So $0\le\gamma\le1.1C^2$ and $|X|\le3C^2$.

**Claim.** *There is $\xi\in J$ with $|\xi-p|\le15C^2/q$ and*
$$f(z')-f(z)\ \ge\ \frac X{Q(z',\xi)}-\bigl(t(s')-t(s)\bigr).\tag{5.2}$$
*Proof.* Write $t=t(s)$ and $t'=t(s')\ge t$.

* If $z'\in\mathcal W_1$, then $f(z')-f(z)\ge1-p\ge15C^2/q\ge X/Q(z',p)$ by (4.3) and (E3).
* Otherwise $\Psi(z',\cdot)$ falls on $J$ and is negative at $1-t'$ by (E4). If it is positive at $t$, it has a zero $\hat p\in(t,1-t')$. By the mean value theorem $\hat p-p=X/Q(z',\xi)$, and $f(z')=\max(\hat p-t',0)$.
* If $\Psi(z',t)\le0$, then $f(z')=0$ and $(p-t)Q(z',\xi)=\Psi(z',t)-X\le-X$. So $f(z')-f(z)=-(p-t)\ge X/Q(z',\xi)$.

In each case $|\xi-p|\le|X|/Q\le15C^2/q$. $\square$

**Changing the denominator.** Compare $Q(z',\xi)$ with $Q_0=Q(z,p)$. In the two main terms the stocks change by at most $2.1C^2$ in total weight, and the factors $f_i'$ by at most $2\kappa\cdot15C^2/q$ each. This gives at most $2.1C^2+30.1C^2\kappa$. The two terms with $|\partial u_i|$ lie in $[0,C^2\kappa]$ and change by at most $2C^2\kappa$. The last term lies in $[0,0.26C^2\kappa]$. The sum is at most $35C^2\kappa$. With $Q\ge q/5$,
$$\left|\frac1{Q(z',\xi)}-\frac1{Q_0}\right|\le\frac{875\,C^2\kappa}{q^2}.\tag{5.3}$$

### 5.2 The columns $T$ and $D_T$ when $m\ge c_2$

*Base mixture.* First put the weight $\varepsilon$ back on the action it was taken from ($D_T$ if he can counter usefully, $T$ if not). Then player 1 plays $T$ with probability $\mu$ and $D_T$ with probability $1-\mu$. Here $\mu=p$ if he can counter usefully and $\mu=1$ if not. Let $\bar x=\mu c_1+(1-\mu)d_1$ be his mean payment. By Lemma 1(ii) the mean of his bracket in (5.1) is exactly $S_1$, at every run. So by Lemma 1(iii) for player 2, at $a=1-p$, the mean of $X$ is
$$\text{column }T:\ \ \overline X=S_1\bigl(c_2-u_2(j_2)-S_2\bigr)+\bar\gamma=p\,S_1\theta_2(j_2)+\bar\gamma,$$
$$\text{column }D_T:\ \ \overline X=S_1\bigl(d_2+u_2(j_2+1)-u_2(j_2)-S_2\bigr)+\bar\gamma\ \ge\ -(1-p)\,S_1\theta_2(j_2)+\bar\gamma.$$
In the second line there is equality if $\delta_2\ge1$. If $\delta_2=0$ and $D_T$ is legal for player 2, then $d_2\ge c_2=S_2$ and $\theta_2=0$.

*The weaker attack.* It loses to $T$ and wins against $D_T$. Let $\mu_k$ be the weights of the base mixture and $*$ the action that gives up the weight $\varepsilon$. All weights $\mu_k-\varepsilon1_{k=*}$ are non-negative, so (5.2) may be used in each term. The expectation of $f$ minus $f(z)$ is at least
$$\sum_k\mu_k\frac{X_k}{Q(z'_k,\xi_k)}-\varepsilon\frac{|X_*|}{Q(z'_*,\xi_*)}-\mathbb E\bigl[t(s')-t(s)\bigr]+\begin{cases}-\varepsilon p&\text{column }T\\+\varepsilon(1-p)&\text{column }D_T.\end{cases}$$
Now replace each denominator by $Q_0$. Since $\varepsilon=S_1\theta_2(j_2)/Q_0$, **the first-order terms cancel exactly in both columns, at every pair of runs.** What remains is the gain $\bar\gamma/Q_0$ minus errors. Put $Y=\frac12(\bar x+S_1)+y$.

*Gain.* The mean of $\sigma-\sigma'$ is $\bar x+y+\frac12(S_1-\bar x)=Y$. As $\psi$ is concave and $\sigma\le s$, $\bar\gamma\ge\psi'(s)Y$. So the gain is at least $\psi'(s)Y/(1.01q)$.

*Errors.* They are (a) $\sum\mu_k|X_k|\cdot875C^2\kappa/q^2$ from (5.3), and (b) $\varepsilon|X_*|/Q\le\frac{5CS_1}q\cdot\frac{15C^2}q=75C^3S_1/q^2$. Together they are at most $5400\,C^4\kappa\,Y/q^2$:

* If $y\ge1$ or $e_1\ge1$, then $Y\ge1$, because $\bar x\ge e_1$ and $S_1\ge e_1$. With $|X|\le3C^2$ the errors are at most $2700C^4\kappa/q^2$.
* If $y=0$ and $e_1=0$, then $d_1=0$ and $S_1=c_1f_1(p)$. The part of (a) from player 1's $T$ is at most $2625C^4\kappa\mu/q^2$, and $\mu\le\bar x$. When both players counter, nothing is paid. By Lemma 1(iv), $u_1(j_1+1)-u_1(j_1)\le S_1$, so (5.1) gives $|X|\le CS_1+\frac12\psi'(\sigma')S_1\le3C^2S_1$. The total is at most $2700C^4\kappa(\bar x+S_1)/q^2=5400C^4\kappa Y/q^2$.

The factor $\frac12$ in the definition of $\sigma$ serves the second case. It lets the penalty earn something in rounds in which no energy is spent.

*Version L.* The gain is at least $kY/(1.01qs)$. By $s/q\le4C$ it covers the errors if $k\ge21816\,C^5\bar K$, and $k=2^{15}C^5\bar K$ is larger.

*Version U.* The shift costs in addition $t(s')-t(s)\le0.51D(x+y)/s^{3/2}$. As $\bar x+y\le2Y$, its mean is at most $1.02DY/s^{3/2}$. With $\psi'(s)=A/(2\sqrt s)$ and $\kappa=\sqrt s/D$, multiply the wanted inequality by $q\sqrt s/Y$. It becomes
$$\frac A{2.02}\ \ge\ \frac{5400C^4}D\cdot\frac sq+1.02D\,\frac qs.$$
With $s/q\le4C$, $q/s\le C$ and $D=128C^2$ the right side is below $300C^3$, and the left side is above $500C^3$. So both columns hold.

### 5.3 Small stock of the opponent, $m<c_2$

Player 2 cannot play $T$. If he can play $D_T$, then $d_2\le m<c_2$ and $j_2<K_2$, so $\delta_2\ge1$. The weaker attack wins against $D_T$.

*Version L.* Suppose $S_2^0>0$. Then $S_2^0\ge1/\bar K$, and (3.1) gives $n\le3C^2\bar K$, against (E1). So $S_2^0=0$. This means $K_2=\infty$, $d_2=0$, $u_2=0$ and $S_2=c_2(1-p)$. After $T$, (5.1) gives $X\ge-C^2(1-p)$. So the expectation is at least $p\bigl(p-5C^2(1-p)/q\bigr)+(1-p)$. This is at least $p$ if $1-p\ge5C^2/q$, which is (4.3).

*Version U.* After $T$, by (5.2), $f$ falls by at most $15C^2/q+1.02DC/s^{3/2}\le61C^3/s$. So the expectation minus $f$ is at least $(1-p)^2-61C^3/s\ge t^2-61C^3/s=(2^{14}C^4-61C^3)/s>0$.

So Lemma 0 applies in both versions: **player 1 wins with probability at least $f(z)$ against every strategy of player 2.**

---

## 6. Proof of Theorem L: comparison with the law

On $\mathcal W_1$, $f=1$. Let $z\notin\mathcal W_1$ and $\Lambda>0$. Otherwise there is nothing to show. If $s<2^{12}C^3\bar K$ in version L, or $\sqrt s<2^{15}C^4$ in version U, the claimed error exceeds 1. So let $s$ be at least this large.

*(E2) and the lower bound in (E3) hold here, also outside $\mathcal G$.* Their proofs used only $z\notin\mathcal W_1$, the size of $s$ and, if $\delta_1=0$, the inequality $c_2n>c_1m$. The last is $h(0)>0$, which follows from $\Lambda>0$.

By definition $h(\Lambda)\ge0$, and $h$ is larger at smaller arguments. Put $\tilde P=\min(\Lambda,1-t)$. Then $\Psi(z,\tilde P)\ge-C^2-\psi(s)$. If $\tilde P\le t$, then $\Lambda-f\le t$. Otherwise the mean value theorem on $J$ with $Q\ge q/5$ gives
$$\tilde P-p(z)\le\frac{5(\psi(s)+C^2)}q\ \text{ if }z\in\mathcal G,\qquad \tilde P-t\le\frac{5(\psi(s)+C^2)}q\ \text{ if not}.$$
In all cases
$$\Lambda-f\ \le\ 2t+\frac{5(\psi(s)+C^2)}q\ \le\ 2t+\frac{20C(\psi(s)+C^2)}s.$$
In version L the right side is at most $2^{20}C^6\bar K(1+\log s)/s$. In version U it is at most $(256C^2+20480C^4+20C^3)/\sqrt s\le2^{15}C^4/\sqrt s$. This proves Theorem L for player 1. Exchange the players for the other half. $\square$

**What the proof uses.** Integer costs enter through $c_i\ge1$ and through "a positive cost is at least 1". The number of levels, the costs of other actions, the size of a charge and the caps enter nowhere.

---

## 7. Energy caps

Let player $i$ have the cap $M_i\le\infty$. A charge at the cap leaves the stock at $M_i$. Theorem L already holds for every pair of caps and for none, with the same $E(s)$. So the *law* never depends on a cap. This section is about the value of one given state, which may be small.

### 7.1 Which caps leave a value nearly unchanged

Let one charge add $g_i\ge0$ to the stock of player $i$. Put $N=1+\min_i(M_i-g_i)$. For the original charge of 1 this is $N=\min(M_1,M_2)$.

**Theorem Cap (proved).** *Under the assumptions of Theorem L, let $N\ge1$. For every state within the caps, with any stocks however small and any runs,*
$$|\underline P_{\rm cap}-\underline P_{\rm no\ cap}|\le2E(N),\qquad|\overline P_{\rm cap}-\overline P_{\rm no\ cap}|\le2E(N).$$

*Proof.* $E$ does not increase in $s$ for $s\ge1$. If the starting total is at least $N$, both values are within $E(N)$ of $\Lambda$ and we are done. Let it be smaller. Stop play at the first time $\tau$ at which the total is at least $N$, and pay $\Lambda$ of the state reached. Call this the stopped game, with lower value $v$. Before $\tau$ each stock is at most $N-1$, so no charge is cut off by a cap. So the capped and the uncapped game have the *same* stopped game.

Let the full game be either of the two. Given $\eta>0$, player 1 can secure $v-\eta$ in the stopped game. If he goes on after $\tau$ with the strategy of Theorem L, he secures at least $v-\eta-E(N)$ in the full game. Conversely, take any strategy of player 1 in the full game. Player 2 can hold its part before $\tau$ to at most $v+\eta$ in the stopped game. After $\tau$ he uses his own strategy of Theorem L, which holds player 1 to at most $\Lambda+E(N)$. So $|\underline P-v|\le E(N)$ in both games. The upper values are treated in the same way. $\square$

**Corollary (which cap is enough).** *Two games that differ only in their caps have values within $\varepsilon$ of each other at every common state if in both*
$$N\ \ge\ \Bigl(\frac{2^{17}C^4}{\varepsilon}\Bigr)^2\qquad\text{or}\qquad N\ \ge\ 2x(1+\log x),\quad x=\frac{2^{22}C^6\bar K}\varepsilon .$$
*Proof.* Each condition gives $2E(N)\le\varepsilon/2$, and both games are compared with the uncapped one. For the second, $(1+\log N)/N\le1/x$ at $N=2x(1+\log x)$, because $\log2+\log(1+\log x)\le1+\log x$ for $x\ge1$. $\square$

So for every accuracy there is a sufficient cap, and it depends on the costs, on the accuracy and, in the second form, on the limits. These sufficient caps are astronomically large, because the constants of Theorem L are. The computed effect is far smaller (Section 7.4).

**Not covered.** If $\delta_1=\delta_2=0$ the theorem does not apply. In that case values near equal floors can depend on how endless play is scored (`PROOFS.md`, Section 7.1). Whether they can depend on a large cap is not known. The theorem also does not apply if a weaker attack that Theorem L needs is missing. Then caps do matter near the cap (Section 7.4).

### 7.2 When a cap makes a limit irrelevant (exact, proved)

*Let every counter of player $i$ cost at least $d\ge1$, and let $(K_i+1)\,d>M_i$. From every start with*
$$n_i<(K_i+1-j_i)\,d\tag{7.1}$$
*his limit $K_i$ never binds, and the game is exactly the game without it. In particular this holds from every start with run $j_i=0$.*

*Proof.* Play preserves (7.1). A counter lowers $n_i$ by at least $d$ and the right side by exactly $d$. Any other action sets the run to 0, and then (7.1) holds because $n_i\le M_i<(K_i+1)d$. When $j_i=K_i$, (7.1) says $n_i<d$, so he could not pay for a counter anyway. $\square$

Other starts can be different. Let $K_i=1$, $d=1$ and $M_i=1$, and let player $i$ start with stock 1 and run 1. Let his attacks cost 2, and let the opponent hold just enough for one top attack. If the opponent plays it, player $i$ loses with the limit. Without the limit he can counter and survive the round.

The condition cannot hold with free counters.

### 7.3 Why caps matter so little: nobody charges in contested states

Let $U$ be a $[0,1]$-valued solution of the one-round equation, for instance the lower or the upper value. (Both solve it: play one round and go on with a nearly optimal strategy or reply.) At a state $z$ let $\eta(z)$ be the largest $|U(z')-U(z)|$ over all states $z'$ that one round can lead to. "Optimal mixture" means optimal in the one-round matrix at $z$ whose continuation payoffs are $U$.

**Theorem N (proved).** *(i) Let player 2 be able to pay for $T$ and for a weaker attack that player 1's $D_T$ does not stop. If $P=U(z)$ satisfies $P^2(1-P)>\eta(z)$, then no optimal mixture of player 2 charges.*

*(ii) Let $\delta_1=0$, and let $U$ be the lower or the upper value, with any caps or none. Let player 2 be able to pay for $T$. If $P(1-P)>\eta(z)$, then no optimal mixture of player 2 charges. No weaker attack is needed.*

*For player 1 exchange the players and replace $P$ by $1-P$. So in (i) his condition is $P(1-P)^2>\eta(z)$, and in (ii) it is $\delta_2=0$ and $P(1-P)>\eta(z)$.*

*Proof of (i).* Let $x$ be an optimal mixture of player 1 at $z$, and write $\eta=\eta(z)$. Suppose that some optimal mixture of player 2 charges. Then the column "charge" pays exactly $P$ against $x$. Every attack wins against a charge. So if $x$ attacks with total probability $x_A$, then $P\ge x_A+(1-x_A)(P-\eta)$, which gives $x_A\le\eta/(1-P)$.

In the column $T$ only $T$ and $D_T$ survive. So $(x_T+x_D)(P+\eta)\ge P$, which gives $x_T+x_D\ge1-\eta/P$. In the column of the weaker attack, $D_T$ loses. So $1-x_D\ge P$. Together
$$1-\frac\eta P\ \le\ x_T+x_D\ \le\ \frac\eta{1-P}+1-P,\qquad\text{hence}\qquad P\le\frac{\eta}{P(1-P)},$$
that is, $P^2(1-P)\le\eta$. $\square$

Part (ii) needs one more lemma. It uses the full rule for runs: a counter raises the run by 1, and every other action sets it to 0.

**Lemma S (more stock and a shorter run never hurt, proved).** *Let $m'\ge m$ and $j'\le j$. Then the lower and the upper value satisfy $U(n,m',j_1,j')\le U(n,m,j_1,j)$. The same holds for player 1 with the inequality reversed. It holds with and without caps, and with and without the rule that $D_k$ needs an opponent who can afford level $k$.*

*Proof.* Let R be the game from $(n,m',j_1,j')$ and S the game from $(n,m,j_1,j)$. We couple them so that in R player 2 always has at least as much stock and at most as long a run as in S, and player 1 has at most as much stock and at least as long a run as in S. Player 2 plays in R what he plays in S, and player 1 plays in S what he plays in R, with one exception. A counter $D_k$ may be illegal in the other game because there the opponent cannot afford level $k$. Then it is replaced by a charge. All other actions stay legal, because the player who copies has at least as much stock and at most as long a run.

The replacement does not change who wins the round. The opponent does not play level $k$, in either game. Against any other attack both $D_k$ and a charge lose, and against everything else both survive. A charge gives at least as much stock as $D_k$ and sets the run to 0. So the coupling lasts, and both games end in the same round with the same winner, or both are endless. So every strategy of player 2 in S has a copy in R that does at least as well against every strategy of player 1. Every strategy of player 1 in R has a copy in S in the same way. This gives the inequality for both values. $\square$

*Proof of (ii).* We prove the mirrored statement: $\delta_2=0$, player 1 can pay for $T$ and $P(1-P)>\eta$. Let $y$ be an optimal mixture of player 2.

*First, he need not use $D_T$.* If $D_T$ is legal for him, then $K_2\ge1$. So $\delta_2=0$ gives $d_2\ge c_2$, and he can pay for $T$ as well. Compare the columns $T$ and $D_T$. Against $T$ or $D_T$ of player 1 the game goes on in both columns. After $T$ player 2 has at least as much stock and a run of 0, so by Lemma S the entry in column $T$ is not larger. Every other action of player 1 loses to $T$. So column $T$ is at least as good for player 2 in every row. Move the weight of $D_T$ to $T$. The new mixture, again called $y$, is still optimal.

*Then a charge pays too little.* The row $T$ now wins against everything but $T$. So $P\ge(1-y_T)+y_T(P-\eta)$, which gives $1-y_T\le\eta/(1-P+\eta)$. A charge loses to $T$. So the row "charge" pays at most $\eta/(1-P+\eta)$, and this is less than $P$ because $P(1-P)>\eta$. But an action that some optimal mixture of player 1 uses pays exactly $P$ against $y$. So he never charges. $\square$

**Corollary of Theorem N (proved).** *Let the assumptions of Theorem L hold, and let $U$ be the lower or the upper value, with any caps or none. For every $\beta>0$ there is a stock $s_\beta$ such that at every state with $s\ge s_\beta$ and $\beta\le P\le1-\beta$ no optimal mixture of either player charges.*

*Proof.* Take player $i$. If his opponent has $\delta\ge1$, Theorem L gives player $i$ a weaker attack for part (i). If his opponent has $\delta=0$, use part (ii). It remains to see that $\eta\to0$ and that he can pay. By Theorem L, $|U-\Lambda|\le E(s)$. So $\Lambda$ lies in $[\beta/2,1-\beta/2]$ for large $s$. There $n/m=S_1(\Lambda)/S_2(1-\Lambda)$ lies between two positive constants, so both stocks are of order $s$. Also $h$ falls with slope at least of order $s$, and one round changes $h$ by a bounded amount. So one round changes $\Lambda$ by $O(1/s)$, and $\eta=O(\log s/s)$. $\square$

*What this suggests, not proved.* At large stocks income, and with it the cap, should matter only where one player has nearly lost.

*Computed check of the new parts.* Lemma S held in about 1,300 random games at cap 26 (about 25 million pairs of neighbouring states, no difference in the wrong direction above $10^{-10}$). Part (ii) applied at 2,846 sampled states of games with $\delta_2=0$. In 1,911 of them player 1 had no weaker attack. The largest weight on a charge in any optimal mixture was $5\cdot10^{-10}$, which is rounding.

### 7.4 Computed effect of caps

**The setting.** In this section each player is written (top attack cost, cost of $D_T$, limit). In the first table both players also have one weaker attack of cost 1, **and player $i$'s counter to the weaker attack costs the same $d_i$ as his $D_T$**. This second cost decides what the table shows.

`limits_check/caps.py` solved 13 games with caps 5 to 80 and 120. The table gives the largest change of the win probability over **all** states and runs that the smaller cap allows, against cap 120. A dash means at most $10^{-14}$, which is rounding. (The table compares midpoints. The solver's upper and lower bounds were at most $2\cdot10^{-10}$ apart, so smaller changes are not certified.)

| Player 1 | Player 2 | cap 5 | 7 | 10 | 14 | 20 | 28 | 40 |
|---|---|---|---|---|---|---|---|---|
| (2,0,1) | (2,0,1) | – | – | – | – | – | – | – |
| (3,1,3) | (3,1,3) | – | – | – | – | – | – | – |
| (3,1,none) | (3,1,none) | – | – | – | – | – | – | – |
| (4,1,2) | (2,2,1) | – | – | – | – | – | – | – |
| (6,1,0) | (1,0,5) | – | – | – | – | – | – | – |
| (3,0,2) | (3,0,2) | 1e-3 | – | – | – | – | – | – |
| (2,0,4) | (2,0,4) | 6e-4 | 5e-6 | – | – | – | – | – |
| (6,2,none) | (3,0,2) | 6e-2 | 3e-4 | – | – | – | – | – |
| (2,0,7) | (3,1,none) | 1e-2 | 2e-3 | 2e-4 | – | – | – | – |
| (5,2,3) | (4,0,5) | 3e-2 | 7e-3 | 1e-3 | 1e-4 | – | – | – |
| (6,0,1) | (5,0,7) | 1e-1 | 9e-3 | 1e-3 | 2e-4 | 9e-6 | 2e-7 | – |
| (2,0,none) | (2,0,4) | 3e-3 | 7e-4 | 9e-5 | 7e-6 | 2e-7 | 2e-9 | 4e-12 |
| (2,0,none) | (2,0,none) | 3e-3 | 7e-4 | 8e-5 | 7e-6 | 2e-7 | 2e-9 | 4e-12 |

In 11 of 13 games the change stops at a finite cap, to rounding. In the last two it keeps falling and shows no clear stop.

**The free counter to the *weaker* attack causes the effect in this table.** All 13 games were solved again with the counter to the weaker attack costing 1, and again with that counter missing. Then *no* cap from 5 to 40 changes any value (largest change $2\cdot10^{-15}$, for the solver's lower and upper bound separately). This includes the last two rows, where the counter to the top attack is still free and unlimited.

**Without a weaker attack caps do matter near the cap.** Take one attack level. Each player has (2,0,1). Then $\delta_i\ge1$, but Theorem L does not apply, because there is no weaker attack. Changes against cap 90:

| cap | 4 | 6 | 8 | 10 | 20 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|---|---|
| largest change over all states | 1.7e-2 | 1.3e-2 | 1.1e-2 | 9.4e-3 | 5.3e-3 | 3.7e-3 | 2.8e-3 | 1.8e-3 |
| change at the state (3,2), runs 0 | 2.0e-3 | 6.0e-6 | 1.1e-8 | 1.1e-11 | – | – | – | – |

The largest change falls like $0.11/\text{cap}$ and shows no sign of stopping. It sits at states next to the cap. At a fixed small state it falls very fast. The reason is visible in the solutions: here players do charge in contested states. At stocks (20,20), where $P=\frac12$, the optimal mixture charges with probability 0.106. The one-level games (2,0,3) and (3,0,2), each against itself, behave in the same way, and so did 34 further one-level games in an audit.

This table can be made again with the solver of the repository: solve `Rule(cap, 1, 0, max_defence=1, attack_cost=(2,))` with `solve` from `src/model/exact.py` for each cap and for 90, and compare the win probabilities $(1+V)/2$. This was done for all entries. Those above $10^{-10}$ came out the same. The entry $10^{-11}$ came out as $10^{-12}$, and both are below what the solver certifies. The charge probability at (20,20) was 0.106 again.

**Conjecture.** *Let the assumptions of Theorem L hold, and let each player have $d_i\ge1$ or $K_i<\infty$. Then there is a finite cap, which depends on the rule, beyond which no value changes.* *Not proved.* The corollary of Theorem N does not give it, because it says nothing about states where $P$ is near 0 or 1. An earlier version of this file left out the first condition. That version is false in the computed one-level games above.

*Tests of the conjecture.* Two audits solved about 1,400 random draws of rules and found no counterexample. The condition is sufficient in the tests, not necessary: with a weaker counter of cost 1 the change also stops in the last two rows of the table.

*Does the change really stop, or only fall below rounding?* In eight games with top attacks of cost at most 7, followed at many caps, it stops abruptly. For (6,0,1) against (5,0,7) it is $5\cdot10^{-9}$ at cap 29 and $10^{-15}$ at cap 30. In another game it is $2\cdot10^{-5}$ at cap 16 and $2\cdot10^{-16}$ at cap 18.

The slowest cases have a top attack of cost 8 or 10, a player without a limit whose $D_T$ costs 1, and a free counter to the weaker attack. The audit had stopped at cap 44, where such games still changed, and had left them undecided. We followed four of them to caps between 72 and 106. The change falls by a factor of about 0.6 to 0.8 for each unit of cap, and in all four it reaches rounding between caps 60 and 100. In one the stop is clear ($3\cdot10^{-8}$ at cap 60, below $10^{-12}$ at cap 65). In the other three the change was already close to rounding, so a stop is plausible but not shown. In these games the last changes sit at states where the poorer player cannot quite pay for his top attack. They end near the cap at which the richer player can repeat his top attack until the other's counters run out (Lemma 2).

*A formula that failed.* This suggested the caps $M_i=c_i\bigl(1+\rho_j(c_j-1,0)\bigr)$, with $j$ the opponent of $i$ and $\rho_j$ from Lemma 2, as sufficient. In 71 random games 5 still changed at these caps, by up to 0.02. So the formula is wrong. All five were then followed with equal caps for both players. The changes stopped at caps between 10 and 16. No formula for the least sufficient cap is known.

In the 13 games of the first table, at cap 60, the solver's optimal mixtures never charged at a state to which Theorem N(i) applies.

### 7.5 No cap

All results of Sections 1 to 7 hold without a cap. The state space is then infinite. Theorem L gives $\overline P-\underline P\le2E(s)$. That the two are equal should follow from Martin's theorem on Blackwell games (`PROOFS.md`, Section 8), which was cited there from memory. Nothing here uses it.

---

## 8. Rules with a finite memory

A run of counters is one example of a memory. Others are a cooldown, a clip that has to be refilled, a clock, or a price that rises with repetition. This section treats all of them together. It gives limits, not error bounds.

### 8.1 Setting

$\mathcal M$ is a finite set of **memory states**. A state of the game is $(n,m,k)$ with $k\in\mathcal M$. Put $s=n+m$ and $z=n/s$ (the share). In memory $k$ the players have finite action sets $I(k)$ and $J(k)$. The pair $(i,j)$ gives a win of player 1 with probability $a$ and a win of player 2 with probability $b$. Otherwise it gives, with probability $\pi(\omega)$, an outcome $\omega=(D^1,D^2,k')$. Then play goes on from $(n-D^1,m-D^2,k')$. The numbers $a,b,\pi$ depend on $(k,i,j)$. The changes $D$ are integers with $|D|\le G$. A negative $D$ is an income.

*Legality.* An action is legal if the player's **own** stock covers its largest possible cost. In every memory each player has an action that is always legal. There are no caps.

For $p\in(0,1)$, $z\in[0,1]$ and $h:\mathcal M\to\mathbb R$ define matrices on $I(k)\times J(k)$:
$$T_k(p)=a(1-p)-bp,\qquad N_k(z)=\sum_\omega\pi(\omega)\bigl(-(1-z)D^1+zD^2\bigr),\qquad\Delta_kh=\sum_\omega\pi(\omega)\bigl(h(k')-h(k)\bigr).$$
$T_k(p)$ is the immediate gain, measured from $p$. $N_k(z)/s$ is the expected change of the share, to leading order. Let $\mathrm{val}$ be the value of a matrix game whose row player maximises. Put
$$\Gamma_k(p,z;h)=\lim_{\varepsilon\downarrow0}\frac1\varepsilon\,\mathrm{val}\bigl(T_k(p)+\varepsilon(N_k(z)+\Delta_kh)\bigr)\in[-\infty,\infty].$$
The function $h$ is a **corrector**: $h(k)/s$ is the small amount by which memory $k$ is better than another. Finally
$$H_-(p;z)=\sup_h\min_k\Gamma_k,\qquad H_+(p;z)=\inf_h\max_k\Gamma_k,$$
$$\rho_-(z)=\sup\{p:H_-(p;z)>0\},\qquad\rho_+(z)=\inf\{p:H_+(p;z)<0\}\qquad(\sup\varnothing=0,\ \inf\varnothing=1).$$

**Lemma 3 (proved as Lemma M2 in `GENERAL_THEOREM.md`, Section 3.2).** *The limit $\Gamma$ exists. It is $\pm\infty$ if $\mathrm{val}\,T_k(p)$ is positive or negative. If $\mathrm{val}\,T_k(p)=0$, it equals $\max_{x\in X^*_k}\min_{y\in Y^*_k}x'(N_k+\Delta_kh)y$, where $X^*_k,Y^*_k$ are the sets of optimal mixtures of $T_k(p)$.*

**Lemma 4 (proved).** *$H_\pm$ do not increase in $p$, and $\rho_-\le\rho_+$.*

*Proof.* Every entry of $T_k(p)$ has slope $-(a+b)\le0$ in $p$. This gives the first claim. Suppose $\rho_+(z)<\rho_-(z)$. Then there are $p<p'$ and $h,h'$ with $\Gamma_k(p,z;h)<0<\Gamma_k(p',z;h')$ for all $k$. Adding constants, let $h\ge0\ge h'$. For $V:\mathcal M\to\mathbb R$ put $\Phi_\varepsilon(V)_k=\mathrm{val}\bigl[a+\sum_\omega\pi V(k')+\varepsilon N_k(z)\bigr]$. This is monotone in $V$, and $\Phi_\varepsilon(V+\lambda)\le\Phi_\varepsilon(V)+\lambda$ for constants $\lambda\ge0$.
Let $U=p'+\varepsilon h'$ and $V=p+\varepsilon h$. The matrix of $\Phi_\varepsilon(U)_k-U(k)$ is $T_k(p')+\varepsilon(N_k+\Delta_kh')-\varepsilon(a+b)h'(k)$, and the last term is $\ge0$. So $\Phi_\varepsilon(U)>U$ for small $\varepsilon$. In the same way $\Phi_\varepsilon(V)<V$. Let $k$ maximise $U-V$, with maximum $\lambda>0$. Then $U(k)<\Phi_\varepsilon(U)_k\le\Phi_\varepsilon(V)_k+\lambda<V(k)+\lambda=U(k)$, a contradiction. $\square$

### 8.2 The theorem

**Theorem M (proved).** *(1) If $\rho_-$ is nondecreasing on $(0,1]$, then for every $z\in(0,1)$*
$$\liminf\ \min_k\underline P(n,m,k)\ \ge\ \rho_-(z-)\qquad\text{as }s\to\infty,\ n/s\to z.$$
*(2) If $\rho_+$ is nondecreasing on $[0,1)$, then along the same sequences $\limsup\max_k\overline P(n,m,k)\le\rho_+(z+)$.*

*Both hold for every worth $\nu$ of endless play. In (1) player 1 wins with the stated probability.*

**Corollary.** If both hypotheses hold and $\rho_-=\rho_+=\rho$ on $(0,1)$, both values tend to $\rho(z)$ from every starting memory, uniformly on compact sets of continuity points of $\rho$.

**When the hypotheses hold.** Suppose $D^1+D^2\ge0$ for every outcome that has positive probability when both players use mixtures from $X^*_k(p)$, $Y^*_k(p)$, for some $k$ and some $p$ with $\mathrm{val}\,T_k(p)=0$. In words: optimal play of the immediate clash never raises the total stock. Then $\rho_\pm$ are nondecreasing, because the derivative of $x'N_k(z)y$ in $z$ is the mean of $D^1+D^2$.

With one memory state this is Theorem G of `GENERAL_THEOREM.md`.

### 8.3 Proof of Theorem M

Exchanging the players turns $T,N,H_-,\rho_-(z)$ into $-T',-N',-H_+,1-\rho_+(1-z)$. So (2) follows from (1). We prove (1). The corrector depends on the share, and it need not do so continuously. We use finitely many correctors, each near one share, and join the pieces by a maximum.

**Step 1 (a curve).** Fix $z_1\in(0,1)$ and small $\tau,\eta,\varepsilon_0>0$ with $3\tau<z_1$. Let $r(z)=\rho_-(z-2\tau)$ for $2\tau<z\le1$ and $r(z)=0$ for $z\le2\tau$. Let $\varphi\ge0$ be smooth, supported in $(0,\tau)$, with integral 1, and put $g(z)=\int\varphi(v)r(z-v)\,dv-3\eta+\varepsilon_0(z-1)$. Then $g$ is smooth, $g'\ge\varepsilon_0$, $g\le r-3\eta\le1-3\eta$, and $g(z_1)\ge\rho_-(z_1-3\tau)-3\eta-\varepsilon_0$. The set $Z=\{g\ge0\}$ is compact and lies in $(2\tau,1]$.

**Step 2 (one corrector near one share).** Let $z_0\in Z$ and $p_0=g(z_0)+\eta$. Then $0<p_0\le\rho_-(z_0-2\tau)-2\eta<\rho_-(z_0)$, as $\rho_-$ is nondecreasing. So $H_-(p_0;z_0)>0$, and there are $h_0\le0$ and $\lambda_0\in(0,1]$ with $\Gamma_k(p_0,z_0;h_0)>\lambda_0$ for all $k$. So for all small $\varepsilon$ there are mixtures $x_{k,\varepsilon}$ of player 1 under which every column of $T_k(p_0)+\varepsilon(N_k(z_0)+\Delta_kh_0)$ is at least $\frac34\lambda_0\varepsilon$. The entries of $N_k(z)$ and $N_k(z_0)$ differ by at most $2G|z-z_0|$. So for $|z-z_0|\le r_0\le\lambda_0/(8G)$
$$\text{every column of }T_k(p_0)+\varepsilon(N_k(z)+\Delta_kh_0)\text{ is at least }\tfrac12\lambda_0\varepsilon\text{ under }x_{k,\varepsilon}.\tag{8.1}$$
Take $r_0$ also so small that $|g(z)-g(z_0)|\le\eta/2$ for these $z$ and $2\max|h_0|\sup|g''|\,r_0\le\lambda_0\varepsilon_0/32$.

**Step 3 (finitely many pieces).** Cover $Z$ by finitely many intervals $|z-z_l|<r_l/2$ with data $p_l,h_l,\lambda_l$. For small $\mu>0$ put $g_l(z)=g(z)-\mu(z-z_l)^2/r_l^2$. Then $g_l\ge g-\mu/4$ for $|z-z_l|\le r_l/2$, and $g_l\le g-\mu$ for $|z-z_l|\ge r_l$. Take $\mu$ so small that $g_l'\ge\varepsilon_0/2$ and $4\mu\max|h_l|/r_l\le\varepsilon_0\min_l\lambda_l/32$. Let $\sigma_l=g'(z_l)$ and
$$f_l(n,m,k)=g_l\Bigl(\frac ns\Bigr)+\frac{\sigma_lh_l(k)}s-\Bigl(\frac{s_0}s\Bigr)^{\vartheta},\qquad W=\max\bigl(0,\max_lf_l\bigr),$$
with $W=1$ after a win and $W=0$ after a loss. Put $W=0$ also when $s\le s_0$, which covers $s=0$ and agrees with the formula everywhere else. The constants $\vartheta\in(0,1]$ and then $s_0$ are chosen in Step 4. As $h_l\le0$ and $g<1$, we have $W<1$ before the end, and $W>0$ forces $s>s_0$.

**Step 4 (gain in one round).** Let $W=f_l=w>0$, with $l$ a maximiser. Then $g(z)>0$, so $z\in Z$ and $|z-z_{l'}|<r_{l'}/2$ for some $l'$. From $f_l\ge f_{l'}$ we get $g_l(z)\ge g(z)-\mu/4-O(1/s)>g(z)-\mu$ for large $s_0$. So $|z-z_l|<r_l$. Also $n>2\tau s_0$ is large, so all actions in $I(k)$ are legal. Player 2 may lack actions, which only removes columns.

Since $w\le g(z)\le g(z_l)+\eta/2<p_l$, we have $T_k(w)\ge T_k(p_l)$ entry by entry. If the round goes on, the share changes by $\delta/s'$ with $\delta=-(1-z)D^1+zD^2$, and
$$f_l(\text{next})-f_l\ \ge\ \frac1s\bigl[g_l'(z)\,\delta+\sigma_l(h_l(k')-h_l(k))\bigr]-\frac{C_1}{s^2}-\frac{4G\vartheta}s,$$
where $C_1$ does not depend on $\vartheta$ or $s_0$. Replacing $\sigma_l$ by $g_l'(z)$ in the bracket costs at most $\lambda_l\varepsilon_0/16$, by the choice of $r_l$ and $\mu$. Let player 1 use $x_{k,\varepsilon}$ with $\varepsilon=g_l'(z)/s$. As $W(\text{next})\ge f_l(\text{next})$, (8.1) gives against every action of player 2
$$\mathbb E\,W(\text{next})-W\ \ge\ \frac{\lambda_l\varepsilon_0}{4s}-\frac{\lambda_l\varepsilon_0}{16s}-\frac{C_1}{s^2}-\frac{4G\vartheta}s.$$
Choose $\vartheta$ small and then $s_0$ large. The right side is at least $\gamma/s$ with some $\gamma>0$.

**Step 5 (conclusion).** Where $W=0$ player 1 plays an always-legal action. So $W$ is a submartingale with values in $[0,1]$. The expected sum of $\gamma/s_t$ over the rounds with $W>0$ is at most 1. But $s_t\le s_{\rm start}+2Gt$, so this sum is infinite on every endless play with $W>0$ from some round on. Such plays have probability 0, and $\lim W=0$ on almost every endless play. So player 1 wins with probability at least $W(\text{start})$. For $n/s\to z_1$ this gives $\liminf W\ge g(z_1)-\mu/4$ from every starting memory. Let $\mu,\eta,\varepsilon_0,\tau\to0$. $\square$

### 8.4 What $H$ is: an average cost on the memory

Let $\mathrm{val}\,T_k(p)=0$ for all $k$. Define a finite game $\mathcal A(p,z)$ on $\mathcal M$: in memory $k$ the players choose $x\in X^*_k$ and $y\in Y^*_k$, player 1 receives $x'N_k(z)y$, and the memory moves by the outcome probabilities. (With the probability that the round would have ended the game, it stays at $k$.)

**Lemma 5 (proved, with one cited fact).** *$H_-(p;z)$ is the smallest and $H_+(p;z)$ the largest long-run average value of $\mathcal A(p,z)$ over the starting memories.*

*Proof.* Let $\Phi(h)_k=\Gamma_k(p,z;h)+h(k)$. By Lemma 3 this is the one-round operator of $\mathcal A$. It is monotone, and $\Phi(h+\lambda)=\Phi(h)+\lambda$. For $\lambda\in(0,1)$ let $w_\lambda$ solve $w=\Phi((1-\lambda)w)$. Then $\lambda w_\lambda$ is the discounted value. With $h=(1-\lambda)w_\lambda$ we get $\Phi(h)-h=\lambda w_\lambda$, so $H_-\ge\min_k\lambda w_\lambda(k)$ for every $\lambda$.
Conversely let $\Phi(h)\ge h+\beta$ with $\beta>0$. (Otherwise first add a constant to the payoff.) Put $r=\beta/\lambda-\max|h|$, which is positive for small $\lambda$. Then $\Phi((1-\lambda)(h+r))\ge\Phi(h)-\lambda\max|h|+(1-\lambda)r\ge h+r$. So $w_\lambda\ge h+r$, and $\lambda w_\lambda\ge\beta-2\lambda\max|h|$. Hence $\min_k\lambda w_\lambda\to H_-$ as $\lambda\to0$. The same holds for $H_+$. That $\lim\lambda w_\lambda$ is the long-run average value is a classical result (Bewley and Kohlberg 1976; Mertens and Neyman 1981), cited here from memory. $\square$

The theorem itself does not use this lemma. In particular **no exact corrector is needed**. One may not exist, for example when the average value depends on the starting memory.

### 8.5 Rules in which each player drives his own memory

**Corollary 6 (proved).** *Let the memory be a pair $(k_1,k_2)$. Take the hand game with $L\ge2$ levels, where $T$ is always legal, $D_T$ stops only $T$, and each player always has a weaker attack. Let player $i$'s costs for $T$ and $D_T$, the availability of $D_T$ to him, and his next memory after $T$ or $D_T$ depend only on $k_i$ and his own action, with costs $\ge0$. Let $\sigma_i(a)$ be the least long-run average cost player $i$ can reach if he plays $T$ with probability at least $a$ in every round and $D_T$ otherwise, where it is available. Let it not depend on the starting memory. Then $H_-=H_+=z\,\sigma_2(1-p)-(1-z)\,\sigma_1(p)$. If, for every $z\in(0,1)$, this is continuous and strictly decreasing in $p$, both values tend to the solution of*
$$\frac nm=\frac{\sigma_1(P)}{\sigma_2(1-P)},\qquad\text{clipped to }[0,1].$$
*If it does not depend on $p$, the limit is 1 where it is positive and 0 where it is negative.* **The two players may have different memory rules.** Each rule enters only through its own $\sigma_i$.

*Proof.* Against $T$ only $T$ and $D_T$ do not lose. Against the opponent's weaker attack a mixture with weight $X$ on $T$ and $1-X$ on $D_T$ gains $X(1-p)-(1-X)p=X-p$. Against everything else it gains at least 0. So $X^*_k$ is the set of mixtures of $T$ and $D_T$ with weight at least $p$ on $T$ (only $T$, if $D_T$ is not available). The same holds for player 2 with $1-p$. Hence $\mathrm{val}\,T_k(p)=0$, and nobody wins under these mixtures.
Each player now faces a finite Markov decision problem with a constant optimal average cost. So there are functions $b_i$ with $\sigma_i+b_i(k_i)=\min\bigl[\text{cost}+\mathbb E\,b_i(k_i')\bigr]$. Put $h=-(1-z)b_1+zb_2$. In $x'(N_k+\Delta_kh)y$ the parts of the two players separate, and $\Gamma_k=z\sigma_2-(1-z)\sigma_1$ for every $k$. So $H_-\ge$ this number $\ge H_+$. Also $H_-\le H_+$: for any $h,h'$ let $k$ maximise $h-h'$, then $\Gamma_k(\cdot;h)\le\Gamma_k(\cdot;h')$. Costs are non-negative, so $\rho_\pm$ are nondecreasing. Theorem M applies. $\square$

**Counter limits again.** Here $k_i=j_i$. By Lemma 1(ii), $b=u$ solves $S+u(j)=a\,(c+u(0))+(1-a)(d+u(j+1))$, and $S+u(K)=c+u(0)$. Attacking more often than $a$ is not cheaper, because $c-d-u(j+1)=\theta(j)\ge0$ (add the two equations in Lemma 1(iii)). So $\sigma_i=S_i$, and Corollary 6 gives **the limit in Theorem L by a second route**, for legality by own stock. Theorem L is stronger: it has an error bound up to the ends, and it covers caps.

**Other rules (proved, by Corollary 6 or by Lemma 5).** Here $e=\min(c,d)$, for the player who has the rule.

| Rule for one player | His $\sigma(a)$ |
|---|---|
| at most $K$ counters in a row | $S(a)$ of Section 1.2 |
| no counter in every $r$-th round | $\bigl[(r-1)(ca+e(1-a))+c\bigr]/r$ |
| at most $B<\infty$ counters in the whole game | $c$, whatever the counters cost and however large $B$ is |
| a clip of $B$ counters, and each top attack puts $r$ back | least average cost of that decision problem (a small linear program) |
| repeated top attacks or counters cost more | the same, with that rule's costs |
| cooldown on weaker attacks; a limit on charging, with a free action that is always legal; no counter right after a charge | $ca+e(1-a)$, as without the rule |

*Reasons.* Row 2: in the closed round he must attack. Row 3: finitely many counters do not change a long-run average. So a finite stock of counters on both sides gives winner-takes-all at $n/c_1=m/c_2$. Last row: optimal mixtures of the clash never charge and never use a weaker attack. So in $\mathcal A(p,z)$ the memory returns to its rest state after boundedly many rounds and stays there. In every memory both players can still play $T$, so $\mathrm{val}\,T_k(p)=0$, and optimal mixtures use only $T$ and $D_T$. So Lemma 5 applies and gives the average of the rest state from every memory.

**If a weaker attack is missing (proved, for legality by own stock, jumps excepted).** The bound "$T$ with probability at least $p$" exists only because the opponent has a weaker attack that $D_T$ does not stop. If player 2 has none, player 1 may attack as rarely as he likes, and $S_1(P)$ is replaced by the constant $S_1(0)=(c_1+K_1e_1)/(K_1+1)$, or $e_1$ without a limit. The same holds with the players exchanged. This follows as above, with $a=0$ in Lemma 1. Three cases:

* *Neither player has one*, and not $S_1(0)=S_2(0)=0$. The limit is winner-takes-all with the jump at $n/m=S_1(0)/S_2(0)$. One attack level with a finite limit is of this kind. `MECHANISM.md`, Section 9.8, has this as a computed remark.
* *Only player 1 has one.* The equation is $n/m=S_1(0)/S_2(1-P)$, clipped. If $S_2$ is constant too, the limit jumps at that point.
* *Only player 1 has one, and both counters are free and without limit.* Then $S_1(0)=0$ and $H=z\,c_2(1-p)>0$, so $P\to1$ at every share $0<z<1$, **without any energy cap**. `MECHANISM.md`, Theorem LK, lists this case as open without a cap.

*The last case written out, with or without the rule that $D_T$ needs an opponent who can pay for $T$.* There is one memory state, and $\rho_-=1$ on $(0,1]$. Use Section 8.3 with one piece, $W=\max(0,g(z)-(s_0/s)^\vartheta)$, and let $w=W>0$. Recall $g\le1-3\eta$. Gains are changes of the mean of $W$, up to terms $O(1/s^2)$ and $4G\vartheta/s$.

* If $m\ge c_2$, player 1 plays $T$ with probability $B/s$, his weaker attack with probability $\lambda/s$ where $\lambda=g'(z)\,z\,c_2$, and $D_T$ otherwise. Against $T$ the gain is at least $(g'zc_2-w\lambda)/s=(1-w)\lambda/s$, because player 2 pays $c_2$. Against $D_T$ it is $(1-w)\lambda/s$, because the weaker attack wins. Against a charge or anything else $T$ wins, and the gain is at least $\bigl((1-w)B-w\lambda-g'zg_2\bigr)/s$, where $g_2$ is the size of a charge. This is positive for large $B$.
* If $m<c_2$, player 2 cannot play $T$. Player 1 plays his weaker attack with probability $1/s$ and $T$ otherwise. Against $D_T$ the weaker attack gains at least $3\eta/s$. The stopped top attack costs only $O(1/s^2)$, because $1-z<c_2/s$. Against anything else $T$ wins.

So the gain is at least $\gamma/s$ in every column, and Step 5 applies. For fixed $n$ the question stays open. *Computed check, for legality by own stock* (`memory/one_bluff.py`): for attack costs (2,2), (2,5) and (5,2), lower bounds on $P$ at share 0.1 are .94, .98 and .88 at $s=240$ and rise with $s$.

*Convergence is slow here (computed).* The rate of Theorem L does not carry over. Two games with one weaker attack, of cost 1, were solved without a cap, for legality by own stock. (States with $s>600$ were left at the bounds 0 and 1. The two bounds then differed by at most .001 at the stocks shown.) Each player is written (top attack cost, cost of $D_T$, limit), and the counter to the weaker attack costs 1. The table gives the largest error of the limit over shares .1 to .9 and all runs.

| Player 1 | Player 2 | $s=40$ | 80 | 160 | 320 | 560 |
|---|---|---|---|---|---|---|
| (4,3,6), no weaker attack | (3,1,2), has one | .528 | .493 | .439 | .401 | .347 |
| (3,1,2), has one | (3,1,2), no weaker attack | .347 | .309 | .263 | .215 | .179 |

The error falls more slowly than $1/\sqrt s$ at these sizes. It is largest at the edge of the region where the limit is 0 or 1. In the first game the limit at share .65 is 0, but the solved values at $s=320$ are still between .37 and .40. Away from the edge the error is much smaller: its mean over the shares was .018 and .014 at $s=560$. So near the edge these limits are no guide at stocks that a solver can reach.

If neither player has a weaker attack and $S_1(0)=S_2(0)=0$, the theorem says nothing. Then both can counter for ever for free.

### 8.6 When the stocks stop mattering

If $\mathrm{val}\,T_k(p)\ne0$ for some $k$, the clash itself favours one player in that memory. For $V:\mathcal M\to[0,1]$ let $\Psi(V)_k=\mathrm{val}\bigl[a+\sum_\omega\pi V(k')\bigr]$. This is one round of the game with unlimited stocks. Let $v_0=\lim_t\Psi^t(0)$ and $v_1=\lim_t\Psi^t(1)$.

**Theorem D (proved).** *If $\min(n,m)\ge G(t+1)$, then $\Psi^t(0)(k)\le\underline P(n,m,k)\le\overline P(n,m,k)\le\Psi^t(1)(k)$. So if $v_0=v_1$, both values tend to $v_0(k)$ when both stocks tend to infinity, whatever the share and whatever the costs.*

*Proof.* In the first $t$ rounds every action is legal. $\Psi^t(0)$ is the value of the $t$-round game in which unfinished play counts 0, and player 1 can secure it. The upper bound is the same for player 2. $\square$

**Corollary 7 (a one-sided cooldown loses, proved).** *Take the hand game with $L\ge2$. After a top attack player 1 may not use his top attack for $r\ge1$ rounds. Player 2 has no such rule. Then player 1's win probability tends to 0 as both stocks grow, at every share, for every $r$ and all costs.*

*Proof.* Let $V=v_1$, a fixed point of $\Psi$, and suppose $v=\max V>0$. Let $w$ be the attack of level $L-1$.

*Player 1 is cooling.* Player 2 plays $T$ and $w$ with probability $\frac12$ each. No action open to player 1 beats either of them, and none survives both. So $V\le v/2$, and the maximum $v$ is reached when he is free.

*Player 1 is free.* Player 2 plays $T$ with probability $1-\frac v2$, $w$ with probability $\frac v4$ and $D_T$ with probability $\frac v4$. Then $D_T$ gives player 1 at most $(1-\frac v4)v$. $T$ gives at most $\frac v4+(1-\frac v4)\frac v2\le\frac34v$, because he is cooling afterwards. A lower attack, a charge or another counter loses to $T$ and gives at most $\frac v2$. All are below $v$, a contradiction. So $v_1=0$. $\square$

Again the length of the cooldown does not matter. One round is enough. If both players have the same cooldown, the limit is $\frac12$ when both are free, at every share. This was computed for lengths 1, 2 and 3 only.

---

## 9. Computed evidence

These checks look for errors. They are not part of the proofs.

### 9.1 Checks of the proof of Theorem L

| Check | Script | Result |
|---|---|---|
| Lemma 1 and the bound $f(a)-a\le1/(K+1)$, exact fractions, $K\le14$, 47 values of $a$. Written from this text | `check_lemmas.py` | 173,054 checks, no failure. The bounds in (v) and (vi) are reached |
| Lemma 2(a) and the bound on $\rho_2S_2^0$, against dynamic programming | `check_rho.py` | 25,200 states, no failure |
| Each step of Sections 4 and 5 by itself: (E1) to (E4), $\lvert X\rvert\le3C^2$, (5.1), the shift in (5.2), (5.3). Stated constants, 80 digits | `check_steps.py` | 4,000 states for each version, no violation. All bounds leave room |
| The final column inequality at the stated constants. Random costs, limits (up to $10^{13}$ in version U, or none), runs and stocks | `check_stated.py` | 51,288 states and 86,596 columns in the stored run, no violation. The script stops after a set time and not after a set number of states, so these counts depend on the machine. An earlier run with other seeds had 63,613 states, also none |
| Wrong strategies must fail | `mutants.py` | Correct: 0 of 300 states violate. Weaker attack that ignores the opponent's run: 211. No corrector for player 1: 70, for player 2: 204. No weaker attack: 221. No growing penalty: 224 |

At the stated constants the second-order errors are tiny. So the last two checks test the identities, not the sharpness of the constants.

*Smaller constants* (`practical.py`). Take $\psi=k(2+\log x)$ and all states with $s\le240$ in 14 games ($s\le120$ in two of them). Every column holds from a least $k$ on, which was between about 3 and 28. The proof uses more than $10^6$. In most of these games the least $k$ still rises with $s$.

*Growth with the limit* (`needed.py`). For attack cost 2, free counters and equal limits, the least $k$ at stocks near $10^{14}$ is 8, 12.4, 11.7, 11.7, 15.3, 24, 42, 71.5 for $K=1,2,4,8,16,32,64,128$, and 4 without a limit. So for this strategy the factor $\bar K$ looks real. Whether the true error grows with $K$ is not known.

### 9.2 The frozen test of the law

The test in `PREREGISTRATION_LIMITS.md` was committed to git before any run on its settings. (The commit time comes from the local clock, so this order is self-reported.) Its results are in `limit_test/RESULTS.md`. In 24 of 24 settings (23 different cases) the error fell at both doublings of the stock, and the median ratio $E(160)/E(80)$ was 0.529. So the rule for "supported" was met. One setting had the ratio 0.921, which also meets the rule for "falsified as stated". **The frozen test therefore did not end cleanly, and this file does not change that verdict.** If Theorem L is right, the error tends to 0 in all 24 settings, and the condition "one ratio above 0.9" was too sharp for a largest error that falls unevenly. In that setting the error at stocks 40 to 640 was .138, .063, .058, .020, .011.

Over all 24 settings and stocks 40 to 640, $E\cdot s/(1+\log s)$ was at most 5.3. The error itself was still up to 0.11 at stock 320 and 0.059 at 640. At small stocks the law is a rough guide only.

### 9.3 Rules with memory

The solver `memory/mem.c` has no cap. It returns a lower and an upper bound at every state. The predictions come from small linear programs. Rules, predictions and the decision rule were hashed before solving, by the same agent (`memory/FROZEN.sha`). For this file the 39 settings were solved again, and the errors were identical.

*Thirteen memory rules, 39 settings, all numbers drawn at random.* 38 were supported, 1 was open and 0 failed. The law that ignores memory, scored the same way, had 11 supported, 6 open and 22 failed. For 9 of its 11 the two laws are the same. "Supported" means that the error falls as the rule demands, not that it is small. At $s=120$ the error was up to .16, and up to .33 for the one-sided cooldown.

*Sixteen random memory tables*, in which costs, next memory and availability depend on both actions: 13 were supported, 2 open, 1 failed. The failure (table 14) is a case with $\rho_-<\rho_+$, where Theorem M gives two bounds and the score used their midpoint. At share 0.6 the bounds are .833 and 1. The solved values are 1.000 from one starting memory and .832 and .846 from the others. **So the limit appears to depend on the starting memory there.** This is computed, not proved.

*The one-round inequality of Section 8.3* held at 15,835 sampled states of these tables (`memory/key.py`). A first version of this check reported 5 violations. They came from sampling shares too far from $z_l$, which Step 2 excludes. Its output is kept in `memory/key.out`.

---

## 10. What is open

1. **Review.** A mathematician should check Sections 3 to 6 first, then Section 8.3. The hardest places are Lemma 1(v) and (vi), the claim (5.2), and the case $y=e_1=0$ in Section 5.2.
2. **The true size of the error.** Is $\log s$ needed? Does the error grow with $K$? The constants in Theorem L are far too large for stocks that a solver can reach. At those stocks the support for the law is computation.
3. **An exact cap.** The conjecture in Section 7.4, which needs the assumptions of Theorem L. If it is true, find a formula for the least sufficient cap. One guess was tested and failed. What happens without a weaker attack is open too.
4. **Memory rules: rate and caps.** Theorem M gives no rate, and it covers neither caps nor legality that depends on the opponent's stock. An argument for the error $O(\log s/s)$ away from the ends, under extra conditions, exists in draft. It was not worked through again and is not claimed here.
5. **Limits that depend on the starting memory**, as in table 14. Theorem M gives only the bounds $\rho_-$ and $\rho_+$.
6. **Between Theorems M and D.** Rules where $v_0<v_1$ but the fixed points of $\Psi$ are not constant in the memory. Also predicted curves that decrease somewhere, and cases where $H=0$ on an interval of $p$.
7. **Earlier work.** Everett's recursive games, work on Shapley operators by Akian, Gaubert and Hochart, and results on games with a fast and a slow state are close to Section 8. They were not read in full. No claim of novelty is made.

## 11. Files

`limits_check/` holds the scripts and their outputs (`.txt`). Run them in a copy of the repository from that folder, with `OMP_NUM_THREADS=1`. Each takes from seconds to about eight minutes. The last argument of `check_stated.py` is its running time in seconds. On a slower or busier machine it checks fewer states, so only "no violation" can be compared.

```
python check_lemmas.py; python check_rho.py; python mutants.py; python needed.py
python check_steps.py L 1 4000; python check_steps.py U 2 4000
python check_stated.py log 201 60; python check_stated.py sqrt 202 60
python practical.py 0 2; python practical.py 1 2
(cd ../limit_test && cc -O3 -march=native -shared -fPIC -o solve.so solve.c -lm) && python caps.py 0 1
cd memory && cc -O3 -shared -fPIC -o mem.so mem.c -lm
shasum -c FROZEN.sha            # the two lines with dates are reported as badly formatted
python run.py 0 2; python run.py 1 2; python score.py
python rand.py solve 0 2; python rand.py solve 1 2; python key.py; python one_bluff.py
python jumps.py; python classes.py; python fastcheck.py
```

`kl.py` holds the function and strategy of Section 4. `memory/core.py` holds the predictor and the interface to the solver, `memory/rules.py` the 13 rules, and `memory/RULE.txt` the decision rule.

## 12. Record of the audits and of the changes

Three audits were made, by AI agents that had not written the file. Each wrote its own code.

**What the first two audits covered.** Both read the proof of Theorem L (Sections 3 to 6), Theorem Cap and its corollary, Theorem N(i) and Corollaries 3 and 7 step by step. One also did so for the proofs of Section 8. They found no gap in these proofs, apart from the consequence drawn from Theorem N (below). Lemmas 1 and 2 were checked in exact fractions and against dynamic programming, with no failure. The one-round inequality held at the stated constants in all columns tested, about 45,000 in one audit and 171,000 in the other. Deliberately wrong strategies failed the same test. The limit law was compared with 51 more solved games. The error fell at the last doubling in all of them.

**The third audit.** It read the file after the changes in the first table below. It derived Theorems L, L0, Cap, N, M and D again step by step, with Lemmas 0, 1, 2, 4, 5 and S, Section 7.2, Corollaries 3, 6 and 7 and the corollaries of Theorems Cap and N. It found no gap. So the parts marked "new" below have been audited once. With code of its own it tested the one-round inequality at the stated constants at 502 states (784 columns), without a violation. Only 8 of these states had $m<c_2$, so that case rests mainly on the check by hand. It also tested Lemma S and Theorem N on 12 small games, which is a weak test. It asked for six small corrections, listed in the second table.

**What was not audited.** Lemma 3 was accepted from `GENERAL_THEOREM.md` by all audits. The second audit did not check the proof of Theorem M line by line. The third did not compute the tables of Sections 7.4, 8.5 and 9 again. The audits did not run the frozen memory settings of Section 9.3 or the numbers of `needed.py` and `practical.py` again. No human has checked anything here.

**What was changed after the first two audits.**

| Where | Before | Now |
|---|---|---|
| 7.4, conjecture | had no condition on weaker attacks. **False as written** (computed counterexample with one attack level) | assumes Theorem L's conditions. The counterexample is shown |
| 7.4, first table | did not say that the counter to the weaker attack costs $d_i$, and blamed the free counter to the top attack | setting stated. The free counter to the weaker attack is named as the cause, from 13 games solved again |
| 7.3, consequence of Theorem N | was claimed under Theorem L's conditions, but did not follow when $\delta_2=0$ and player 1 has no weaker attack (or the mirror case) | gap closed by a new proof: Lemma S, Theorem N(ii) and the corollary of Theorem N (all new) |
| 7.3, where income can matter | stated as a consequence | marked as not proved |
| 7.2 | claimed for every start | claimed for starts with $n_i<(K_i+1-j_i)d$, which includes every start with run 0. In 338 random games the values were equal at all 3,315 such pairs of stock and run, and different at 153 of 944 others |
| 7.1, not covered | said that values near equal floors can depend on the cap | says that this is not known |
| 8.5, missing weaker attack | gave limits without saying how slow they are | table of errors added |
| 1.1 | said that the proof uses two facts about runs | three facts. The third is that $D_T$ raises the run by exactly 1 |
| 1.4 | could be read as one strategy that reaches the better of both bounds everywhere | says that each bound has its own strategy |

The statement and the proof of Theorem L did not change.

**What was changed after the third audit.** These are the six corrections it asked for. No result changed.

| Where | Change |
|---|---|
| Summary table, Section 12 | the record of the audits was brought up to date |
| 1.4, definition of $C$ | $a_i$ is left out if player $i$ has no weaker attack |
| 8.1, Lemma 3 | names the lemma of `GENERAL_THEOREM.md` that it repeats (Lemma M2) |
| 8.3, Step 3 | $W=0$ when $s\le s_0$, so that $W$ is defined at $s=0$ |
| 8.5, Corollary 6 | the condition on $\sigma_i$ is asked for every $z\in(0,1)$ |
| 8.5, table of other rules, last row | says why Lemma 5 applies there |

Two AI referees later read the article together with this file and asked for the notes on the one-level table (7.4), on `check_stated.py` and on the commit time (9.2). These notes, and the text of the six corrections, have not been read by a further reviewer.

**Files.** The scripts of the audits and of this revision are not in `limits_check/`. This concerns the second solution of the 13 games, the one-level games except the table in Section 7.4, the slow games, the failed formula, the checks of Lemma S, Theorem N(ii) and Section 7.2, and the table in Section 8.5. These numbers cannot yet be reproduced from the repository. This revision reused the solver of the second audit, which is separate from the solver of `limit_test/`. So its numbers are not a third independent check. For the one-level game (2,0,1) the solution at cap 10 was also put into a one-round equation written anew, and it fitted to $2\cdot10^{-16}$.
