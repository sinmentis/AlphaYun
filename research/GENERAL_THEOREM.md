# A limit theorem for finite rule tables

`PROOFS.md` treats one family of games: Charge, ordered attacks, and counters that stop only the attack they name. This file asks what
survives when the rules are an arbitrary finite table. The answer is one theorem (Theorem G). It turns the rule table into a small linear
program. The sign of that program defines a predicted curve. If this curve is nondecreasing and unambiguous (Section 2.1), it is the limiting win probability.

**Labels.** *Proved* means that a complete argument is written in this file. *Computed* means a numerical result for the listed cases only.
*Conjectured* means neither.

**Numbering.** Lemmas on matrix games and monotonicity are M1 to M3. Corollaries of Theorem G are G0 to G6.

| Statement | Label | Where |
|---|---|---|
| Theorem G: bounds on the limiting win probability for finite rule tables | proved | Sections 2, 3 |
| Lemma M3: when the monotonicity hypothesis holds | proved | Section 4 |
| The limit in Theorem 2 of `PROOFS.md` (called C2), without its error bound | proved again, by another route | Section 5 |
| Hit chances, leaky counters, income while defending, no bluff, decisive clash: limits for shares strictly between 0 and 1, away from jumps | proved | Section 6 |
| Tests on 20 deliberate rule changes and 32 random tables | computed: 26 supported, 19 open, 7 failed | Section 7 |
| Two resources per player | conjectured | Section 8 |
| Tables with a decreasing predicted curve: capped games | computed, with exact certificates for most | Section 9 |
| The same tables without a cap | conjectured | Section 9 |

**How far the proofs were checked.** All proofs here were written and checked by AI systems only. No human expert has checked them, and one should.

* A first AI referee went through the main argument (Sections 3.3 to 3.7) line by line, found no gap, and re-derived the corollaries. That referee asked for the affordability step (Section 5.3) to be written out.
* A second AI audit read the file after Sections 5.3 and 9.2 had been added. It covered Sections 3, 5.3 and 9.2 and found no gap in the proofs. It did find one corollary with a missing hypothesis (G6(a)) and several incomplete or misleading statements.
* The file was then repaired. Section 11 lists the changes. The repaired passages have not been audited again.

**Novelty is not established.** Later papers credit the derivative of the value of a matrix game to Mills (1956), and Attia, Oliu-Barton and Saona (2025) treat stochastic games; neither was read. The tools are standard: the derivative of the value of a matrix game, a smoothed comparison function, and a
bounded submartingale. We are not aware of this theorem in the literature, but no dedicated search was made for it. The special curves are not new as formulas. The share $n/(n+m)$ is the win probability
in other games, among them the noisy duel with equal accuracies, stake-governed tug-of-war (Fu, Hammond and Pete) and fair two-person red-and-black. For equal costs the C2 curve is the relative-difference contest function of Bevia and Corchon. Fox and Kimeldorf (1969, 1970), Kimeldorf and Lang (1977, 1978)
and Karlin (1959) were not read in full, so earlier asymptotic results of this kind for duels cannot be excluded.

---

## 1. Setting

Player 1 holds a stock $n$, player 2 a stock $m$, both non-negative integers without an upper limit. In each round player 1 picks an action $i$ from a
finite set $I$, and player 2 at the same time picks $j$ from a finite set $J$. A **rule table** says what the pair $(i,j)$ does:

* player 1 wins at once with probability $a_{ij}$;
* player 2 wins at once with probability $b_{ij}$;
* otherwise, with probability $S_{ij}=1-a_{ij}-b_{ij}$, play goes on from the stocks $(n-D^1_{ij},\,m-D^2_{ij})$.

The changes $D^1_{ij},D^2_{ij}$ are integers with $|D|\le G$. A negative change is an income.

**Legality.** Action $i$ is legal if and only if $n\ge r_i:=\max(0,\max_jD^1_{ij})$, so the stock covers the largest possible cost. The same holds for player 2.

**Standing requirement.** Each player has at least one action with $r=0$. In the hand game this is Charge. Without this requirement a player
with an empty stock may have no move, and the game is undefined.

**Payoff.** Player 1 gets 1 for a win and 0 for a loss. Endless play pays him a fixed number $\kappa\in[0,1]$. Strategies may be random and may depend
on the whole history. $\underline P(n,m)$ and $\overline P(n,m)$ are the lower and upper values, as in `PROOFS.md`, Section 1.2. We do not assume that they agree.

**Notation.** The total is $s=n+m$ and the share is $z=n/s$. Vectors $x$ and $y$ are mixed actions (probabilities on $I$ and $J$), $x'$ is a transpose, and
$|\ell|$ is the sum of the entries of a non-negative vector. $\mathrm{val}$ is the value of a matrix game in which the row player maximises.

---

## 2. Statement

### 2.1 Two matrices and one number

Suppose a state is worth $p\in(0,1)$ to player 1. For a share $z\in[0,1]$ put

$$T(p)_{ij}=a_{ij}(1-p)-b_{ij}\,p,\qquad N(z)_{ij}=S_{ij}\bigl(-(1-z)D^1_{ij}+zD^2_{ij}\bigr).$$

$T(p)$ is the expected gain, measured from $p$, that comes from games ending in this round. $N(z)/s$ is, to leading order, the expected change of the share.
Indeed, if the stocks change to $n-D^1$ and $m-D^2$ and the new total is $s'$, then exactly

$$\frac{n-D^1}{s'}-\frac ns=\frac{-(1-z)D^1+zD^2}{s'} .$$

An immediate win or loss counts at order 1, a change of share only at order $1/s$. This leads to

$$H(p;z)=\lim_{\varepsilon\downarrow0}\frac{\mathrm{val}\,(T(p)+\varepsilon N(z))}{\varepsilon}\in[-\infty,+\infty].$$

The limit is $+\infty$ if $\mathrm{val}\,T(p)>0$ and $-\infty$ if $\mathrm{val}\,T(p)<0$. If $\mathrm{val}\,T(p)=0$ it is finite (Lemma M2). Define

$$\rho_-(z)=\sup\{p\in(0,1):H(p;z)>0\},\qquad \rho_+(z)=\inf\{p\in(0,1):H(p;z)<0\},$$

with $\sup\varnothing=0$ and $\inf\varnothing=1$. $H$ does not increase in $p$ (Section 3.1), so $\rho_-\le\rho_+$. We call $\rho_\pm$ the **predicted curve**.

### 2.2 The theorem

**Theorem G (proved).**

*Part 1.* If $\rho_-$ is nondecreasing on $(0,1]$, the endpoint 1 included, then for every $z\in(0,1)$

$$\liminf\ \underline P(n,m)\ \ge\ \rho_-(z-)\qquad\text{as } n+m\to\infty,\ \frac n{n+m}\to z .$$

*Part 2.* If $\rho_+$ is nondecreasing on $[0,1)$, the endpoint 0 included, then for every $z\in(0,1)$

$$\limsup\ \overline P(n,m)\ \le\ \rho_+(z+)\qquad\text{along the same sequences.}$$

Here $\rho_-(z-)$ and $\rho_+(z+)$ are one-sided limits. Both statements hold for every score $\kappa\in[0,1]$ of endless play. More precisely, in part 1 player 1 can *win* with
the stated probability, so the bound holds even if endless play counts as a loss for him.

**Corollary G0 (proved).** Let both hypotheses hold and let $\rho_-=\rho_+=\rho$ on $(0,1)$. Then $\underline P$ and $\overline P$ both tend to $\rho(z)$ at every share $z\in(0,1)$ where
$\rho$ is continuous, uniformly on every compact set of such shares.

*Proof.* The pointwise claim is Theorem G. If uniformity failed on a compact set $K$ of continuity points, there would be states with $s\to\infty$, shares in $K$ and an error
of at least some $\delta>0$. A subsequence of the shares converges to a point of $K$, which contradicts the pointwise claim. $\square$

**In words.** Take a state worth $p$ with $\mathrm{val}\,T(p)=0$. To leading order both players restrict themselves to mixtures that are optimal for the immediate clash $T(p)$. Among these they fight over the share. There are three ways in which the curve gets its value:

* *Balance.* $H(p;z)=0$ at some $p$ strictly between 0 and 1. Then the expected change of the share is zero, to leading order, so both stocks change in the same proportion on average. C2 between its clipping points is of this kind.
* *Clipping.* $H(p;z)$ has the same sign for every $p$. One player gains share whatever the state is worth, and the curve is 1 or 0.
* *A jump.* $H$ passes from positive to negative values without being zero. In Section 6.5 the value is set by the clash itself, and the share need not be balanced.

Balance does not mean that the stocks shrink. If attacks cost 1 and all counters pay 2, balanced play at equal stocks raises both stocks on average. (The predicted curve of that table decreases, so Theorem G does not apply to it; see Section 9.)

**What is not claimed.** Nothing is claimed at $z=0$ or $z=1$, and nothing for a player whose stock is exactly zero. Where the curve jumps, Theorem G gives only the two one-sided limits as bounds. No rate of convergence is given.

---

## 3. Proof

### 3.1 $H$ does not increase in $p$

Every entry of $T(p)$ has slope $-(a_{ij}+b_{ij})\le0$ in $p$, and $N(z)$ does not contain $p$. So for $p<p'$ we have $T(p)+\varepsilon N(z)\ge T(p')+\varepsilon N(z)$ entry by entry, hence
$H(p;z)\ge H(p';z)$, infinite values included.

### 3.2 Two lemmas on matrix games

Let $T$ be a matrix with $\mathrm{val}\,T=0$. Its optimal mixtures are $X^*=\{x:T'x\ge0\}$ and $Y^*=\{y:Ty\le0\}$. Both sets are non-empty, convex and compact.

**Lemma M1 (a bounded correction).** Let $N$ be a matrix with entries of size at most $G$. There is a number $\Lambda$ that depends only on $T$ and $G$ such that for every $x\in X^*$
there is a vector $\ell\ge0$ on $I$ with $|\ell|\le\Lambda$ and

$$N'x+T'\ell\ \ge\ \min_{y\in Y^*}x'Ny\quad\text{in every column.}$$

*Proof.* The minimum is a linear program in $y$ over the simplex with the constraints $Ty\le0$. By linear programming duality it equals
$\max\{t:\ N'x+T'\ell\ge t\text{ in every column},\ \ell\ge0\}$. In the variables $(\ell,t)$ the constraint matrix depends only on $T$, and only the right-hand side $N'x$ varies, in a bounded set.
The feasible set contains no line: along a line $\ell$ must be constant because $\ell\ge0$, and then $t$ is bounded above. So the maximum is attained at a vertex. A vertex is the solution of a nonsingular square subsystem of the
constraints. There are finitely many such subsystems, and their right-hand sides are bounded, so $|\ell|$ is bounded. $\square$

**Lemma M2 (derivative of the value).** If $\mathrm{val}\,T=0$, then
$$\lim_{\varepsilon\downarrow0}\frac{\mathrm{val}(T+\varepsilon N)}\varepsilon=\max_{x\in X^*}\min_{y\in Y^*}x'Ny .$$

*Proof.* Let $x$ attain the maximum $h$, take $\ell$ from Lemma M1, and let the row player use $(x+\varepsilon\ell)/(1+\varepsilon|\ell|)$. Before division, each column gives
$T'x+\varepsilon(N'x+T'\ell)+\varepsilon^2N'\ell\ge\varepsilon h-\varepsilon^2G\Lambda$. So $\mathrm{val}(T+\varepsilon N)\ge\varepsilon h-O(\varepsilon^2)$. Exchanging the players gives
$\mathrm{val}(T+\varepsilon N)\le\varepsilon\min_{Y^*}\max_{X^*}x'Ny+O(\varepsilon^2)$. By the minimax theorem on the compact convex sets $X^*,Y^*$ the two bounds have the same leading term. $\square$

If $\mathrm{val}\,T(p)=0$, then $X^*$ and $Y^*$ depend on $p$ only and $N(z)$ is continuous in $z$. So $z\mapsto H(p;z)$ is finite and continuous on $[0,1]$. If $\mathrm{val}\,T(p)\ne0$, then $H(p;\cdot)$ is
constantly $+\infty$ or constantly $-\infty$.

### 3.3 A smooth function below the curve

We prove part 1. Fix $z_1\in(0,1)$ and small numbers $h,\eta,\varepsilon>0$ with $3h<z_1$. Put $r(z)=\rho_-(z-2h)$ for $2h<z\le1$, $r(z)=0$ for $z\le2h$, and $r(z)=r(1)$ for $z>1$. Then $r$ is
nondecreasing with values in $[0,1]$. Let $\varphi\ge0$ be a smooth function with support in $(0,h)$ and integral 1, and define

$$g(z)=\int_0^h\varphi(u)\,r(z-u)\,du-3\eta+\varepsilon(z-1),\qquad 0\le z\le1 .$$

Then:

* $g$ is smooth, $g'\ge\varepsilon$, and $g\le1-3\eta$;
* if $g(z)>0$ then $z>2h$, because $r=0$ up to $2h$. Also $g(z)\le r(z)-3\eta=\rho_-(z-2h)-3\eta$;
* $g(z_1)\ge r(z_1-h)-3\eta-\varepsilon=\rho_-(z_1-3h)-3\eta-\varepsilon$.

### 3.4 A uniform margin

For $q\in(0,g(z)]$ let $p^*$ be the least multiple of $\eta$ with $p^*\ge q$. Then $0<p^*<q+\eta\le\rho_-(z-2h)-2\eta<1$. Only finitely many numbers $p^*$ occur.

**Claim.** There is $c>0$ such that for all such $z,q$: either $\mathrm{val}\,T(p^*)\ge c$, or $\mathrm{val}\,T(p^*)=0$ and $H(p^*;z)\ge c$.

*Proof.* Fix one of the finitely many $p^*$. The shares at which it occurs lie in $Z=\{z\in(2h,1]:\rho_-(z-2h)\ge p^*+\eta\}$. Since $\rho_-$ is nondecreasing, $Z$ is an interval that ends at 1. Let $\zeta=\inf Z\ge2h>0$.
Take $z\in[\zeta,1]$. There is $z''\in Z$ with $z''-2h<z$ and $z''<\zeta+2h$. As $\rho_-$ is nondecreasing on $(0,1]$,
$$\rho_-(z)\ge\rho_-(z''-2h)\ge p^*+\eta>p^* .$$
At $z=1$ this uses the hypothesis at the endpoint. So some $p>p^*$ has $H(p;z)>0$, and $H(p^*;z)>0$ by Section 3.1. This holds on the whole compact interval $[\zeta,1]$. If $\mathrm{val}\,T(p^*)=0$, the continuous function
$H(p^*;\cdot)$ has a positive minimum there. Otherwise $\mathrm{val}\,T(p^*)>0$, as a negative value would give $H=-\infty$. Take the least of these finitely many positive numbers. $\square$

### 3.5 The test function gains in every round

Let $\theta\in(0,1]$ and $s_0$ be constants, to be chosen in this order: first $\theta$ small, then $s_0$ large. Put

$$Q(n,m)=g\!\left(\frac ns\right)-\left(\frac{s_0}s\right)^{\theta},\qquad W=\max(Q,0),\qquad W=1\text{ at a win of player 1},\quad W=0\text{ at a loss}.$$

Let $W(n,m)>0$. Then $g(z)>(s_0/s)^\theta$ and $g<1$, so $s>s_0$. Also $z>2h$, so $n>2hs_0$. For $s_0$ large, every action of player 1 is therefore legal. Player 2 may lack some actions, which only removes columns.

**Change of $Q$.** Suppose the round does not end the game. Write $\delta=-(1-z)D^1+zD^2$, so $|\delta|\le G$, and let $s'\ge s-2G\ge s/2$ be the new total. The share moves by $\delta/s'$, and $|\delta/s'-\delta/s|\le4G^2/s^2$. The function $(s_0/s)^\theta$ is
at most 1 and grows by at most $\theta\max(0,s-s')/s'\le4G\theta/s$. Hence, with a constant $C_1$ that does not depend on $\theta$ or $s_0$,

$$Q'-Q\ \ge\ \frac{g'(z)}s\,\delta-\frac{C_1}{s^2}-\frac{4G\theta}s .$$

**Expected gain.** Put $q=Q(n,m)=W(n,m)\in(0,g(z)]$ and take $p^*$ from Section 3.4. As $W'\ge Q'$ and $T(q)\ge T(p^*)$ entry by entry, a mixture $\hat x$ of player 1 gives in column $j$

$$\mathbb E[W']-q\ \ge\ \sum_i\hat x_i\Bigl[T(p^*)_{ij}+\tfrac{g'(z)}sN(z)_{ij}\Bigr]-\frac{C_1}{s^2}-\frac{4G\theta}s .\tag{1}$$

*Case $\mathrm{val}\,T(p^*)=0$.* Let $x\in X^*(p^*)$ attain the maximum in Lemma M2, let $\ell$ be the vector of Lemma M1, and play $\hat x=(x+\frac{g'}s\ell)/(1+\frac{g'}s|\ell|)$. The sum in (1), before division, is at least
$0+\frac{g'}sH(p^*;z)-O(s^{-2})\ge\frac{\varepsilon c}s-O(s^{-2})$. The divisor is at most 2 for large $s$. So the right-hand side of (1) is at least $\frac{\varepsilon c}{2s}-O(s^{-2})-\frac{4G\theta}s$.

*Case $\mathrm{val}\,T(p^*)\ge c$.* Player 1 plays an optimal mixture of $T(p^*)$, and the right-hand side of (1) is at least $c-O(1/s)$.

Choose $\theta$ with $4G\theta\le\varepsilon c/8$ and then $s_0$ large. With $\gamma=\varepsilon c/4>0$ we obtain

$$\mathbb E[W(\text{next})]\ \ge\ W(n,m)+\frac\gamma s\qquad\text{whenever }W(n,m)>0,\text{ against every action of player 2.}\tag{2}$$

### 3.6 Conclusion

Player 1 uses the mixtures above where $W>0$, and an always-legal action where $W=0$. In the second case the next value of $W$ is at least $0$. So along play, against any strategy of player 2, $W$ is a
submartingale with values in $[0,1]$. Freeze it when the game ends. It converges almost surely, and $\mathbb E\lim W\ge W(\text{start})$.

By (2), the expected sum of $\gamma/s_t$ over the rounds $t$ with $W>0$ is at most 1. But $s_t\le s_{\text{start}}+2Gt$, so this sum is infinite on every endless play with $W>0$ from some round on. Such plays have probability 0.
On almost every endless play $W=0$ infinitely often, and so $\lim W=0$. After a loss $W=0$, and after a win $W=1$. Therefore

$$\Pr(\text{player 1 wins})=\mathbb E\lim W\ \ge\ W(\text{start}),$$

however endless play is scored. Now let $s\to\infty$ with share tending to $z_1$. Then $W\to\max(g(z_1),0)$, so $\liminf\underline P\ge\rho_-(z_1-3h)-3\eta-\varepsilon$. Let $\eta,\varepsilon,h\to0$. This proves part 1. $\square$

### 3.7 The upper bound

Exchange the players: replace $a,b,D^1,D^2$ by the transposes of $b,a,D^2,D^1$, and $z,p$ by $1-z,1-p$. Then $T$ and $N$ turn into $-T'$ and $-N'$, so $H$ turns into $-H$ and $\rho_-$ of the new table at $1-z$ is
$1-\rho_+(z)$. The score $\kappa$ of endless play becomes $1-\kappa$, which does not matter, because part 1 holds for every score.
Part 1 for the new table says that player 2 can *win* with probability at least $1-\rho_+(z+)-o(1)$, against every strategy of player 1. So player 1 gets at most $\rho_+(z+)+o(1)$, even if endless play counts as a win for him. This bounds the upper value and proves part 2. $\square$

---

## 4. When the monotonicity hypothesis holds

Call an outcome $(i,j)$ with $S_{ij}>0$ **active** if, for some $p\in(0,1)$ with $\mathrm{val}\,T(p)=0$, $i$ has positive weight in some $x\in X^*(p)$ and $j$ in some $y\in Y^*(p)$.

**Lemma M3 (proved).** If $D^1_{ij}+D^2_{ij}\ge0$ at every active outcome, that is, if no active outcome raises the total stock, then $H(p;z)$ is nondecreasing in $z\in[0,1]$ for every $p$. Hence $\rho_-$ and $\rho_+$ are
nondecreasing on $[0,1]$, endpoints included, and both hypotheses of Theorem G hold.

*Proof.* If $\mathrm{val}\,T(p)\ne0$, $H(p;\cdot)$ is constant. If $\mathrm{val}\,T(p)=0$, then $H(p;z)=\max_{X^*}\min_{Y^*}x'N(z)y$ over sets that do not depend on $z$, and $\partial N(z)_{ij}/\partial z=S_{ij}(D^1_{ij}+D^2_{ij})\ge0$ at every entry that
enters $x'N(z)y$. So $H$ is nondecreasing in $z$. As $z$ grows, the set $\{p:H>0\}$ can only grow and $\{p:H<0\}$ can only shrink. $\square$

The condition is sufficient, not necessary. In Section 6.3 the outcome in which both players counter raises the total stock, and the predicted curve is still nondecreasing.

---

## 5. C2 as a corollary

**Rules.** Both players have attack levels $1,\dots,L$ with $L\ge2$. The higher of two attacks beats the lower, equal attacks cancel, and the counter $D_k$ stops $A_k$ and nothing else. $A_L$ is the top attack. For player $i$ it costs $c_i\ge1$,
and the counter $D_L$ costs $d_i\ge0$. All other costs are arbitrary non-negative integers. Charge costs nothing and adds a fixed amount. As in `PROOFS.md`,

$$e_i=\min(d_i,c_i),\qquad A=c_2z-e_1(1-z),\qquad B=c_1(1-z)-e_2z .$$

Here $A$ and $B$ are the quantities of `PROOFS.md` divided by $s$.

**Corollary G1 (proved).** If not both $d_1\ge c_1$ and $d_2\ge c_2$, then $\underline P$ and $\overline P$ tend to $\mathrm{clip}(A/(A+B),0,1)$ for $0<z<1$, uniformly on compact sets of shares in $(0,1)$. If both $d_i\ge c_i$, the limit is 1 for
$n/c_1>m/c_2$ and 0 for $n/c_1<m/c_2$, again for $0<z<1$. Nothing is claimed here at the jump $n/c_1=m/c_2$. This holds with and without the rule that $D_k$ may be played only when the opponent can afford $A_k$.

Theorem 2 of `PROOFS.md` is stronger: it gives an explicit error of order $\log s/s$ and also covers energy caps. The point of this section is that the limit needs no separate idea.

### 5.1 The clash

Fix $p\in(0,1)$. In $T(p)$ a win of player 1 counts $1-p$, a win of player 2 counts $-p$, and anything else 0.

*Player 1's optimal mixtures.* In the column "player 2 plays $A_L$", the rows $A_L$ and $D_L$ give 0 and every other row gives $-p<0$. So a mixture with $T'x\ge0$ uses only $A_L$, with some weight $X$, and $D_L$, with weight $1-X$. Against a weaker attack it gives
$X(1-p)-(1-X)p=X-p$. Against Charge and against $D_k$ with $k<L$ it gives $X(1-p)\ge0$, and against $A_L$ and $D_L$ it gives 0. So $\mathrm{val}\,T(p)\ge0$ and the condition is exactly $X\ge p$. By symmetry $\mathrm{val}\,T(p)\le0$. Hence $\mathrm{val}\,T(p)=0$ and

$$X^*=\{A_L\text{ with weight }X\ge p,\ D_L\text{ otherwise}\},\qquad Y^*=\{A_L\text{ with weight }Y\ge1-p,\ D_L\text{ otherwise}\}.$$

The bound $X\ge p$ comes from the weaker attack. This is the role of the bluff.

### 5.2 The rate

On these four outcomes nobody wins, so $S=1$ and
$$x'N(z)y=-(1-z)\bigl(c_1X+d_1(1-X)\bigr)+z\bigl(c_2Y+d_2(1-Y)\bigr).$$
Player 1 spends as little as he can. He takes $X=p$ if $d_1<c_1$ and $X=1$ otherwise, and spends $c_1p+e_1(1-p)$ in both cases. Player 2 likewise spends $c_2(1-p)+e_2p$. Therefore

$$H(p;z)=-(1-z)\bigl(c_1p+e_1(1-p)\bigr)+z\bigl(c_2(1-p)+e_2p\bigr)=A(1-p)-Bp .\tag{3}$$

*Not both $d_i\ge c_i$.* Then $A+B=(1-z)(c_1-e_1)+z(c_2-e_2)>0$ for $0<z<1$, and $H$ is strictly decreasing in $p$ with zero $A/(A+B)$. So $\rho_-=\rho_+=\mathrm{clip}(A/(A+B),0,1)$, which is continuous. The active outcomes have costs $c_i,d_i\ge0$, so
Lemma M3 gives both hypotheses. (Directly: the derivative of $A/(A+B)$ in $z$ has the sign of $c_1c_2-e_1e_2>0$.) Corollary G0 gives the limit.

*Both $d_i\ge c_i$.* Then $H=-(1-z)c_1+zc_2$ does not contain $p$. So $\rho_-=\rho_+=1$ where $zc_2>(1-z)c_1$, and $\rho_-=\rho_+=0$ where the opposite strict inequality holds.

This proves the corollary when legality depends only on a player's own stock.

### 5.3 The affordability rule

Under the original rules $D_k$ is legal only when the opponent can afford $A_k$. Legality then depends on the *other* stock, which Section 1 does not allow. So (2) must be shown again at every state with $W>0$. The rest of Section 3 does not change.

Let $W(n,m)=q>0$, and take $p^*$, $g'=g'(z)$, $\varepsilon$, $\theta$ and $s_0$ from Section 3. Player 1's stock is large, so he can pay for everything, and the rule never limits player 2. It limits player 1 only.
Let $w<L$ be a weaker attack of player 1. Recall $\eta\le p^*\le1-2\eta$ and $1-q\ge3\eta$. "Gain" means the left-hand side of (1), apart from errors $O(s^{-2})$ and the loss of at most $4G\theta/s$ from the correction term.

**Case $m\ge c_2$.** Player 2 can afford $A_L$, so $D_L$ is legal for player 1. Put $\lambda=g'z\max(c_2-d_2,0)$ and let $\mu>0$ be a small constant.

*If $d_1<c_1$,* player 1 plays $A_L$ with weight $p^*+\mu/s$, $w$ with weight $\lambda/s$, and $D_L$ otherwise. Let $K=c_1p^*+d_1(1-p^*)$, which is his mean spending to leading order. The gains are at least:

| Player 2 plays | Gain at least |
|---|---|
| $A_L$ | $\frac{g'}s\bigl(zc_2-(1-z)K\bigr)-p^*\frac\lambda s$ |
| $D_L$ | $\frac{g'}s\bigl(zd_2-(1-z)K\bigr)+(1-p^*)\frac\lambda s$ |
| $A_k$, $k<L$ | $(1-p^*)\bigl(p^*+\frac\mu s\bigr)-p^*\bigl(1-p^*-\frac\mu s\bigr)=\frac\mu s$ |
| Charge, or $D_k$ with $k<L$ | $p^*(1-p^*)-O(1/s)$ |

In the third row, $A_L$ wins, and $D_L$ and $w$ are counted as losing. By (3) and the choice of $\lambda$, the first two gains are at least $\frac{g'}sH(p^*;z)\ge\frac{\varepsilon c}s$. To see this, let first $d_2\le c_2$, so $e_2=d_2$. Then
$zc_2-p^*z(c_2-d_2)$ and $zd_2+(1-p^*)z(c_2-d_2)$ both equal $z(c_2(1-p^*)+e_2p^*)$. If $d_2>c_2$, then $\lambda=0$ and $e_2=c_2$, and the claim is $zd_2\ge zc_2$.

*If $d_1\ge c_1$,* player 1 plays $A_L$ with weight $1-\lambda/s$ and $w$ with weight $\lambda/s$. The first two rows hold with $K=c_1$. Against every other action $A_L$ wins, and the gain is $1-p^*-O(1/s)$.

So all gains are at least $\min(\varepsilon c,\mu)/s$, less the errors. Choosing $\theta$ small and then $s_0$ large gives (2) with a smaller constant $\gamma$.

**Case $m<c_2$.** Player 2 cannot play $A_L$, and player 1 may not play $D_L$. Player 1 plays $A_L$ with weight $1-1/s$ and $w$ with weight $1/s$.

* *Charge, a weaker attack, or $D_k$ with $k<L$:* $A_L$ wins, so the gain is at least $1-q-O(1/s)\ge3\eta-O(1/s)$.
* *$D_L$:* $w$ wins, which gives $(1-q)/s\ge3\eta/s$. When $A_L$ is stopped, the stocks fall by $c_1$ and $d_2$. Here $1-z=m/s<c_2/s$, so $\delta=-(1-z)c_1+zd_2\ge-c_1c_2/s$, and the share term costs only $O(s^{-2})$. The total is at least
  $(3\eta-4G\theta)/s-O(s^{-2})$, which is at least $\eta/s$ for $\theta\le\eta/(4G)$ and $s_0$ large.

So (2) holds at every state with $W>0$, and Section 3.6 applies as it stands. The upper bound follows by exchanging the players. $\square$

---

## 6. Further corollaries

All statements in this section are **proved**, for uncapped stocks and for legality that depends only on a player's own stock. The affordability rule of Section 5.3 has not been worked out for them. The top attacks cost $c_i\ge1$. The limits are taken as the total stock $s\to\infty$ with the share tending to a fixed $z$, $0<z<1$. A **jump** is a share at which the limit is discontinuous in $z$. Nothing is claimed at a jump.

All costs are non-negative, except in Section 6.3. In Sections 6.1 to 6.4 the active outcomes involve only the top attacks and their counters. So the size of a charge, the costs of weaker attacks and the costs of their counters do not affect the limit at shares strictly between 0 and 1. They may affect the speed of convergence, and they do affect the value at zero stock (Section 6.3).

### 6.1 Hit chances

Let the attack $A_k$ of player $i$, when it is neither beaten, cancelled nor stopped, hit with probability $h_{ik}\in(0,1]$. If it misses, both players pay and play goes on. Let all costs be non-negative, and not both $d_i\ge c_i$. Put

$$x(p)=\max_{k<L}\frac{h_{2k}\,p}{h_{2k}\,p+h_{1L}(1-p)},\qquad y(p)=\max_{k<L}\frac{h_{1k}(1-p)}{h_{1k}(1-p)+h_{2L}\,p}.$$

**Corollary G2.** For $0<z<1$ the limit is the solution $p$ of
$$\frac nm=\frac{c_1\,x(p)+e_1(1-x(p))}{c_2\,y(p)+e_2(1-y(p))},$$
clipped: it is 0 if $n/m\le e_1/c_2$, and 1 if $e_2n\ge c_1m$.

*Proof.* As in Section 5.1, the column $A_L$ forces player 1 onto $A_L$ and $D_L$. Against $A_k$ with $k<L$ he gets $Xh_{1L}(1-p)-(1-X)h_{2k}p$, which is non-negative if and only if $X$ is at least the $k$-th fraction in $x(p)$. So $X^*=\{X\ge x(p)\}$, and
likewise $Y^*=\{Y\ge y(p)\}$. The active outcomes are unchanged and $S=1$ there. So $H$ is (3) with $x(p)$ and $y(p)$ in place of $p$ and $1-p$. As $p$ goes from 0 to 1, $x$ increases strictly from 0 to 1 and $y$ decreases strictly from 1 to 0.
Hence $H$ is continuous and strictly decreasing in $p$. Lemma M3 gives the hypotheses. The limit is continuous in $z$, so Corollary G0 applies. $\square$

Only the opponent's most accurate weaker attack matters, and its cost does not.

### 6.2 Leaky counters

Let the top attack of player $i$ get through its own counter with probability $\ell_i\ge0$. Equal attacks still cancel.

**Corollary G3.** Let $0<z<1$. *Winner-takes-all at $n/c_1=m/c_2$* means that the limit is 1 where $n/c_1>m/c_2$ and 0 where $n/c_1<m/c_2$. Nothing is claimed at the jump $n/c_1=m/c_2$ itself.

(a) If $\ell_1,\ell_2>0$, the limit is winner-takes-all at $n/c_1=m/c_2$, away from the jump and whatever the counters cost.

(b) Let $\ell_1>0=\ell_2$. If $d_1<c_1$, the limit is
$$\mathrm{clip}\!\left(\frac{c_2\,n/m-e_1}{c_1-e_1},\,0,\,1\right),$$
which is continuous for $0<z<1$. If $d_1\ge c_1$, the limit is winner-takes-all at $n/c_1=m/c_2$, away from the jump.

*Proof.* (a) In the column $A_L$ the row $D_L$ now gives $-\ell_2p<0$. So player 1 can only use $A_L$, which gives at least 0 in every column. The same holds for player 2. Hence $H=-(1-z)c_1+zc_2$. (b) Player 2 can only use $A_L$, because against $D_L$ the row $A_L$
gives $\ell_1(1-p)>0$. For player 1 nothing changes in Section 5.1: $X\ge p$. So $H=-(1-z)(c_1p+e_1(1-p))+zc_2$. If $d_1<c_1$, this is strictly decreasing in $p$, and its zero is the stated fraction. If $d_1\ge c_1$, then $e_1=c_1$ and $H=-(1-z)c_1+zc_2$ as in (a). Lemma M3 applies in all cases, and Corollary G0 gives the limit where it is continuous. $\square$

Case (b) is C2 with $e_2=c_2$. The limit is discontinuous in the leak: if not both $d_i\ge c_i$, any positive leak on both sides, however small, replaces the C2 curve by a step.

### 6.3 Income while defending

Let the counter to the top attack pay instead of cost: $d_i<0$ is allowed for one or both players, so $e_i=d_i$ may be negative. The counters to weaker attacks may cost, be free or pay.

**Corollary G4.** If $c_1c_2>e_1e_2$, and not both $d_i\ge c_i$, the limit for $0<z<1$ is still $\mathrm{clip}(A/(A+B),0,1)$.

*Proof.* Sections 5.1 and 5.2 up to (3) do not use the sign of $d_i$. Again $A+B>0$ on $(0,1)$, and the derivative of $A/(A+B)$ has the sign of $c_1c_2-e_1e_2>0$. If $d_1,d_2<0$, then $A+B>0$ at $z=0$ and $z=1$ as well and the formula holds there, so $\rho_\pm$ is nondecreasing on $[0,1]$.
In general, $H(p;1)=c_2(1-p)+e_2p$. If $e_2\ge0$ it is positive for all $p<1$, so $\rho_-(1)=1$. If $e_2<0$, then $A+B=c_2-e_2>0$ at $z=1$ and the formula extends to $z=1$. The endpoint 0 is the mirror image. $\square$

At an interior balance both stocks still shrink on average here. The two mean spendings are $c_1p+e_1(1-p)$ and $c_2(1-p)+e_2p$, and balance puts them in the ratio $n:m$, so they have the same sign. If both were at most 0, then $c_1p\le-e_1(1-p)$ and $c_2(1-p)\le-e_2p$, and multiplying gives $c_1c_2\le e_1e_2$, which is excluded.

*Examples.* Top attack cost 3 and income 1 from its counter, for both players, give $(1+2z)/4$. Top attack cost 3 and income 2 give $(3n+2m)/(5(n+m))$.

**A small share is not an empty stock.** For $e_1<0$ the formula tends to $-e_1/(c_1-e_1)>0$ as $z\to0$, which is $1/4$ and $2/5$ in the examples. This describes a small share of large stocks: the stocks go to infinity first. A player with exactly zero stock has far less, and how much depends on the weak actions, which do not enter the limit.

*Computed.* Two attack levels, the same costs for both players, Charge pays 1, and legality depends only on a player's own stock. The weak attack costs 1, the top attack costs 3, and the counter to the top attack pays the income. The table gives $P(0,s)$ for three prices of the counter to the *weak* attack.

| Income from the top counter | Counter to the weak attack | $s=60$ | 120 | 240 | 480 | Limit as $z\to0$ |
|---|---|---|---|---|---|---|
| 1 | pays 1 | .0180 | .0162 | .0154 | .0150 | $1/4$ |
| 1 | free | $9.6\cdot10^{-6}$ | $7.4\cdot10^{-7}$ | $6.9\cdot10^{-8}$ | not run | $1/4$ |
| 1 | costs 1 | 0 | 0 | 0 | not run | $1/4$ |
| 2 | pays 2 | .0616 | .0590 | .0579 | .0574 | $2/5$ |
| 2 | free | $1.9\cdot10^{-4}$ | $3.8\cdot10^{-5}$ | $8.2\cdot10^{-6}$ | not run | $2/5$ |
| 2 | costs 1 | 0 | 0 | 0 | not run | $2/5$ |

The first and fourth rows are in `checks.out`. The second audit found that the free weak counter gives values close to zero. The values up to 240 were then computed again for this file (Section 10). In further runs with $s\le240$, the price of the broke player's *own* weak counter made the difference. The opponent's weak counter changed the values by less than a tenth. A weak attack of cost 2 instead of 1 raised the values with a free weak counter by a factor of 4 to 8, but they stayed below $10^{-3}$. These further runs are not stored.

The zeros are exact, for a simple reason. If the weak counter costs something, a player with no stock can only Charge or use the counter to the top attack. The weak attack beats both, so an opponent who can pay for it wins at once.

### 6.4 No bluff

Now let there be either only one attack level, or counters that also stop every weaker attack.

**Corollary G5.** In both cases $H(p;z)=ze_2-(1-z)e_1$ for every $p$. So for $0<z<1$ the limit is 1 where $e_2n>e_1m$ and 0 where $e_2n<e_1m$. Nothing is claimed at the jump $e_2n=e_1m$. In particular, away from the jump, if $0<d_i<c_i$ for both players, the winner is the one who can afford to defend longer: player 1 if $n/d_1>m/d_2$. If only
player 1's counter is free ($e_1=0<e_2$), the limit is 1 for every $z\in(0,1)$. If both are free, $H\equiv0$, so $\rho_-=0$, $\rho_+=1$, and Theorem G says nothing.

*Proof.* The column $A_L$ still forces player 1 onto $A_L$ and $D_L$. The condition $X\ge p$ came from a weaker attack beating $D_L$. Now no such attack exists, so every $X\in[0,1]$ is allowed. Player 1 therefore uses the cheaper of the two actions and spends $e_1$. The same holds for player 2. Lemma M3 applies. $\square$

`PROOFS.md`, Section 10, item 4 leaves these cases open. Corollary G5 gives their limit when legality depends only on a player's own stock, away from the jump and unless both counters are free.

### 6.5 A clash that decides the game

**Corollary G6.** (a) Let $Z_0$ be the set of $p\in(0,1)$ with $\mathrm{val}\,T(p)=0$. If $Z_0$ is non-empty and contained in $[p_1,p_2]\subset(0,1)$, then $p_1\le\rho_-(z)\le\rho_+(z)\le p_2$ for every $z$. If $Z_0$ is a single point, the limit for $0<z<1$ is this constant, whatever the share. If $Z_0$ is empty, the limit for $0<z<1$ is 1 when $\mathrm{val}\,T(p)>0$ on $(0,1)$ and 0 when $\mathrm{val}\,T(p)<0$ there.

(b) Take the rules of Section 5, but let two top attacks that meet end the game with probability $\tau>0$, player 1 winning with probability $\varphi_0\in(0,1)$ in that case. Then the limit is the constant $\varphi_0$.

*Proof.* (a) $\mathrm{val}\,T(p)$ is continuous and does not increase in $p$. If it is zero at some $p_0\in[p_1,p_2]$ and nowhere outside this interval, it is positive for $p<p_1$, where $H=+\infty$, and negative for $p>p_2$, where $H=-\infty$. If it has no zero in $(0,1)$, it has one sign there by continuity. Then $H=+\infty$ for all $p$ and $\rho_\pm=1$, or $H=-\infty$ for all $p$ and $\rho_\pm=0$. A constant curve satisfies the hypotheses of Theorem G. (b) Let $p<\varphi_0$, and let player 1 play $A_L$ with weight $1-\lambda$ and a weaker attack with weight $\lambda$. Against
$A_L$ he gets at least $(1-\lambda)\tau(\varphi_0-p)-\lambda p$, against $D_L$ he gets $\lambda(1-p)$, and against anything else at least $(1-\lambda)(1-p)-\lambda p$. All are positive for small $\lambda>0$, so $\mathrm{val}\,T(p)>0$. By symmetry $\mathrm{val}\,T(p)<0$ for $p>\varphi_0$. By continuity
$\mathrm{val}\,T(\varphi_0)=0$. So $Z_0=\{\varphi_0\}$, and (a) applies. $\square$

An example with empty $Z_0$: if every pair of actions has $a_{ij}=\frac12$ and $b_{ij}=0$, then $\mathrm{val}\,T(p)=(1-p)/2>0$ on $(0,1)$, and the limit is 1.

---

## 7. Tests

The tests ask how quickly solved games approach the limit, and whether the predictor is right. They cannot prove the theorem. Where its hypotheses hold, a failed test means slow convergence, or an error in the proof or the code.

### 7.1 Procedure

* **Predictor.** `uni.py` computes $H$ by one linear program and finds $\rho_\pm$ by bisection at 59 shares. It does not call the solver.
* **Cases.** 20 deliberate rule changes (`cases.py`), and 32 random tables with 3 to 5 actions per player and changes of up to 4. The random tables were selected from 329 draws: 88 of the draws are not among the 32 because the predicted curve decreases (87) or is undetermined (1), and 209 because
  they exceeded the quota (24 varying, 8 constant) or had a constant prediction outside $[.05,.95]$. The 87 are treated in Section 9, together with one deliberate table of the same kind.
* **Frozen rule** (`RULE.txt`). On the lines $s=60,120,240$, take the largest distance $E(s)$ between the solved value and $[\rho_-,\rho_+]$ over shares from $.1$ to $.9$, leaving out a margin of $.05$ around predicted jumps. *Supported*: $E(240)<.01$, or $E$ falls at both doublings with
  $E(240)<.8\,E(120)$ and $E(240)<.08$. *Failed*: $E(240)>.02$ and $E(240)>.9\,E(120)$. *Open*: anything else.
* **Solver.** `run.py` solves a game with a cap by at most 150 sweeps of value iteration from 0 and from 1 and uses the midpoint. The rule file says cap 260, but the script used cap 250.
* **Order of work.** By file times, both prediction files (13:56:13 and 13:56:54) were written before the first solver output (13:57:07). The hash file `FROZEN.sha` was first written at 13:57:07, together with the first solves, and rewritten at 14:13:08 to add `two.txt`. So the hashes do **not** prove that
  the predictions came first. The evidence is the file times and the absence of any solver call in the predictor. None of this has been committed to version control.
* **Power.** The rule is weak. It can call a case supported while the error is still $.07$, and it says nothing about stocks above 240.

The 32 random tables satisfy the monotonicity hypothesis numerically on the grid of shares. The endpoint condition was also checked numerically (`ends.py`). It holds for 29 of them and fails for r5, r309 and r329. There Theorem G gives only one side: the upper bound for r5 and r309, the lower bound for r329.

### 7.2 Outcomes under the frozen rule

| Set | Supported | Open | Failed |
|---|---|---|---|
| 20 deliberate rule changes | 15 | 4 | 1 |
| 32 random tables | 11 | 15 | 6 |

After these results a second run was made that was **not** planned in advance (`enc_cert.py`). It gives lower and upper bounds on the value without a cap, up to rounding. "Width" is the largest gap between the bounds at $s=480$. "Distance" is the largest distance from the prediction to the interval between the bounds.

**Deliberate cases (computed).**

| Case | Rule change | $E(60),E(120),E(240)$ | Verdict | Width | Distance |
|---|---|---|---|---|---|
| `three_levels` | three levels, dear top attack, other costs arbitrary | 0.053, 0.022, 0.017 | supported | 0.002 | 0.005 |
| `top_cheapest` | weaker attacks cost more than the top one | 0.025, 0.013, 0.007 | supported | 0.000 | 0.004 |
| `weak_half` | weaker attack hits half the time | 0.028, 0.017, 0.009 | supported | 0.001 | 0.005 |
| `hits_asym` | different hit chances for the two players | 0.133, 0.086, 0.053 | supported | 0.001 | 0.032 |
| `two_weak` | two weaker attacks of different accuracy | 0.040, 0.023, 0.013 | supported | 0.000 | 0.007 |
| `leak_both_.3` | both counters leak, chance .3 | 0.153, 0.040, 0.003 | supported | 0.000 | 0.000 |
| `leak_both_.05` | both counters leak, chance .05 | 0.435, 0.395, 0.275 | **open** | 0.003 | 0.126 |
| `leak_one` | only player 1's attack leaks, chance .3 | 0.165, 0.110, 0.071 | supported | 0.004 | 0.043 |
| `cover` | counters stop weaker attacks too | 0.468, 0.368, 0.247 | **open** | 0.004 | 0.120 |
| `single_attack` | one attack level | 0.446, 0.356, 0.241 | **open** | 0.000 | 0.119 |
| `single_free` | one attack level, only player 1's counter free | 0.106, 0.055, 0.024 | supported | 0.056 | 0.000 |
| `income_sym` | counter pays 1, both | 0.089, 0.053, 0.030 | supported | 0.000 | 0.016 |
| `income_asym` | counter pays 1, player 1 only | 0.087, 0.053, 0.029 | supported | 0.000 | 0.016 |
| `clash_.7` | top clash decisive half the time, share .7 | 0.307, 0.173, 0.071 | supported | 0.000 | 0.016 |
| `gamble_clip` | coin-flip exits at .25 and .75 | 0.047, 0.036, 0.027 | supported | 0.000 | 0.020 |
| `outcome_costs` | costs depend on the outcome | 0.042, 0.019, 0.010 | supported | 0.009 | 0.005 |
| `outcome_costs2` | the same, second set of costs | 0.077, 0.046, 0.041 | **failed** | 0.001 | 0.034 |
| `charge_5v1` | charges of 5 against 1 | 0.033, 0.011, 0.006 | supported | 0.000 | 0.003 |
| `cyclic` | attacks beat each other in a cycle | 0.042, 0.002, 0.000 | supported | 0.000 | 0.000 |
| `two_tops` | two top attacks that cancel each other | 0.340, 0.251, 0.140 | **open** | 0.000 | 0.046 |

The one failure, `outcome_costs2`, and the four open cases are all covered by the theorem or by a corollary, so the theorem reads them as slow convergence. The follow-up at larger stocks agrees with that reading (`long_det.out`; largest midpoint error):

| Case | $s=240$ | 480 | 960 | 1920 |
|---|---|---|---|---|
| `outcome_costs2` (failed) | .041 | .035 | .028 | .022 |
| `leak_both_.05` (open; predicted in advance to be unresolved at 240) | .275 | .128 | .027 | .001 |
| `cover` (open) | .247 | .122 | .033 | .003 |
| `two_tops` (open) | .140 | .046 | .005 | .000 |
| `hits_asym` | .053 | .032 | .019 | .011 |
| `leak_one` | .071 | .045 | .027 | .016 |

`single_attack` was not run beyond 480, where its error was .119.

For `gamble_clip`, `cyclic`, `two_tops` and the two `outcome_costs` cases the predicted curve comes from the linear program. No closed form is proved here, and each rests on one solved instance. What the two instances with several top attacks show:

* *Two top attacks that cancel each other, with cheap named counters:* winner-takes-all on the cheaper attack.
* *Attacks that beat each other in a cycle:* a constant, $\frac12$ in the case solved.

`outcome_costs2` was built so that the simple ratio of mean spending at $(p,1-p)$ is not monotone. The best mixture can jump between corners as $p$ varies, so that ratio can be wrong, and the linear program is the right object.

**Random tables (computed).**

| Table | $E(60),E(120),E(240)$ | Verdict | Width | Distance |
|---|---|---|---|---|
| r5 | 0.331, 0.169, 0.161 | **failed** | 0.414 | 0.050 |
| r9 | 0.148, 0.089, 0.087 | **failed** | 0.511 | 0.022 |
| r16 | 0.496, 0.382, 0.234 | **open** | 0.000 | 0.067 |
| r26 | 0.068, 0.056, 0.043 | supported | 0.000 | 0.031 |
| r37 | 0.060, 0.009, 0.000 | supported | 0.000 | 0.000 |
| r38 | 0.503, 0.338, 0.154 | **open** | 0.001 | 0.031 |
| r40 | 0.165, 0.026, 0.002 | supported | 0.000 | 0.000 |
| r45 | 0.543, 0.331, 0.153 | **open** | 0.001 | 0.027 |
| r47 | 0.144, 0.091, 0.050 | supported | 0.008 | 0.020 |
| r50 | 0.745, 0.713, 0.664 | **failed** | 0.363 | 0.544 |
| r60 | 0.282, 0.200, 0.133 | **open** | 0.000 | 0.084 |
| r63 | 0.331, 0.246, 0.140 | **open** | 0.000 | 0.093 |
| r66 | 0.342, 0.182, 0.067 | supported | 0.000 | 0.009 |
| r73 | 0.420, 0.324, 0.251 | **open** | 0.054 | 0.174 |
| r79 | 0.104, 0.085, 0.109 | **failed** | 0.282 | 0.016 |
| r83 | 0.581, 0.480, 0.383 | **open** | 0.002 | 0.309 |
| r94 | 0.413, 0.309, 0.216 | **open** | 0.000 | 0.145 |
| r96 | 0.169, 0.072, 0.016 | supported | 0.000 | 0.001 |
| r106 | 0.895, 0.859, 0.788 | **failed** | 0.001 | 0.666 |
| r115 | 0.517, 0.441, 0.365 | **open** | 0.364 | 0.294 |
| r120 | 0.210, 0.066, 0.025 | supported | 0.000 | 0.013 |
| r125 | 0.047, 0.007, 0.000 | supported | 0.000 | 0.000 |
| r129 | 0.280, 0.217, 0.164 | **open** | 0.040 | 0.122 |
| r131 | 0.370, 0.322, 0.275 | **open** | 0.109 | 0.229 |
| r132 | 0.213, 0.147, 0.102 | **open** | 0.000 | 0.071 |
| r145 | 0.377, 0.146, 0.024 | supported | 0.000 | 0.001 |
| r155 | 0.229, 0.132, 0.073 | supported | 0.000 | 0.039 |
| r169 | 0.161, 0.147, 0.132 | **open** | 0.333 | 0.114 |
| r172 | 0.227, 0.182, 0.138 | **open** | 0.000 | 0.100 |
| r178 | 0.176, 0.113, 0.071 | supported | 0.000 | 0.043 |
| r309 | 0.618, 0.586, 0.559 | **failed** | 0.415 | 0.524 |
| r329 | 0.169, 0.145, 0.125 | **open** | 0.680 | 0.000 |

What the follow-up shows for the random tables:

* The distance from the prediction to the bounds fell at every doubling up to 480, or was already zero, in 32 of 32.
* At $s=480$ it was below $.05$ in 16 tables and below $.1$ in 21. In the other 11 it was still at least $.1$.
* In the 21 tables with width below $.02$ at 480, the midpoint error also fell at every doubling.
* Little can be said where the bounds are wide. In r9, r79 and r169 (widths .51, .28, .33) the midpoint error does not fall steadily. r5, r50, r115, r131, r309 and r329 also have widths above $.1$. A falling distance is weak evidence there, because the bounds themselves spread.
* The slowest table with narrow bounds is r106: error .788, .666, .478 and .248 at $s=240,480,960,1920$ (`long_rand.out`).

So a prediction can be far off at any stock one would meet in play. The theorem is a statement about the limit only.

### 7.3 Other checks (computed)

* **Closed form of Section 6.1** against the linear program: 102 comparisons with random costs and hit chances, largest difference $3\cdot10^{-7}$ (`form.py`).
* **Inequality (2)** for all 52 tables, both sides, at up to 6000 sampled states each with $s$ between $10^{6.5}$ and $10^{7.5}$ (`key.py`). The test function there leaves out the small correction term $(s_0/s)^\theta$. The inequality fails in one table, r329, on the side of the upper bound. That is one of the sides where the endpoint condition fails, so the theorem makes no claim there. On the lower side of r5 and r309, the
  other two such sides, the smallest gain is zero to four decimals.
* **The formulas and mixtures as written here** (`check_text.py`). The closed forms of C2 and of Sections 6.2 to 6.5 agree with the linear program to $2\cdot10^{-7}$ in 228 comparisons with random costs. The mixtures of Section 5.3, with three attack levels and $s=10^7$, were tried against every legal action of player 2. No violation was found.
* **C2 with the affordability rule:** 12 cost settings, two attack levels, sampled states with $s\ge10^4$: no violation (`sub.py`). An earlier version of the script also sampled smaller totals. There the inequality failed at a few states, up to 12 per setting and range. The proof claims it only above some large $s_0$.
* **An always-legal action** exists for both players in all 52 tables (`checks.py`).
* **A second AI referee's test.** The referee wrote a separate predictor and solver, fixed predictions for 27 tables of their own, and then solved them. 22 passed, 5 stayed open and none met the referee's rule for failure. The open cases were slow: the errors were .172, .111, .106 and .053 at $s=3840$ and .104 at $s=960$. Those scripts are not in this folder.
* **Checks reported by the second AI audit.** The auditor wrote separate code, which is not in this folder. These runs were not repeated for this file.
  * The closed forms agreed with the linear program to $3\cdot10^{-7}$ in 25 random cost draws.
  * The leading-order form of inequality (2) was sampled in 120 random tables that satisfy the hypotheses on a grid, including shares at and near 1. One apparent violation was traced to rounding in the auditor's solver and refuted in exact arithmetic.
  * C2 was solved at four cost settings with and without the affordability rule. The errors roughly halved at each doubling up to $s=160$.
  * Section 9.2 gave a certificate for 3082 random tables with cap 3. Value iteration from 0 gives a lower bound on the winning probability. It was above $.95$ on all certified states in all but five tables. In those five it was between $.90$ and $.95$ when first stopped, and still rising towards 1 when run longer.

### 7.4 A solver defect

The first version of the stage solver could accept a meaningless value when a stage matrix was constant up to rounding. The copies in `research/universality/` are repaired. All frozen tests were repeated with them. No verdict changed, and the largest change in any reported number was $5\cdot10^{-8}$. The follow-up bounds were repeated with an update that
stays a valid bound whatever the stage solver returns. Only `gamble_clip` at $s=480$ changed: its width fell from .250 to .000 and its midpoint error from .125 to .020. While this file was written, the runs listed in Section 10 were repeated with these scripts, except for the two-resource solves, and they reproduced the stored numbers.

---

## 8. What is not covered

1. **Tables whose predicted curve decreases somewhere.** The theorem says nothing about them. It does not say that no limit exists. See Section 9.
2. **Tables where the endpoint condition fails** (r5, r309, r329 above). Only one of the two bounds is proved. Play in which one player has almost nothing may matter there.
3. **Shares 0 and 1, empty stocks, and jumps.** Section 6.3 shows that the value at zero stock can be far from the limit as $z\to0$, and that it depends on the weak attack's counter, which the limit does not. At a share where the curve jumps, only one-sided bounds are proved.
4. **Cases where $H$ vanishes on an interval of $p$,** for instance one attack level with both counters free. The leading order decides nothing, and the next order would be needed.
5. **Rate of convergence.** The proof gives none. Examples at $s=1920$ still have errors up to $.25$. For C2, `PROOFS.md` proves $O(\log s/s)$.
6. **Energy caps.** Theorem G is for unlimited stocks. We expect a cap to be harmless when no active action earns stock, but no proof is written here. Section 9 shows that capped and uncapped games can differ when stocks grow.
7. **Legality that depends on the opponent's stock.** This is treated for C2 only (Section 5.3).
8. **Costs or charges that scale with the stocks, more than two players.** Not studied. **Rules with a finite memory**, such as a limit on consecutive counters, are not covered here. `COUNTER_LIMITS.md` treats them: Theorem M (its Section 8) extends Theorem G to them, and Theorem L gives the law for limits on counters with an error bound.
9. **More than one resource per player.** There is a conjecture for one such game.

**Conjecture (two resources).** Player $i$ holds ammunition $a_i$ and shields $b_i$. Every attack costs one unit of ammunition and every named counter one shield. There are two attack levels, and a player may charge either stock. As the stocks grow in fixed proportions,

$$P\to\min\Bigl(1,\frac{a_1}{a_2+\min(b_2,a_1)}\Bigr)\ \text{ if }a_1+b_1>a_2+b_2,\qquad P\to\max\Bigl(0,1-\frac{a_2}{a_1+\min(b_1,a_2)}\Bigr)\ \text{ if }a_1+b_1<a_2+b_2 .$$

When shields suffice ($b_1\ge a_2$ and $b_2\ge a_1$) this is $a_1/(a_1+a_2)$. *There is no proof.* The numerical support is limited. The capped iteration depends on where it starts. At stock scales 6, 12, 24 and 42, the iterations from 0 and from 1 differ by up to .268, .156, .100 and .074 over the 1241 tested directions. The worst distance from the formula
to either of them is .161, .088, .055 and .041. The runs were stopped before full convergence. In the 55 directions with equal totals and scarce shields, which were left out of the test, the two starts differ by up to about .72 at every scale, so nothing is supported there. The prediction text (`two.txt`) and the solver file carry the same time stamp, so the
order of prediction and solution cannot be shown.

---

## 9. Tables with a decreasing predicted curve

These are 87 random tables and one deliberate table (attacks cost 1, counters pay 2). An earlier internal report claimed that in all 88 the value depends on how endless play is scored. **That claim was wrong** and is withdrawn. It came from stopping the iteration too early.

### 9.1 Two-sided hold (proved)

**Fact.** Suppose player 1 has an always-legal action $i$ with $b_{ij}=0$ for all $j$, and player 2 has an always-legal action $j$ with $a_{ij}=0$ for all $i$. Then the value at every state is exactly the score $\kappa$ of endless play, with any cap and without one.

*Proof.* Repeating $i$, player 1 never loses, so he gets at least $\kappa$. Repeating $j$, player 2 never lets player 1 win, so player 1 gets at most $\kappa$. $\square$

### 9.2 A certificate that needs supports only (proved)

Let stocks have a cap, so that there are finitely many states. Let $Y$ be a set of states in which every state has a finite **rank**, defined as follows. A win of player 1 has rank 0. A state of $Y$ may be given rank $r\ge1$ if the following procedure ends with all legal columns in $B$. Start with $B_0=\varnothing$. For $k=1,2,\dots$:

* let $A_k$ be the set of legal rows that, against every legal column outside $B_{k-1}$, neither lose nor leave $Y$ with positive probability;
* let $B_k$ be $B_{k-1}$ together with every legal column against which some row of $A_k$ reaches a rank below $r$ with positive probability.

**Claim.** From every state of $Y$ and for every $\beta>0$, player 1 wins with probability more than $1-\beta$, even if endless play counts as a loss. So the value is 1 for every score of endless play.

*Proof.* *One state.* At a state of rank $r$, give weight proportional to $\delta^k$ to the rows that enter at step $k$. Let the column $j$ enter $B$ at step $k$. A row of $A_k$ then lowers the rank with positive probability, and it has weight of order at least $\delta^k$. The rows that entered at steps up to $k$ are safe against $j$,
because $j\notin B_{k-1}$. So player 1 can lose or leave $Y$ only through rows of weight $O(\delta^{k+1})$. Hence for every ratio $\nu>0$ there is a mixture (take $\delta$ small) and a number $q>0$ such that, against every legal column, the probability $f$ that the rank falls is at least $q$, and the probability of losing or leaving $Y$ is at most $\nu f$.

*All states.* We may take $\beta\le1$. Let $R$ be the largest rank and $u_0=1$. For $r=1,\dots,R$ in turn, use the ratio $\nu_r=\beta u_{r-1}/8$. This fixes a common bound $q_r\in(0,1]$ for the states of rank $r$. Then put $u_r=q_ru_{r-1}/8$. Let $w=1-\beta(1-u_r)$ on rank $r$, $w=1$ at a win, and $w=0$ at a loss and outside $Y$. At a state of rank $r$, a fall of the
rank raises $w$ by at least $\beta(u_{r-1}-u_r)$. Any other move inside $Y$ lowers it by at most $\beta u_r$. Losing or leaving $Y$ lowers it by at most 1. So the expected change of $w$ is at least
$$f\beta u_{r-1}-\beta u_r-\nu_rf\ \ge\ f\beta u_{r-1}\bigl(1-\tfrac18-\tfrac18\bigr)\ >\ 0,$$
where $u_r\le fu_{r-1}/8$ was used. There are finitely many states, so the gain has a positive lower bound. As $w\le1$, play almost surely ends or leaves $Y$ after finitely many rounds. The final value of $w$ is 1 at a win and 0 otherwise, so player 1 wins with probability at least
$w(\text{start})=1-\beta(1-u_r)>1-\beta$. $\square$

### 9.3 Results for capped games (computed)

| Tables | Finding | Kind of evidence |
|---|---|---|
| 63 random | two-sided hold: the value is the score of endless play at every state, with or without a cap | exact, Section 9.1 |
| 22 random | one player wins with probability 1 from every state under every scoring, at caps 4, 8, 16 and 32 | exact, Section 9.2 (`growsure.out`) |
| r243 | both players can hold on 231 of 289 states at cap 16, so the value depends on the scoring there | exact |
| r175 | the same on 22 of 25 states at cap 4; dependence also seen at caps 8 and 16 | exact at cap 4, numerical at 8 and 16 |
| the deliberate table | the value does not depend on the scoring: certified widths $4\cdot10^{-9}$ at cap 8 and $2\cdot10^{-7}$ at cap 16 | floating point, with a residual bound (`growmid.out`) |

So with a cap, 65 of the 88 tables depend on the scoring and 23 do not. "Exact" means that only the supports of the table are used and no values are iterated.

### 9.4 Without a cap (conjectured)

For the 23 tables where every tested cap removes the dependence, we conjecture that without a cap the value does depend on the scoring, because stocks can run off to infinity. The evidence is an extrapolation. Bounds on the uncapped value come from boxes of side 16, 32, 64 and 128, with exits from the box scored 0 or 1. At stocks $(8,8)$ and box 128 their width is .197 for the
deliberate table and between .042 and .747 for the 22 random ones. The width falls more slowly at each doubling, but in some tables only slightly more slowly: the ratio of successive decreases is up to .98. So a limit of zero is not excluded.

---

## 10. Reproduction

Everything is in `research/universality/`. The scripts need Python with numpy and scipy, and a C compiler. Run them inside that folder, because they read and write files there. `sh build.sh` compiles the solvers, and no compiled files are stored. The scripts overwrite their stored outputs, so work in a copy to compare.

| Step | Command | Stored output |
|---|---|---|
| Predictions (about half a minute each) | `python predict.py det`, `python predict.py rand` | `pred_det.json`, `pred_rand.json` |
| Frozen test at stock 240 | `python run.py pred_det.json 0 1`, `python run.py pred_rand.json 0 1` | `rd.out`, `rr.out`, `res_det_0.json`, `res_rand_0.json` |
| Bounds without a cap, to 480 | `python enc_cert.py pred_det.json 0 1 540 100 D`, `python enc_cert.py pred_rand.json 0 1 540 80 R` | `ed.out`, `er.out`, `enc_D_0.json`, `enc_R_0.json` |
| The same to 1920 | `python enc_cert.py pred_det.json 0 1 2140 12 L hits_asym leak_both_.05 leak_one cover outcome_costs2 two_tops`, `python enc_cert.py pred_rand.json 0 1 2140 40 LR r106_var` | `long_det.out`, `long_rand.out`, `enc_L_0.json`, `enc_LR_0.json` |
| Tables of Section 7.2 | `python mktab.py` | `tables.out` |
| Sampled check of inequality (2) | `python key.py` | `key.out` |
| Sampled check of C2 with the affordability rule | `python sub.py` | `sub.out` |
| Endpoint condition | `python ends.py` | `ends.out` |
| Closed forms and the mixtures of Section 5.3 | `python check_text.py` | `check_text.out` |
| Closed form for hit chances; income 2 | `python form.py` | `form.out` |
| Section 9: certificates, brackets, boxes | `python growsure.py 4,8,16,32`, `python growcert.py 0 1 8,16`, `python growmid.py`, `python growopen.py 0`, `python growopen.py 1` | `growsure.out`, `growsure.json`, `growcert.out`, `growmid.out`, `go0.out`, `go1.out`, `growopen_0.json`, `growopen_1.json` |
| Always-legal actions, zero stock, widths | `python checks.py` (after `growopen.py`) | `checks.out` |
| Zero stock with other weak counters (Section 6.3); prints lower and upper bounds at $s=60,120,240$ | `python -c "from enc_cert import *; [print(i,w,[enc(bozan([1,3],[w,-i],[1,3],[w,-i]),250,v,1e-11,250)[0][0,[60,120,240]] for v in (0,1)]) for i in (1,2) for w in (-i,0,1)]"` | not stored |
| Two resources | `./two_rep 12 150 0`, `./two_rep 12 150 1`, likewise for 6 and 24, and with 70 sweeps for 42; then `python startdep.py 6 12 24 42` | `two.out` |

`RULE.txt` is the decision rule and `two.txt` the two-resource prediction, both as frozen. `FROZEN.sha` holds their hashes and those of the two prediction files, and `shasum -c FROZEN.sha` still passes. The files `growfix.py`, `uni.py`, `cases.py` and `stagexy.c` are used by the scripts above.
The runs behind `two.out` were not repeated for this file; only the summary script was run again on the stored values.

---

## 11. Audit and changes

**What was audited.** The second AI audit read the version with file time 15:27 on 24 December 2026. That version was not committed to version control. The audit went step by step through the bounded correction (Lemma M1), the smoothing, the uniform margin up to $z=1$, the order in which $\theta$ and $s_0$ are chosen, the submartingale and endless-play argument, the exchange of players, the affordability step with all rows of its table and the case $m<c_2$, and the certificate of Section 9.2. It recommended a minor revision, with seven points. It found no counterexample to Theorem G.

**What was changed after it.**

1. *Section 6.3.* The numbers for zero stock had been given without the price of the weak counter. They hold only if that counter pays too. The full cost table is now stated, with the free and the costly weak counter added.
2. *Corollary G6(a).* The old statement was false when $\mathrm{val}\,T(p)$ has no zero in $(0,1)$. The hypothesis "non-empty" was added, and the empty case is now stated and proved separately. Part (b) is unchanged.
3. *Opening and Section 2.2.* The opening now names the conditions on the curve. The gloss "both stocks shrink in the same proportion" was wrong in general and was replaced. The audit suggested Section 6.3 as a place where balanced play can raise both stocks. Under the hypothesis $c_1c_2>e_1e_2$ it cannot, and a short proof was added there. The example now used is the deliberate table of Section 9.
4. *Numbering.* The former Lemmas G1, G2, G3 are now M1, M2, M3. The corollaries keep their numbers.
5. *Corollaries G3 and G5.* Both now say $0<z<1$ and exclude the jump. G3(b) now covers $d_1\ge c_1$. The same exclusion was written out in Corollary G1.
6. *Section 3.7.* The score of endless play and the player whose win is bounded are now stated.
7. *The account of the checking,* here, at the top and in Section 7.3.

No proved statement had to be downgraded to a conjecture. The new passages were written by an AI system and have not been checked by a separate referee. This applies to the empty case of G6(a), the case $d_1\ge c_1$ of G3(b), the shrinking argument and the exact zeros in Section 6.3, and the wording in Sections 2.2 and 3.7.
