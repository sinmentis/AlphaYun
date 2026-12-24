"""
Script for model training
rlsn 2024

Two methods:
    do    state-level double oracle with exact best responses; stops at an equilibrium, which
          is checked by its exact exploitability
    psro  the original PSRO with Q-learning, kept as a historical baseline. It mixes pure
          strategies state by state, which is not the mixture found by the meta-game, and it
          does not converge to an equilibrium (see "expl" in its output)
"""
from src.model.env import YunEnv, Rule
from src.model.agent import Agent, tabular_Q
from src.model.checkpoint import save_model
from src.model.exact import Table, best_response, exploitability, solve
import numpy as np
import argparse, time, itertools
from tqdm import tqdm
from scipy.optimize import linprog


def solve_nash(R_matrix):
    A_ub = R_matrix
    D = A_ub.shape[0]
    b_ub = np.zeros(D)
    A_eq = np.zeros([D, D])
    b_eq = np.zeros(D)
    A_eq[0,:]=1
    b_eq[0]=1
    c=np.ones(D)
    re=linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0,1))
    if not re.success:
        raise RuntimeError(f"meta-game LP failed: {re.message}")
    nash_p = np.maximum(re.x,0) # just to make sure non-negative weights
    return nash_p


def estimate_reward(env, num_episodes, p1, p2, gamma=1.0):
    R = 0
    for i in range(num_episodes):
        state, info = env.reset(opponent=p2, train=True)
        for t in itertools.count():
            action = p1.step(state, Amask=env.available_actions(state))
            state, r, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                R += gamma ** t * r
                break
    return R / num_episodes

def population_regret(env, nash_pi, pi, Ne=300, gamma=1.0):
    """
    Average over the population pi of its members' clipped payoff against nash_pi. This was
    reported as "exploitability", but it is not: it only asks strategies that nash_pi was built
    from, and with few episodes it mostly measures the clipped sampling noise. The real thing
    is src.model.exact.exploitability.
    """
    R = 0
    nash_agent = Agent(nash_pi, rng=env.np_random)
    for i in tqdm(range(pi.shape[0]), desc="Computing population regret", position=1, leave=False):
        R += max(estimate_reward(env, Ne, Agent(pi[i], rng=env.np_random), nash_agent, gamma), 0)
    return R / pi.shape[0]


def gamescape(env, pi, Ne, gamma=1.0):
    R = np.zeros([len(pi), len(pi)])
    for i in tqdm(range(len((pi))), desc="Computing gamescape", position=1, leave=False):
        for j in range(len(pi)):
            if j <= i:
                R[i, j] = -R[j, i]
                continue
            R[i, j] = estimate_reward(env, Ne, Agent(pi[i], rng=env.np_random), Agent(pi[j], rng=env.np_random), gamma)
    return R

def PSRO_Q(env, num_iters=1000, num_steps_per_iter = 10000, eps=0.1, alpha=0.1, save_interval=1, evaluation_episodes=10,
           gamma=0.9, payoff_gamma=1.0):
    """
    Historical baseline. gamma is the discount of the Q-learning oracle, payoff_gamma that of
    the payoffs between strategies; the original used 0.9 and 1, two different objectives.
    "expl" in the result is the exact undiscounted exploitability at the start of the game,
    "pop_regret" the number that the original called exploitability.
    """
    rng = env.np_random
    table = Table(env.rule)
    start = env.rule.encode_state(env.rule.init_energy, env.rule.init_energy)
    # initialize a random pure strategy
    tmp = rng.random((env.observation_space.n,env.action_space.n))*env.action_matrix
    pi = np.eye(env.action_space.n)[tmp.argmax(-1)]
    pi = np.expand_dims(pi,0)
    expls = []
    pop_regrets = []
    divs = []
    pbar = tqdm(range(1,num_iters+1), desc="Iter", position=0)
    for niter in pbar:
        # compute nash
        R = gamescape(env, pi, evaluation_episodes, payoff_gamma)
        nash_p = solve_nash(R)
        nash_pi = nash_p.reshape(-1, 1, 1) * pi
        nash_pi = nash_pi.sum(0)

        nash_pi[env.rule.n_states:] = 1 # terminal states, never played

        # eval exploitability
        pop_regret = population_regret(env, nash_pi, pi, Ne=10, gamma=payoff_gamma)
        expl = exploitability(table, nash_pi)[start]

        div = (nash_p.reshape(1,-1)@np.maximum(R,0)@nash_p.reshape(-1,1))[0,0]

        # save data
        if niter%save_interval==0:
            expls.append(expl)
            pop_regrets.append(pop_regret)
            divs.append(div)
        pbar.set_description(f"expl={round(expl,4)}, pop_regret={round(pop_regret,4)}, div={round(div,4)}| Iter")
        pbar.refresh()

        if niter==num_iters:
            break # a further strategy would never be evaluated

        # train a new agent

        # reset Q
        Q = rng.standard_normal((env.observation_space.n,env.action_space.n))*1e-2
        Q[-env.n_ternimal:] = 0 # terminal states to 0

        env.reset(opponent=Agent(nash_pi, rng=rng), train=True)
        Q = tabular_Q(env, num_steps_per_iter, Q=Q, discount=gamma, epsilon=eps, alpha=alpha, eval_interval=-1, rng=rng)
        beta = (Q-Q.min(-1,keepdims=1)+1)*env.action_matrix #to mask out non-actions
        beta = np.eye(env.action_space.n)[beta.argmax(-1)]

        # append strategy
        pi = np.concatenate([pi,np.expand_dims(beta,0)],0)

    data = {
        "nash":nash_pi,
        "pi":pi,
        "R":R,
        "expl":expls,
        "pop_regret":pop_regrets,
        "div":divs
    }
    return data


def double_oracle(rule, num_iters=1000, gamma=1.0, tol=1e-8, rng=None):
    """
    State-level double oracle: keep a set of actions for every state, solve the game restricted
    to these sets, add the exact best response to the solution, repeat. Stops when the exact
    exploitability is below tol in every state.

    Undiscounted restricted games can converge very slowly (with few actions the players may
    circle for long), so they are only solved roughly. This is safe, because the test for
    stopping does not depend on it. If the best response has nothing new to add, the solution
    is refined. If it is accurate already, all legal actions are added in the states where it
    can be exploited: without discount the policy found for a restricted game can lose to a
    response inside that game (for example one that waits), so refining would never end.
    """
    rng = np.random.default_rng() if rng is None else rng
    table = Table(rule)
    # start from a random pure strategy
    actions = np.zeros_like(table.legal)
    actions[np.arange(table.n), (rng.random(table.legal.shape) * table.legal).argmax(-1)] = True
    expls = []
    solver_iter = 100
    pbar = tqdm(range(1, num_iters + 1), desc="Iter", position=0)
    for niter in pbar:
        solution = solve(table, gamma, max_iter=solver_iter, actions=actions, strict=False)
        # rough solutions can be ill-conditioned; that does not matter for a response, only at the end
        value, response = best_response(table, solution.policy, gamma, max_error=1e-2)
        expl = (value + value[table.swap]) / 2
        if expl.max() < tol:
            expl = exploitability(table, solution.policy, gamma)
        expls.append(expl.max())
        pbar.set_description(f"max expl={expls[-1]:.2e}, actions={actions.sum()}/{table.legal.sum()}| Iter")
        if expls[-1] < tol:
            break
        more = actions | (response[:table.n] > 0)
        if (more == actions).all():
            if solution.iterations == solver_iter:
                solver_iter *= 4
            else:
                more = actions | (table.legal & (expl > tol)[:, None])
        actions = more
    else:
        print(f"stopped after {num_iters} iterations, exploitability {expls[-1]}")
    return {
        "nash": solution.policy,
        "value": solution.value,
        "actions": actions,
        "expl": expls,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', choices=["do", "psro"], default="do",
                        help="do: state-level double oracle, psro: historical baseline")
    parser.add_argument('--seed', type=int, help="set seed", default=None)
    parser.add_argument('--model_file', type=str, help="filename of the model to be saved", default="Qh.npz")
    parser.add_argument('--num_iters', type=int, help="(psro) number of total training iterations", default=20)
    parser.add_argument('--num_steps_per_iter', type=int, help="(psro) number of training steps for each iteration",
                        default=20000)

    parser.add_argument('--step_size', type=float, help="(psro) learning rate alpha", default=0.1)
    parser.add_argument('--eps', type=float, help="(psro) hyperparameter epsilon for epsilon greedy policy", default=0.1)
    parser.add_argument('--Smax', type=int, help="max energy level of the game", default=5)
    parser.add_argument('--Amax', type=int, help="max attack level of the game", default=3)
    parser.add_argument('--max_defence', type=int, help="defences allowed in a row (default: no limit)", default=None)
    parser.add_argument('--gamma', type=float, default=None,
                        help="discount (default: 1 for do, 0.9 for the Q-learning of psro)")
    parser.add_argument('--payoff_gamma', type=float, default=1.0,
                        help="(psro) discount of the payoffs between strategies")

    args = parser.parse_args()

    if args.seed is None:
        args.seed = int(time.time())
    if args.gamma is None:
        args.gamma = 1.0 if args.algo == "do" else 0.9
    print("running with seed", args.seed)

    rule = Rule(n_max_energy=args.Smax, level=args.Amax, init_energy=1, max_defence=args.max_defence)

    print("args:", args)

    print("Training...")
    start = time.time()
    if args.algo == "do":
        data = double_oracle(rule, gamma=args.gamma, rng=np.random.default_rng(args.seed))
    else:
        # the original environment: at most 20 steps, a repeated state ends the game as a draw
        env = YunEnv(rule=rule, max_episode_steps=20, truncate_revisits=True)
        env.reset(seed=args.seed) # all random numbers come from env.np_random
        data = PSRO_Q(env, num_iters=args.num_iters, num_steps_per_iter = args.num_steps_per_iter, eps=args.eps, alpha=args.step_size,
                      gamma=args.gamma, payoff_gamma=args.payoff_gamma)

    save_model(args.model_file, rule, gamma=args.gamma, seed=args.seed, **data)

    print("Training complete, model saved at {}, elapsed {}s".format(args.model_file, round(time.time() - start, 2)))
