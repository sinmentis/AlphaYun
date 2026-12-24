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
from src.model.env import YunEnv
from src.model.agent import Agent, tabular_Q
from src.model.checkpoint import save_model, save_solution
from src.model.cli import add_rule_arguments, report, rule_from_args
from src.model.exact import Solution, Table, as_table, best_response, exploitability, most_states, solve, solve_on_boxes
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
    start = env.rule.encode_state(*env.rule.start)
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
    State-level double oracle: keep a set of actions for every state and player, solve the game
    restricted to these sets, add the exact best responses to the solution, repeat. Stops when
    the exact exploitability is below tol in every state.

    If the best responses have nothing new to add, all legal actions are added in the states
    where the solution can be exploited: without discount the policy found for a restricted game
    can lose to a response inside that game (for example one that waits). If that adds nothing
    either, the whole game is solved and the search ends.
    """
    rng = np.random.default_rng() if rng is None else rng
    table = as_table(rule, gamma)
    states = np.arange(table.n)

    def pure(legal):  # a random pure strategy
        actions = np.zeros_like(legal)
        actions[states, (rng.random(legal.shape) * legal).argmax(-1)] = True
        return actions

    def respond(T, policy):
        try:
            return best_response(T, policy, gamma)
        except ArithmeticError:  # the response is still a good candidate, but its value is not known
            return np.ones(T.n), best_response(T, policy, gamma, max_error=np.inf)[1]

    # the sets of actions of both players, by the states of player 1
    actions = pure(table.legal)
    actions2 = actions[table.swap] if table.symmetric else pure(table.legal2)
    expls = []
    pbar = tqdm(range(1, num_iters + 1), desc="Iter", position=0)
    for niter in pbar:
        solution = solve(table.restricted(actions, actions2), gamma, strict=False)
        conceded, response = respond(table, solution.policy2)
        secured, response2 = (conceded, response) if table.symmetric else respond(table.mirror, solution.policy)
        secured = -secured[table.swap]
        expl = (conceded - secured) / 2
        expls.append(expl.max())
        size = actions.sum() + actions2.sum()
        pbar.set_description(f"max expl={expls[-1]:.2e}, actions={size}/{table.legal.sum() + table.legal2.sum()}| Iter")
        if expls[-1] < tol:
            break
        more, more2 = actions | (response[:table.n] > 0), actions2 | (response2[table.swap] > 0)
        if more.sum() + more2.sum() == size:
            weak = (expl > tol)[:, None]
            more, more2 = actions | (table.legal & weak), actions2 | (table.legal2 & weak)
            if more.sum() + more2.sum() == size:
                break
        actions, actions2 = more, more2
    if expls[-1] >= tol:
        print(f"stopped after {niter} iterations, exploitability {expls[-1]}")
    solution = Solution(table.rule, (secured + conceded) / 2, secured, conceded, solution.policy, solution.policy2,
                        secured, conceded, niter)
    return {
        "nash": solution.policy,
        "value": solution.value,
        "actions": actions,
        "expl": expls,
        "solution": solution,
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
    parser.add_argument('--gamma', type=float, default=None,
                        help="discount (default: 1 for do, 0.9 for the Q-learning of psro)")
    parser.add_argument('--payoff_gamma', type=float, default=1.0,
                        help="(psro) discount of the payoffs between strategies")
    add_rule_arguments(parser)

    args = parser.parse_args()
    rule = rule_from_args(parser, args)
    if args.algo == "psro" and (rule.n_states is None or not rule.symmetric):
        parser.error("psro is the historical baseline, only for equal players and a finite energy cap, "
                     "for example --rule report")

    if args.seed is None:
        args.seed = int(time.time())
    if args.gamma is None:
        args.gamma = 1.0 if args.algo == "do" else 0.9
    print("running with seed", args.seed)

    print("args:", args)
    print("rule:", rule)

    print("Training...")
    start = time.time()
    if args.algo == "do":
        rng = np.random.default_rng(args.seed)
        if rule.n_states is None or rule.n_states > most_states(rule):
            # the double oracle takes the place of the solver on every box
            try:
                solution = solve_on_boxes(rule, gamma=args.gamma, strict=False, solver=lambda table, gamma, **_:
                                          double_oracle(table, gamma=gamma, rng=rng)["solution"])
            except ValueError as e:  # too many states
                parser.error(str(e))
            save_solution(args.model_file, rule, solution, gamma=args.gamma, seed=args.seed)
        else:
            data = double_oracle(rule, gamma=args.gamma, rng=rng)
            solution = data.pop("solution")
            save_solution(args.model_file, rule, solution, gamma=args.gamma, seed=args.seed, actions=data["actions"],
                          expl=data["expl"])
        report(rule, solution)
    else:
        # the original environment: at most 20 steps, a repeated state ends the game as a draw
        env = YunEnv(rule=rule, max_episode_steps=20, truncate_revisits=True)
        env.reset(seed=args.seed) # all random numbers come from env.np_random
        data = PSRO_Q(env, num_iters=args.num_iters, num_steps_per_iter = args.num_steps_per_iter, eps=args.eps, alpha=args.step_size,
                      gamma=args.gamma, payoff_gamma=args.payoff_gamma)
        save_model(args.model_file, rule, gamma=args.gamma, seed=args.seed, **data)

    print("Training complete, model saved at {}, elapsed {}s".format(args.model_file, round(time.time() - start, 2)))
