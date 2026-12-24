"""
Script for model evaluation and analysis
rlsn 2024
"""
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from src.model.env import YunEnv
from src.model.agent import Agent
from src.model.checkpoint import load_model
from src.model.cli import add_rule_arguments, rule_from_args, rule_given, solved_model
from src.model.exact import evaluate, exploitability
from src.model.limit import LAWS, law_name, limit_law
import argparse, time, itertools
from pathlib import Path
from scipy.linalg import schur


def energy_grid(x, rule):
    """sum a statistic of the non-terminal states over the defence counters -> [S1, S2]"""
    return np.asarray(x)[:rule.n_states].reshape(*rule.shape[:2], -1).sum(-1)


def show_grid(grid, title, cmap="Reds", sign=1):
    """picture of a statistic [S1, S2]"""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(sign * grid, cmap=cmap)
    ax.set_title(title)
    ax.set_xticks(np.arange(grid.shape[1]))
    ax.set_xlabel("S2")
    ax.set_yticks(np.arange(grid.shape[0]))
    ax.set_ylabel("S1")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, round(grid[i, j], 2), ha="center", va="center", color="w")
    fig.tight_layout()


def mean_value(state_return, state_count, rule):
    """average result of the games that visited each state, unfinished games count as 0"""
    return energy_grid(state_return, rule) / np.maximum(energy_grid(state_count, rule), 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_file', type=str, default=None,
                        help="filename of the model (default: Qh.npz if it exists and no rule is given, else the solution of the rule)")
    parser.add_argument('--seed', type=int, help="set seed", default=None)
    parser.add_argument('--run', action='store_true', help="run example match with lastest moddel")
    parser.add_argument('-r', action='store_true', help="start match with random initial states")
    parser.add_argument('--exact', action='store_true', help="print exact values and exploitability of the model")
    parser.add_argument('--gamma', type=float, help="discount used by --exact", default=1.0)
    parser.add_argument('--stats', action='store_true', help="run state analysis")
    parser.add_argument('-s', type=int, help="grid size of the stats to display", default=None)
    parser.add_argument('--tour', action='store_true', help="run tournament")
    parser.add_argument('--selfplay', action='store_true', help="run self play")
    parser.add_argument('--num_matches', type=int, help="number of self play matches", default=100000)
    parser.add_argument('--max_steps', type=int, help="matches longer than this count as unfinished (a draw)", default=100)

    add_rule_arguments(parser)
    args = parser.parse_args()
    if args.seed is not None:
        seed = args.seed
    else:
        seed = int(time.time())
    print("running with seed", seed)

    # the model file says which rule the model was made for
    if args.model_file is None:
        try:
            trained = Path("Qh.npz")  # what train.py writes by default
            use_trained = trained.exists() and not rule_given(args)
            args.model_file = trained if use_trained else solved_model(rule_from_args(parser, args))
        except ValueError as e:  # too many states
            parser.error(str(e))
    elif rule_given(args):
        parser.error("the rule is stored in the model file, so use either --model_file or the settings of a rule")
    real_rule, model = load_model(args.model_file, allow_pickle=True)
    box = tuple(map(int, model["box"])) if "box" in model else None
    rule = real_rule if box is None else real_rule.capped(*box)
    nash = model.get('nash')
    nash2 = model.get('nash2', nash)  # policy of player 2, if the rule is not symmetric
    Pi = model.get('pi')
    print("model loaded from {}, {}, policy {}".format(args.model_file, real_rule, nash.shape))
    if box is not None:
        print(f"solved for energies up to {box[0]} and {box[1]}; sampled games use these as caps")

    env = YunEnv(rule=rule, max_episode_steps=args.max_steps)
    env.reset(seed=seed)
    rng = env.np_random  # the one source of random numbers

    if args.exact:
        expl = np.round(exploitability(real_rule, nash, nash2, args.gamma, box), 9) + 0.0
        no_defence = [[rule.encode_state(s1, s2) for s2 in range(rule.shape[1])] for s1 in range(rule.shape[0])]
        print(f"exact exploitability at gamma={args.gamma}")
        print(f"\tstart of the game: {expl[rule.encode_state(*rule.start)]:.6f}")
        print(f"\tuniform start states: {expl.mean():.6f}")
        print(f"\tworst start state: {expl.max():.6f}")
        print("value V(s1,s2) of the model against itself, rows s1, no defences played yet")
        print(np.round(evaluate(rule, nash, nash2, args.gamma)[no_defence], 3) + 0.0)
        law = law_name(real_rule)
        print(f"limit for large energies: {law}, {LAWS[law]}")
        if law != "none":
            s1, s2 = np.indices(rule.shape[:2])
            print("2P-1 by this law, to compare with V (it says nothing exact about small energies)")
            print(np.round(2 * limit_law(real_rule, s1, s2) - 1, 3) + 0.0)

    if args.run:
        P1 = Agent(nash, name='p1', rng=rng)

        P2 = Agent(nash2, name='p2', rng=rng)

        observation, info = env.reset(seed=None, opponent=P2, train=args.r)
        print("Example match:")
        print(0, info)
        for i in range(1, 100):
            action = P1.step(observation, Amask=env.available_actions(observation))
            observation, reward, terminated, truncated, info = env.step(action)
            print(i, info)
            if terminated or truncated:
                break

    if args.stats:
        # some analysis at particular states
        Na = env.action_space.n
        grid1, grid2 = [n if args.s is None else min(args.s, n) for n in rule.shape[:2]]
        action_labels = ["C"]+[f"A{i+1}" for i in range(rule.level)]+[f"D{i+1}" for i in range(rule.level)]

        # state-action value grid; the second figure shows player 2 if his rule is different
        for player, policy, view in ((1, nash, rule), (2, nash2, rule.mirror))[:1 if rule.symmetric else 2]:
            rows, cols = (grid1, grid2) if player == 1 else (grid2, grid1)
            fig, axs = plt.subplots(rows, cols, figsize=(10, 10), squeeze=False)
            fig.suptitle(f"Behavioral Strategy of {args.model_file}" + ("" if rule.symmetric else f", player {player}"))
            for S1 in range(rows):
                for S2 in range(cols):
                    S = view.encode_state(S1, S2)  # no defences played yet

                    if len(policy.shape)==3:
                        mean = policy.mean(0)
                        std = policy.std(0)
                        axs[S1,S2].bar(np.arange(Na)+1,mean[S],yerr=std[S], alpha=0.5)
                    else:
                        axs[S1,S2].bar(np.arange(Na)+1,policy[S], alpha=0.5)

                    axs[S1,S2].text(Na//2+1, 0.5, f"({S1},{S2})",
                                ha="center", va="center", color="black", alpha=0.15, fontsize=20, weight='bold')
                    axs[S1,S2].set_xticks(np.arange(policy.shape[-1])+1,action_labels)
                    axs[S1,S2].set_ylim(0, 1)
                    axs[S1,S2].grid()

                    if S1==rows-1:
                        axs[S1,S2].set_xlabel("A")
                    else:
                        axs[S1, S2].xaxis.set_ticklabels([])
                    if S2 == 0:
                        axs[S1, S2].set_ylabel("pi(a|s)")
                    else:
                        axs[S1, S2].yaxis.set_ticklabels([])

            fig.tight_layout()
        plt.show()

    if args.tour and Pi is None:
        parser.error("--tour needs a model with a population (train.py --algo psro)")

    if args.tour:
        num_matches_per_pair = 200
        num_models = 20
        random_start = args.r
        pi = Pi[:num_models]
        NP = pi.shape[0]
        R = np.zeros([NP, NP])
        state_freq = np.zeros(env.observation_space.n)
        state_return = np.zeros(env.observation_space.n)
        state_count = np.zeros(env.observation_space.n)
        win_last_state_freq = np.zeros(env.observation_space.n)
        tot_matches = num_matches_per_pair * (1 + NP) * NP / 2
        print("running tournament, total matches: {}".format(tot_matches))

        for i in tqdm(range(NP), position=0):
            for j in tqdm(range(NP), position=1, leave=False):
                if j < i:
                    R[i, j] = -R[j, i]
                    continue
                for k in range(num_matches_per_pair):
                    P1 = Agent(pi[i], mode='prob', rng=rng)
                    P2 = Agent(pi[j], mode='prob', rng=rng)

                    observation, info = env.reset(opponent=P2, train=random_start)
                    Lt = [info]
                    for t in itertools.count():
                        action = P1.step(observation, Amask=env.available_actions(observation))
                        observation, reward, terminated, truncated, info = env.step(action)
                        Lt.append(info)
                        state_freq[observation] += 1
                        if terminated or truncated:
                            R[i, j] += reward
                            visited = list(set([inf["observation"] for inf in Lt]))
                            state_return[visited] += reward
                            state_count[visited] += 1
                            if reward == 1:
                                win_last_state_freq[Lt[-2]["observation"]] += 1
                            break

        R /= num_matches_per_pair
        tot = R.sum(1) / NP

        # schur decomp
        fig, ax = plt.subplots(figsize=(6, 6))
        T, Z = schur(R, output='complex')
        cm = plt.get_cmap("RdBu_r")
        ax.set_title("First 2 components by Schur decomposition")
        col = (tot.max() - tot) / (tot.max() - tot.min())
        ax.scatter(Z.real[:, 0], Z.real[:, 1], marker='o', c=cm([int(c * 255) for c in col]))
        fig.tight_layout()

        # evaluation matrix

        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(-R, cmap="RdBu_r")
        ax.set_title("Evaluation matrix")

        ax.set_xticklabels([])
        ax.set_yticklabels([])

        fig.tight_layout()

        # state visit
        state_freq = energy_grid(state_freq, rule)
        state_freq /= state_freq.sum()

        show_grid(state_freq, "State visit frequency")

        # winner last state
        win_last_state_freq = energy_grid(win_last_state_freq, rule)
        win_last_state_freq /= max(win_last_state_freq.sum(), 1)

        show_grid(win_last_state_freq, "Winner last state frequency")

        # V(s)
        state_value = mean_value(state_return, state_count, rule)
        show_grid(state_value, "State-value V(s) @ varying states", "RdBu_r", -1)

        # stats
        plt.show()

    if args.selfplay:
        N = args.num_matches
        print(f"running selfplay {N} times")
        P1 = Agent(nash, mode='prob', rng=rng)
        P2 = Agent(nash2, mode='prob', rng=rng)
        rewards = []
        length = []
        state_freq = np.zeros(env.observation_space.n)
        state_return = np.zeros(env.observation_space.n)
        state_count = np.zeros(env.observation_space.n)
        win_last_state_freq = np.zeros(env.observation_space.n)
        for i in tqdm(range(N)):
            observation, info = env.reset(opponent=P2, train=args.r)
            Lt = [info]
            for t in itertools.count():
                action = P1.step(observation, Amask=env.available_actions(observation))
                observation, reward, terminated, truncated, info = env.step(action)
                Lt.append(info)
                state_freq[observation] += 1
                if terminated or truncated:
                    rewards += [reward]
                    length += [env._i_step]
                    visited = list(set([inf["observation"] for inf in Lt]))
                    state_return[visited] += reward
                    state_count[visited] += 1
                    if reward == 1:
                        win_last_state_freq[Lt[-2]["observation"]] += 1
                    break

        # state visit
        state_freq = energy_grid(state_freq, rule)
        state_freq /= state_freq.sum()

        show_grid(state_freq, "State visit frequency")

        # winner last state
        win_last_state_freq = energy_grid(win_last_state_freq, rule)
        win_last_state_freq /= max(win_last_state_freq.sum(), 1)

        show_grid(win_last_state_freq, "P1 Winning state frequency")

        # V(s)
        state_value = mean_value(state_return, state_count, rule)
        show_grid(state_value, "State-value V(s) @ varying states", "RdBu_r", -1)

        rewards = np.array(rewards)
        win = rewards[rewards > 0].shape[0]
        loss = rewards[rewards < 0].shape[0]
        print(f"total match finished within {env.max_episode_steps} steps: {win+loss}/{len(rewards)}")
        print(f"win/loss={win}/{loss}")
        print(f"mean length = {np.average(length)} +- {np.std(length)/np.sqrt(len(length))}")
        print(f"mean reward = {np.average(rewards)} +- {np.std(rewards)/np.sqrt(len(rewards))}")
        plt.show()
