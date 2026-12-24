"""
Script for model evaluation and analysis
rlsn 2024
"""
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from src.model.env import YunEnv, Rule
from src.model.agent import Agent
from src.model.checkpoint import load_model
from src.model.exact import Table, evaluate, exploitability
import argparse, time, itertools
from scipy.linalg import schur


def energy_grid(x, rule):
    """sum a statistic of the non-terminal states over the defence counters -> [S1, S2]"""
    ns = rule.n_max_energy + 1
    return np.asarray(x)[:rule.n_states].reshape(ns, ns, -1).sum(-1)


def mean_value(state_return, state_count, rule):
    """average result of the games that visited each state, unfinished games count as 0"""
    return energy_grid(state_return, rule) / np.maximum(energy_grid(state_count, rule), 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_file', type=str, help="filename of the model", default="Qh.npz")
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

    args = parser.parse_args()
    if args.seed is not None:
        seed = args.seed
    else:
        seed = int(time.time())
    print("running with seed", seed)

    # the model file says which rule the model was made for
    rule, model = load_model(args.model_file, allow_pickle=True)
    nash = model.get('nash')
    Pi = model.get('pi')
    print("model loaded from {}, {}, policy {}".format(args.model_file, rule, nash.shape))

    env = YunEnv(rule=rule, max_episode_steps=args.max_steps)
    env.reset(seed=seed)
    rng = env.np_random  # the one source of random numbers

    if args.exact:
        table = Table(rule)
        expl = np.round(exploitability(table, nash, args.gamma), 9) + 0.0
        ns = rule.n_max_energy + 1
        no_defence = [[rule.encode_state(s1, s2) for s2 in range(ns)] for s1 in range(ns)]
        print(f"exact exploitability at gamma={args.gamma}")
        print(f"\tstart of the game: {expl[rule.encode_state(rule.init_energy, rule.init_energy)]:.6f}")
        print(f"\tuniform start states: {expl.mean():.6f}")
        print(f"\tworst start state: {expl.max():.6f}")
        print("value V(s1,s2) of the model against itself, rows s1, no defences played yet")
        print(np.round(evaluate(table, nash, nash, args.gamma)[no_defence], 3) + 0.0)

    if args.run:
        P1 = Agent(nash, name='p1', rng=rng)

        P2 = Agent(nash, name='p2', rng=rng)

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
        grid_size = args.s if args.s is not None else rule.n_max_energy+1
        action_labels = ["C"]+[f"A{i+1}" for i in range(rule.level)]+[f"D{i+1}" for i in range(rule.level)]

        # state-action value grid
        fig, axs = plt.subplots(grid_size, grid_size, figsize=(10, 10))
        fig.suptitle(f"Behavioral Strategy of {args.model_file}")
        for S1 in range(grid_size):
            for S2 in range(grid_size):
                S = rule.encode_state(S1, S2)  # no defences played yet

                if len(nash.shape)==3:
                    mean = nash.mean(0)
                    std = nash.std(0)
                    axs[S1,S2].bar(np.arange(Na)+1,mean[S],yerr=std[S], alpha=0.5)
                else:
                    axs[S1,S2].bar(np.arange(Na)+1,nash[S], alpha=0.5)

                axs[S1,S2].text(Na//2+1, 0.5, f"({S1},{S2})",
                            ha="center", va="center", color="black", alpha=0.15, fontsize=20, weight='bold')
                axs[S1,S2].set_xticks(np.arange(nash.shape[-1])+1,action_labels)
                axs[S1,S2].set_ylim(0, 1) 
                axs[S1,S2].grid()
                
                if S1==grid_size-1:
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
        ns = env.rule.n_max_energy + 1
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

        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(state_freq, cmap="Reds")
        ax.set_title("State visit frequency")
        ax.set_xticks(np.arange(ns), np.arange(ns))
        ax.set_xlabel("S2")
        ax.set_yticks(np.arange(ns), np.arange(ns))
        ax.set_ylabel("S1")
        for i in range(ns):
            for j in range(ns):
                text = ax.text(j, i, round(state_freq[i, j], 2),
                               ha="center", va="center", color="w")
        fig.tight_layout()

        # winner last state
        win_last_state_freq = energy_grid(win_last_state_freq, rule)
        win_last_state_freq /= max(win_last_state_freq.sum(), 1)

        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(win_last_state_freq, cmap="Reds")
        ax.set_title("Winner last state frequency")
        ax.set_xticks(np.arange(ns), np.arange(ns))
        ax.set_xlabel("S2")
        ax.set_yticks(np.arange(ns), np.arange(ns))
        ax.set_ylabel("S1")
        for i in range(ns):
            for j in range(ns):
                text = ax.text(j, i, round(win_last_state_freq[i, j], 2),
                               ha="center", va="center", color="w")
        fig.tight_layout()

        # V(s)
        state_value = mean_value(state_return, state_count, rule)
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(-state_value, cmap="RdBu_r")
        ax.set_title("State-value V(s) @ varying states")
        ax.set_xticks(np.arange(ns), np.arange(ns))
        ax.set_xlabel("S2")
        ax.set_yticks(np.arange(ns), np.arange(ns))
        ax.set_ylabel("S1")
        for i in range(ns):
            for j in range(ns):
                text = ax.text(j, i, round(state_value[i, j], 2),
                               ha="center", va="center", color="w")
        fig.tight_layout()

        # stats
        plt.show()

    if args.selfplay:
        N = args.num_matches
        print(f"running selfplay {N} times")
        P1 = Agent(nash, mode='prob', rng=rng)
        P2 = Agent(nash, mode='prob', rng=rng)
        rewards = []
        length = []
        ns = env.rule.n_max_energy + 1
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

        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(state_freq, cmap="Reds")
        ax.set_title("State visit frequency")
        ax.set_xticks(np.arange(ns), np.arange(ns))
        ax.set_xlabel("S2")
        ax.set_yticks(np.arange(ns), np.arange(ns))
        ax.set_ylabel("S1")
        for i in range(ns):
            for j in range(ns):
                text = ax.text(j, i, round(state_freq[i, j], 2),
                               ha="center", va="center", color="w")
        fig.tight_layout()

        # winner last state
        win_last_state_freq = energy_grid(win_last_state_freq, rule)
        win_last_state_freq /= max(win_last_state_freq.sum(), 1)

        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(win_last_state_freq, cmap="Reds")
        ax.set_title("P1 Winning state frequency")
        ax.set_xticks(np.arange(ns), np.arange(ns))
        ax.set_xlabel("S2")
        ax.set_yticks(np.arange(ns), np.arange(ns))
        ax.set_ylabel("S1")
        for i in range(ns):
            for j in range(ns):
                text = ax.text(j, i, round(win_last_state_freq[i, j], 2),
                               ha="center", va="center", color="w")
        fig.tight_layout()

        # V(s)
        state_value = mean_value(state_return, state_count, rule)
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(-state_value, cmap="RdBu_r")
        ax.set_title("State-value V(s) @ varying states")
        ax.set_xticks(np.arange(ns), np.arange(ns))
        ax.set_xlabel("S2")
        ax.set_yticks(np.arange(ns), np.arange(ns))
        ax.set_ylabel("S1")
        for i in range(ns):
            for j in range(ns):
                text = ax.text(j, i, round(state_value[i, j], 2),
                               ha="center", va="center", color="w")
        fig.tight_layout()

        rewards = np.array(rewards)
        win = rewards[rewards > 0].shape[0]
        loss = rewards[rewards < 0].shape[0]
        print(f"total match finished within {env.max_episode_steps} steps: {win+loss}/{len(rewards)}")
        print(f"win/loss={win}/{loss}")
        print(f"mean length = {np.average(length)} +- {np.std(length)/np.sqrt(len(length))}")
        print(f"mean reward = {np.average(rewards)} +- {np.std(rewards)/np.sqrt(len(rewards))}")
        plt.show()
