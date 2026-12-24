"""
The rule of the game, and an environment wrapper for agent training
rlsn 2024
"""
from functools import cached_property
import numpy as np
import gymnasium as gym  ### pip install gymnasium
from gymnasium import spaces
from src.model.agent import Agent

NEVER = 10 ** 9  # cost of an action that a player does not have


class Rule(object):
    """
    The one definition of the game. A state is seen from one player: (own energy,
    opponent energy, own defences in a row, opponent defences in a row). The solver, the
    training environment and the playable game all go through `transition`.

    n_max_energy: the most energy a player can hold, None for no cap
    level: number of attack levels, and of defences that go with them (default: 3, or as many as
        there are attack costs)
    init_energy: energy at the start
    max_defence: how many defences in a row a player may play, None for no limit and 0 for no
        defences at all. With a limit the counters are part of the state, else they stay at 0
    attack_cost: one cost per level, default 1, 2, ..., level
    defence_cost: one cost for all defences, or a list with one per level
    charge: energy gained by charging
    cover: whether a defence also stops the attacks below its level
    player2: dict of the settings above in which player 2 differs from player 1

    Costs are whole numbers; None in a list of costs means that the player lacks this action.
    A player can only defend against a level that the opponent has the energy for. Everything
    is seen from player 1; `mirror` is the same game seen from player 2.
    """
    PLAYER_KEYS = ["n_max_energy", "init_energy", "max_defence", "attack_cost", "defence_cost", "charge", "cover"]

    def __init__(self, n_max_energy=None, level=None, init_energy=1, max_defence=None, attack_cost=None, defence_cost=0,
                 charge=1, cover=False, player2=None) -> None:
        def settings(level, attack_cost, defence_cost, **other):
            level = 3 if level is None and attack_cost is None else level
            attack = tuple(range(1, level + 1)) if attack_cost is None else tuple(attack_cost)
            if level not in (None, len(attack)):
                raise ValueError(f"level is {level}, but there are {len(attack)} attack costs")
            return dict(other, attack_cost=attack,
                        defence_cost=defence_cost if np.ndim(defence_cost) == 0 else tuple(defence_cost))

        own = dict(level=level, attack_cost=attack_cost, defence_cost=defence_cost, n_max_energy=n_max_energy,
                   init_energy=init_energy, max_defence=max_defence, charge=charge, cover=bool(cover))
        other = dict(player2 or {})
        if other.keys() - own.keys():
            raise ValueError(f"unknown settings of player 2: {', '.join(sorted(other.keys() - own.keys()))}")
        if "level" in other:  # a new number of levels comes with new costs, and the other way round
            other.setdefault("attack_cost", None)
        elif other.get("attack_cost") is not None:
            other["level"] = None
        self._setup(settings(**own), settings(**{**own, **other}))

    def _setup(self, own, other):
        self.players = own, other
        self.level = max(len(own["attack_cost"]), len(other["attack_cost"]))
        self.n_max_actions = 1 + self.level * 2  # 1 yun + n attack + n defense
        for k in self.PLAYER_KEYS:  # the settings of player 1 are attributes of the rule
            setattr(self, k, own[k])
        self.symmetric = own == other
        self.n_counter = 1 if self.max_defence is None else self.max_defence + 1
        for p in self.players:
            self._check(p)
        # energy that each action takes, for both players: [yun, attacks, defences]
        self.cost, self.cost2 = [np.array([-p["charge"], *self._costs(p["attack_cost"]),
                                           *self._costs(p["defence_cost"])]) for p in self.players]
        self.n_states = None  # non-terminal states; without a cap there are infinitely many
        if None not in (self.n_max_energy, other["n_max_energy"]):
            self.n_states = int(np.prod(self.shape))

    def _costs(self, cost):
        cost = [cost] * self.level if np.ndim(cost) == 0 else [*cost] + [None] * (self.level - len(cost))
        return [NEVER if c is None else c for c in cost]

    def _check(self, p):
        def whole(x, least):
            return isinstance(x, (int, np.integer)) and not isinstance(x, bool) and least <= x < NEVER

        costs = [c for k in ("attack_cost", "defence_cost") for c in np.atleast_1d(np.array(p[k], object))]
        if not p["attack_cost"] or not all(c is None or whole(c, 0) for c in costs):
            raise ValueError("costs must be whole numbers from 0, with at least one attack level")
        if np.ndim(p["defence_cost"]) and len(p["defence_cost"]) > self.level:
            raise ValueError("there are more defences than attack levels")
        if not whole(p["charge"], 0) or not whole(p["init_energy"], 0):
            raise ValueError("charge and init_energy must be whole numbers from 0")
        if not all(p[k] is None or whole(p[k], 0) for k in ("n_max_energy", "max_defence")):
            raise ValueError("n_max_energy and max_defence must be whole numbers from 0, or None for no limit")
        if p["n_max_energy"] is not None and p["init_energy"] > p["n_max_energy"]:
            raise ValueError("init_energy is above the energy cap")

    @cached_property
    def mirror(self):
        """the same game with the players exchanged"""
        if self.symmetric:
            return self
        rule = Rule.__new__(Rule)
        rule._setup(*self.players[::-1])
        rule.mirror = self
        return rule

    def capped(self, cap, cap2=None):
        """the same rule with energy caps that are at most these (but not below init_energy)"""
        rule = Rule.__new__(Rule)
        rule._setup(*[{**p, "n_max_energy": max(c, p["init_energy"]) if p["n_max_energy"] is None
                       else min(max(c, p["init_energy"]), p["n_max_energy"])}
                      for p, c in zip(self.players, (cap, cap if cap2 is None else cap2))])
        return rule

    def to_dict(self):
        """the arguments of Rule that give this rule"""
        own, other = self.players
        data = dict(own)
        if not self.symmetric:
            data["player2"] = {k: other[k] for k in self.PLAYER_KEYS if other[k] != own[k]}
        return data

    def __eq__(self, other):
        return isinstance(other, Rule) and self.players == other.players

    def __hash__(self):
        return hash(repr(self))

    def __repr__(self):
        level = len(self.attack_cost)
        text = f"Rule(n_max_energy={self.n_max_energy}, level={level}, " \
               f"init_energy={self.init_energy}, max_defence={self.max_defence}"
        plain = Rule(level=level).to_dict()
        for k, v in self.to_dict().items():
            if k not in ("n_max_energy", "init_energy", "max_defence") and v != plain.get(k):
                text += f", {k}={v}"
        return text + ")"

    def describe(self, names=("Player 1", "Player 2")):
        """the rule in words, a list of lines"""
        def cost(c):
            return "-" if c == NEVER else "free" if c == 0 else str(c)

        def limit(x):
            return "no limit" if x is None else str(x)

        lines = []
        for i, (p, c) in enumerate(zip(self.players, (self.cost, self.cost2))):
            who = "Both players" if self.symmetric else names[i]
            attacks, defences = [" / ".join(map(cost, x)) for x in (c[1:self.level + 1], c[self.level + 1:])]
            lines += [f"{who}: start with {p['init_energy']} energy, cap: {limit(p['n_max_energy'])}, "
                      f"a charge gives {p['charge']}",
                      f"  cost of attack level 1-{self.level}: {attacks}",
                      f"  cost of defence level 1-{self.level}: {defences}",
                      f"  defences in a row: {limit(p['max_defence'])}; a defence stops "
                      + ("attacks up to its level" if p["cover"] else "only attacks of its own level")]
            if self.symmetric:
                break
        return lines

    @property
    def start(self):
        """the state at the start of the game"""
        return self.init_energy, self.players[1]["init_energy"], 0, 0

    @property
    def shape(self):
        """number of values of each part of the state"""
        if None in (self.n_max_energy, self.players[1]["n_max_energy"]):
            raise ValueError("a rule without an energy cap has infinitely many states, use capped()")
        return (self.n_max_energy + 1, self.players[1]["n_max_energy"] + 1, self.n_counter,
                1 if self.players[1]["max_defence"] is None else self.players[1]["max_defence"] + 1)

    # The functions below work for numbers and for arrays of states and actions

    def encode_state(self, s1, s2, k1=0, k2=0):
        _, n2, c1, c2 = self.shape
        return ((s1 * n2 + s2) * c1 + k1) * c2 + k2

    def decode_state(self, observation):
        _, n2, c1, c2 = self.shape
        rest, k2 = divmod(observation, c2)
        rest, k1 = divmod(rest, c1)
        return (*divmod(rest, n2), k1, k2)

    def decode_action(self, action_id):
        if action_id is None:
            return 0, 0, 0
        if action_id == 0:  # yun
            return 1, 0, 0
        elif action_id < self.level + 1:  # attack
            return 0, action_id, 0
        else:  # defense
            return 0, 0, action_id - self.level

    def encode_action(self, yun, attack, defense):
        if yun:
            return 0
        elif attack:
            return attack
        else:
            return defense + self.level

    def available_actions(self, s1, s2, k1=0):
        """which actions player 1 may choose; the last axis is the action"""
        s1, s2, k1 = [np.asarray(x)[..., None] for x in (s1, s2, k1)]
        A = s1 >= self.cost
        defence = s2 >= self.cost2[1:self.level + 1]
        if self.max_defence is not None:
            defence = defence & (k1 < self.max_defence)
        A[..., self.level + 1:] &= defence
        return A

    def next_counter(self, k, action):
        """defences in a row after playing action"""
        return k * 0 if self.max_defence is None else (k + 1) * (action > self.level)

    @cached_property
    def result(self):
        """what two actions lead to [own, opponent]: 0 continue, 1 opponent wins, 2 agent wins"""
        level = np.arange(1, self.level + 1)
        table = np.zeros((self.n_max_actions, self.n_max_actions), int)
        A, D = slice(1, self.level + 1), slice(self.level + 1, None)
        higher = level[:, None] - level
        table[A, A] = np.where(higher > 0, 2, np.where(higher < 0, 1, 0))
        table[A, 0], table[0, A] = 2, 1
        stops, stops2 = [higher >= 0 if p["cover"] else higher == 0 for p in self.players]  # [defence, attack]
        table[A, D] = np.where(stops2.T, 0, 2)
        table[D, A] = np.where(stops, 0, 1)
        return table

    def legal_transition(self, state, action1, action2):
        """`transition` for actions that are known to be legal"""
        s1, s2, k1, k2 = state
        t1, t2 = s1 - self.cost[action1], s2 - self.cost2[action2]
        if self.n_max_energy is not None:
            t1 = np.minimum(t1, self.n_max_energy)
        if self.mirror.n_max_energy is not None:
            t2 = np.minimum(t2, self.mirror.n_max_energy)
        return (t1, t2, self.next_counter(k1, action1), self.mirror.next_counter(k2, action2)), \
            self.result[action1, action2]

    def transition(self, state, agent_action: int, opponent_action: int):
        """
        return:
            next state (own energy, opponent energy, own counter, opponent counter)
            game_next_state (0 continue 1 opponent win, 2 agent win)

        An illegal action loses the game, whichever player makes it. If both players act
        illegally the round is void and the state does not change.
        """
        s1, s2, k1, k2 = state
        legal1 = self.available_actions(s1, s2, k1)[agent_action]
        legal2 = self.mirror.available_actions(s2, s1, k2)[opponent_action]
        if not legal1 or not legal2:
            return tuple(state), 0 if legal1 == legal2 else (2 if legal1 else 1)
        state, result = self.legal_transition(state, agent_action, opponent_action)
        return tuple(int(x) for x in state), int(result)

    def step(self, agent_state: int,
             opponent_state: int,
             agent_action: int,
             opponent_action: int):
        """
        `transition` for the two energies only (both defence counters at 0)
        return:
            agent_next_state (left energy)
            opponent_next_state (left energy)
            game_next_state (0 continue 1 opponent win, 2 agent win)
        """
        state, game_next_state = self.transition((agent_state, opponent_state, 0, 0), agent_action, opponent_action)
        return state[0], state[1], game_next_state


class YunEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, render_mode=None, rule=None, max_episode_steps=1000, truncate_revisits=False):
        """
        truncate_revisits: end the episode with reward 0 when a state comes back. This is a
        different game from the one being played (it hides most of what a best response can
        win), so it is only used to reproduce the historical PSRO baseline.

        The agent is player 1 of the rule; use rule.mirror to train player 2. The opponent acts
        on the states of rule.mirror, which for a symmetric rule is the same thing.
        """
        if rule is None or rule.n_states is None:
            raise ValueError("the environment needs a rule with energy caps, for example Rule(5)")
        self.rule = rule  # The rule or anything informative of the game
        self.opponent = None
        self.train = False

        # Observation is a Cartesian space of the agent's and the opponent's energy (and
        # defence counters if the rule limits them), as well as the current game state
        # (ongoing 0/lose 1/win 2)
        self.N, self.N2, *counters = rule.shape
        self.win_state_id = rule.n_states + 1
        self.loss_state_id = rule.n_states
        self.n_ternimal = 2
        self.observation_space = spaces.MultiDiscrete([self.N, self.N2, *counters, 3])
        self.observation_space.n = rule.n_states + 2

        # Action space is the maximum number of actions possible
        self.action_space = spaces.Discrete(rule.n_max_actions)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.max_episode_steps = max_episode_steps
        self.truncate_revisits = truncate_revisits
        self.action_matrix = np.array([self.available_actions(s) for s in range(self.observation_space.n)])

    def available_actions(self, observation, rule=None):
        rule = self.rule if rule is None else rule
        if observation < rule.n_states:
            return rule.available_actions(*rule.decode_state(observation)[:3])
        else:
            return np.ones(self.action_space.n, bool)

    def _get_obs(self):
        # agent's observation as a int
        if self._game_state == 0:
            return self.rule.encode_state(self._agent_state, self._opponent_state, self._agent_defence, self._opponent_defence)
        elif self._game_state == 1:
            return self.loss_state_id
        else:
            return self.win_state_id

    def _oppo_obs(self):
        # opponent's observation as a int
        if self._game_state == 0:
            return self.rule.mirror.encode_state(self._opponent_state, self._agent_state, self._opponent_defence, self._agent_defence)
        elif self._game_state == 1:
            return self.win_state_id
        else:
            return self.loss_state_id

    def _get_info(self):
        return {
            "agent_action": (self._agent_action, self.rule.decode_action(self._agent_action)),
            "opponent_action": (self._opponent_action, self.rule.decode_action(self._opponent_action)),
            "agent_state": self._agent_state,
            "opponent_state": self._opponent_state,
            "observation": self._get_obs(),
            "game_state": self._game_state
        }

    def reset(self, seed=None, opponent=None, train=None):
        # We need the following line to seed self.np_random, the only source of randomness
        # of the environment (start states and the opponent's moves)
        super().reset(seed=seed)
        if train is not None:
            self.train = train
        if opponent is not None:
            self.opponent = opponent
        # game start
        self._game_state = 0

        # initialize players' energy
        if self.train:
            self._agent_state = int(self.np_random.integers(0, self.N))
            self._opponent_state = int(self.np_random.integers(0, self.N2))
        else:
            self._agent_state, self._opponent_state, *_ = self.rule.start

        self._agent_defence = 0
        self._opponent_defence = 0

        # value init
        self._agent_action = None
        self._opponent_action = None

        observation = self._get_obs()
        info = self._get_info()
        self._i_step = 0
        self.obs_history=[]
        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        self._agent_action = action
        Amask = self.available_actions(self._oppo_obs(), self.rule.mirror)
        if self.opponent is not None:
            self._opponent_action = self.opponent.step(self._oppo_obs(), Amask=Amask, rng=self.np_random)
        else:
            self._opponent_action = int(self.np_random.choice(np.flatnonzero(Amask)))
        state = (self._agent_state, self._opponent_state, self._agent_defence, self._opponent_defence)
        state, self._game_state = self.rule.transition(state, action, self._opponent_action)
        self._agent_state, self._opponent_state, self._agent_defence, self._opponent_defence = state

        # An episode is done iff one agent has won
        terminated = self._game_state > 0
        # rewards
        if self._game_state == 2:
            reward = 1
        elif self._game_state == 1:
            reward = -1  # binary reward
        else:
            reward = 0

        observation = self._get_obs()
        info = self._get_info()
        truncated = self.truncate_revisits and observation in self.obs_history
        self.obs_history.append(observation)
        if self.render_mode == "human":
            self._render_frame()

        self._i_step+=1
        truncated = truncated or self._i_step>=self.max_episode_steps

        return observation, reward, terminated, truncated, info


def test():
    env = YunEnv()

    print(env.observation_space.n)
    print(env.action_space.n)

    opponent = Agent(np.random.rand(env.observation_space.n, env.action_space.n))
    agent = Agent(np.random.rand(env.observation_space.n, env.action_space.n))
    observation, info = env.reset(seed=None, opponent=opponent)
    print(0, info)
    for i in range(1, 10):
        action = agent.step(observation, Amask=env.available_actions(observation))
        observation, reward, terminated, truncated, info = env.step(action)
        print(i, info)
        if terminated or truncated:
            break

    R = 0
    N = 5000
    for i in range(5000):
        observation, info = env.reset(seed=None, opponent=agent)
        for t in range(20):
            action = agent.step(observation, Amask=env.available_actions(observation))
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                R += reward
                break

    print(f"pass, symmetry={R / N} +- {1 / np.sqrt(N)}")


if __name__ == "__main__":
    test()
