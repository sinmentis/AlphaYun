"""
Environment wrapper for agent training
rlsn 2024
"""
import numpy as np
import gymnasium as gym  ### pip install gymnasium
from gymnasium import spaces
from src.model.agent import Agent


class Rule(object):
    """
    The one definition of the game. A state is seen from one player: (own energy,
    opponent energy, own defences in a row, opponent defences in a row). The solver, the
    training environment and the playable game all go through `transition`.

    max_defence: how many defences in a row a player may play, None for no limit. With a
    limit the two counters are part of the state, without one they stay at 0.
    """
    def __init__(self, n_max_energy=5, level=3, init_energy=1, max_defence=None) -> None:
        self.n_max_energy = n_max_energy
        self.level = level
        self.n_max_actions = 1 + self.level * 2  # 1 yun + n attack + n defense
        self.init_energy = init_energy
        self.max_defence = max_defence
        self.n_counter = 1 if max_defence is None else max_defence + 1
        self.n_states = ((n_max_energy + 1) * self.n_counter) ** 2  # non-terminal states

    def __repr__(self):
        return f"Rule(n_max_energy={self.n_max_energy}, level={self.level}, " \
               f"init_energy={self.init_energy}, max_defence={self.max_defence})"

    def encode_state(self, s1, s2, k1=0, k2=0):
        n, k = self.n_max_energy + 1, self.n_counter
        return ((s1 * n + s2) * k + k1) * k + k2

    def decode_state(self, observation):
        n, k = self.n_max_energy + 1, self.n_counter
        energy, counter = divmod(int(observation), k * k)
        return (*divmod(energy, n), *divmod(counter, k))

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
        A = np.zeros(self.n_max_actions)
        A[0] = 1
        A[1:min(self.level, s1) + 1] = 1
        if self.max_defence is None or k1 < self.max_defence:
            A[self.level + 1:min(self.level, s2) + self.level + 1] = 1
        return A

    def next_counter(self, k, action):
        """defences in a row after playing action"""
        if self.max_defence is None or action <= self.level:
            return 0
        return min(k + 1, self.max_defence)

    def transition(self, state, agent_action: int, opponent_action: int):
        """
        return:
            next state (own energy, opponent energy, own counter, opponent counter)
            game_next_state (0 continue 1 opponent win, 2 agent win)

        An illegal action loses the game, whichever player makes it. If both players act
        illegally the round is void and the state does not change.
        """
        s1, s2, k1, k2 = state
        legal1 = self.available_actions(s1, s2, k1)[agent_action] > 0
        legal2 = self.available_actions(s2, s1, k2)[opponent_action] > 0
        if not legal1 or not legal2:
            return tuple(state), 0 if legal1 == legal2 else (2 if legal1 else 1)

        y1, a1, d1 = self.decode_action(agent_action)
        y2, a2, d2 = self.decode_action(opponent_action)
        next_state = (min(s1 + y1 - a1, self.n_max_energy),
                      min(s2 + y2 - a2, self.n_max_energy),
                      self.next_counter(k1, agent_action),
                      self.next_counter(k2, opponent_action))

        # handle result
        game_next_state = 0
        if a1 and a1 > a2 and a1 != d2:  # agent win
            game_next_state = 2
        elif a2 and a2 > a1 and a2 != d1:  # agent loss
            game_next_state = 1

        return next_state, game_next_state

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
        """
        if rule is None:
            rule = Rule()
        self.rule = rule  # The rule or anything informative of the game
        self.opponent = None
        self.train = False

        # Observation is a Cartesian space of the agent's and the opponent's energy (and
        # defence counters if the rule limits them), as well as the current game state
        # (ongoing 0/lose 1/win 2)
        self.N = rule.n_max_energy + 1
        self.win_state_id = rule.n_states + 1
        self.loss_state_id = rule.n_states
        self.n_ternimal = 2
        self.observation_space = spaces.MultiDiscrete([self.N, self.N, rule.n_counter, rule.n_counter, 3])
        self.observation_space.n = rule.n_states + 2

        # Action space is the maximum number of actions possible
        self.action_space = spaces.Discrete(rule.n_max_actions)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.max_episode_steps = max_episode_steps
        self.truncate_revisits = truncate_revisits
        self.action_matrix = np.array([self.available_actions(s) for s in range(self.observation_space.n)])

    @staticmethod
    def convert_obs(S1, S2, rule, K1=0, K2=0):
        return rule.encode_state(min(S1, rule.n_max_energy), min(S2, rule.n_max_energy), K1, K2)

    @staticmethod
    def convert_states(observation, rule):
        return rule.decode_state(observation)

    def available_actions(self, observation):
        if observation < self.rule.n_states:
            return self.rule.available_actions(*YunEnv.convert_states(observation, self.rule)[:3])
        else:
            return np.ones(self.action_space.n)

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
            return self.rule.encode_state(self._opponent_state, self._agent_state, self._opponent_defence, self._agent_defence)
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
            self._opponent_state = int(self.np_random.integers(0, self.N))
        else:
            self._agent_state = self.rule.init_energy
            self._opponent_state = self.rule.init_energy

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
        Amask = self.available_actions(self._oppo_obs())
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
