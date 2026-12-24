from src.game.action import *
from src.game.player import Player
from src.model.agent import Agent
from src.model.checkpoint import Strategy, load_model


class Game:
    """
    Two players at one table. What is allowed and what a round leads to is decided by the
    Rule that comes with the bot's model file, so the bot always plays the game it was made for.
    The first player in the list is player 1 of the rule; this matters if the rule is not symmetric.
    """
    def __init__(self, player_list: list[Player], bot_model_file="bot.npy", rng=None):
        if len(player_list) != 2:
            raise ValueError("The rule is defined for two players")
        self.player_list = player_list
        self.rule, model = load_model(bot_model_file)
        self.strategies = [Strategy(self.rule, model, seat) for seat in range(2)]
        self.rng = rng
        self.init_game()

    def init_game(self):
        self.num_round = 0
        self.game_stopped = False
        [player.init_player(index, energy) for index, (player, energy) in
         enumerate(zip(self.player_list, self.rule.start))]

    def print_player_name(self):
        print("ID\tName")
        [print(str(player)) for player in self.player_list]

    def get_player_by_id(self, id: int):
        for player in self.player_list:
            if player.id == id:
                return player
        raise Exception(f"{id} player can't be found")

    def get_rule(self, player: Player):
        """the rule as this player sees it"""
        return self.rule if player.id == 0 else self.rule.mirror

    def get_opponent(self, player: Player):
        return self.player_list[1 - player.id]

    def get_state(self, player: Player):
        opponent = self.get_opponent(player)
        return player.num_yun, opponent.num_yun, player.num_defense, opponent.num_defense

    def get_available_action_level(self, player: Player, action_type: ActionType) -> list[int]:
        s1, s2, k1, _ = self.get_state(player)
        legal = self.get_rule(player).available_actions(s1, s2, k1)
        if action_type == ActionType.YUN:
            return [1]
        return [level for level in range(1, self.rule.level + 1) if legal[self._encode_action(action_type, level)]]

    def get_available_action_list(self, player: Player):
        return [action_type for action_type in ActionType if self.get_available_action_level(player, action_type)]

    def _encode_action(self, action_type: ActionType, level: int):
        return self.rule.encode_action(action_type == ActionType.YUN,
                                       level if action_type == ActionType.ATTACK else 0,
                                       level if action_type == ActionType.DEFENCE else 0)

    def print_state(self):
        for player in self.player_list:
            rule = self.get_rule(player)
            line = f"{player}\tenergy {player.num_yun}"
            if rule.n_max_energy is not None:
                line += f"/{rule.n_max_energy}"
            if rule.max_defence is not None:
                line += f"\tdefences in a row {player.num_defense}/{rule.max_defence}"
            print(line)

    def _request_user_action(self, player: Player, action: BaseAction | None = None):
        if player.is_bot:
            action = self._handle_com_player_action(player)
        elif not action:
            action = self._handle_human_player_action(player)
        player.add_action(action)

    def _handle_com_player_action(self, player: Player):
        state = self.get_state(player)
        Amask = self.get_rule(player).available_actions(*state[:3])
        bot = Agent(self.strategies[player.id](state)[None], mode="prob", rng=self.rng)
        yun, atk, defs = self.rule.decode_action(bot.step(0, Amask=Amask))

        if atk:
            return self._make_action(player, ActionType.ATTACK, atk)
        if defs:
            return self._make_action(player, ActionType.DEFENCE, defs)
        return self._make_action(player, ActionType.YUN, 1)

    def _make_action(self, player: Player, action_type: ActionType, level: int):
        target = self.get_opponent(player) if action_type == ActionType.ATTACK else player
        return BaseAction(action_type, player.id, [target.id], level)

    def _handle_human_player_action(self, player: Player):
        print(f"[{player.id}]{player.name}! Choose your next move:")
        for action in self.get_available_action_list(player):
            print(f"\t[{action.value}]\t{action.name}\t{self._cost_text(player, action)}")

        next_action_type = self._prompt_for_action(player)
        level = self._prompt_for_level(player, next_action_type)

        return self._make_action(player, next_action_type, level)

    def _cost_text(self, player: Player, action_type: ActionType):
        """what the available levels of an action cost"""
        costs = {level: self.get_rule(player).cost[self._encode_action(action_type, level)]
                 for level in self.get_available_action_level(player, action_type)}
        if action_type == ActionType.YUN:
            return f"+{-costs[1]} energy"
        return ", ".join(f"level {level}: {cost or 'free'}" for level, cost in costs.items())

    def _prompt_for_action(self, player: Player):
        while True:
            try:
                next_action_value = int(input("Enter the number of your action.\n=> "))
                next_action_type = ActionType(next_action_value)
                if next_action_type not in self.get_available_action_list(player):
                    raise ValueError
                return next_action_type
            except ValueError:
                print("Invalid action. Please try again.")

    def _prompt_for_level(self, player: Player, next_action_type: ActionType):
        available_action_level_list = self.get_available_action_level(player, next_action_type)
        if len(available_action_level_list) > 1:
            while True:
                try:
                    level = int(input(f"\t\tPlease select level from: {available_action_level_list}\n=> "))
                    if level in available_action_level_list:
                        return level
                    else:
                        raise ValueError
                except ValueError:
                    print("Invalid level. Please try again.")
        else:
            return available_action_level_list[0]

    def _process_round(self):
        p1, p2 = self.player_list
        a1, a2 = [self._encode_action(p.next_action.action_type, p.next_action.level) for p in self.player_list]
        state, result = self.rule.transition(self.get_state(p1), a1, a2)
        p1.num_yun, p2.num_yun, p1.num_defense, p2.num_defense = state

        winner = {0: None, 1: p2, 2: p1}[result]
        for player in self.player_list:
            if player.next_action.action_type == ActionType.ATTACK and player is not winner:
                print(f"Player [{player.id}]'s attack been canceled out.")
        if winner:
            loser = self.get_opponent(winner)
            print(f"Player [{winner.id}]'s attack killed player ID [{loser.id}]")
            loser.set_death(True)
            self.game_stopped = True
            print(f"Game over - {winner} win!")

    def run(self):
        print(*self.rule.describe([f"[{p.id}]{p.name}" for p in self.player_list]), sep="\n")
        while not self.game_stopped:
            self.run_once()

    def run_once(self):
        if self.game_stopped:
            raise Exception("Game already stopped")

        self.num_round += 1
        print(f"\nRound {self.num_round}\n")
        self.print_state()
        [self._request_user_action(player) for player in self.player_list]
        # Both players choose at the same time, so show nothing before both have chosen
        for player in self.player_list:
            print(f"[{player.id}]{player.name}: {player.next_action}")
        self._process_round()
