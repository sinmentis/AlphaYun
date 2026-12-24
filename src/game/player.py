from src.game.action import BaseAction


class Player:
    def __init__(self, name, is_bot=False):
        self.name = name
        self.is_bot = is_bot
        self.init_player(-1)

    def init_player(self, id, num_yun: int = 0):
        self.id = id
        self.num_yun = num_yun
        self.num_defense = 0  # Defences in a row
        self.action_history = []
        self.next_action = None
        self.set_death(False)

    def set_death(self, is_dead: bool):
        self.dead = is_dead

    def add_action(self, action: BaseAction):
        self.next_action = action
        self.action_history.append(self.next_action)

    def __str__(self):
        return f"[{self.id}]: {self.name}"

    def __repr__(self):
        template = f"id: {self.id}\t name: {self.name}\n# YUN: {self.num_yun}\t #DEF: {self.num_defense}\nACTION_HIS:\n"
        return template + "\n".join(repr(action) for action in self.action_history)
