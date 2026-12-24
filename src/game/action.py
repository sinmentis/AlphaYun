from dataclasses import dataclass
import enum


class ActionType(enum.IntEnum):
    YUN = 0
    DEFENCE = 1
    ATTACK = 2


@dataclass
class BaseAction:
    action_type: ActionType
    initiator_id: int
    target_id_list: list[int]  # Can apply to multiple user
    level: int

    def __str__(self):
        return f"{self.action_type.name}! (lvl {self.level})"

    def __repr__(self):
        return f"initiator_id: {str(self.initiator_id)}\t" \
               f"target: {' '.join([str(target) for target in self.target_id_list])}\t" \
               f"action_type: {self.action_type.name}\tlevel: {self.level}"
