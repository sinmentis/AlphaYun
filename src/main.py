import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)) # run without installation
import argparse
from src.model.cli import CACHE, add_rule_arguments, rule_from_args, rule_given, solved_model
import numpy as np
from src.game.player import Player
from src.game.game import Game


def main():
    parser = argparse.ArgumentParser(description="Play Bor-Bor Zan against the computer, by any rule. If the rule was "
                                                 "not solved before, it is solved first and the solution is kept.")
    parser.add_argument('--bot', type=str, help="model file of the bot; the game uses the rule stored in it",
                        default=None)
    parser.add_argument('--seat', type=int, choices=[1, 2], default=1,
                        help="which player of the rule you are (matters if the players differ)")
    parser.add_argument('--seed', type=int, help="seed of the bot's random choices", default=None)
    parser.add_argument('--cache', type=str, help="folder for the solutions of rules", default=str(CACHE))
    add_rule_arguments(parser)
    args = parser.parse_args()
    if args.bot and rule_given(args):
        parser.error("the rule is stored in the model file, so use either --bot or the settings of a rule")

    try:
        bot = args.bot or solved_model(rule_from_args(parser, args), args.cache)
    except ValueError as e:  # too many states
        parser.error(str(e))
    except KeyboardInterrupt:
        sys.exit("\nGame stopped.")
    player_list = [Player("BIG MONKEY"), Player("COM", is_bot=True)]
    try:
        game = Game(player_list if args.seat == 1 else player_list[::-1], bot_model_file=bot,
                    rng=np.random.default_rng(args.seed))
        game.run()
    except (EOFError, KeyboardInterrupt):
        print("\nGame stopped.")


if __name__ == "__main__":
    main()
