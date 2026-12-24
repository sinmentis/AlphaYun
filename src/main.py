import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)) # run without installation
import argparse
import numpy as np
from src.game.player import Player
from src.game.game import Game

DEFAULT_BOT = ROOT / "src" / "model" / "ckpts" / "exact_def4.npz"


def main():
    parser = argparse.ArgumentParser(description="Play Bor-Bor Zan against the computer")
    parser.add_argument('--bot', type=str, help="model file of the bot; the game uses the rule stored in it",
                        default=str(DEFAULT_BOT))
    parser.add_argument('--seed', type=int, help="seed of the bot's random choices", default=None)
    args = parser.parse_args()

    player_list = [Player("BIG MONKEY"), Player("COM", is_bot=True)]
    game = Game(player_list, bot_model_file=args.bot, rng=np.random.default_rng(args.seed))
    try:
        game.run()
    except (EOFError, KeyboardInterrupt):
        print("\nGame stopped.")


if __name__ == "__main__":
    main()
