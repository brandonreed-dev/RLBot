"""
Standalone RLBot launcher for the trained Rocket League bot.

Usage:
    python bot/standalone.py

If launched without RLBot-managed arguments, RLBot will try to spawn the bot into
the game automatically using the local rlbot.cfg file.
"""

from __future__ import annotations

import os
import sys

from rlbot.agents.standalone.standalone_bot import StandaloneBot, run_bot

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bot.controller import ModelDrivenAgent


class RocketLeagueStandaloneBot(ModelDrivenAgent, StandaloneBot):
    """Standalone-compatible in-game bot."""

    pass


if __name__ == "__main__":
    if not any(arg.startswith("--config-file=") for arg in sys.argv):
        sys.argv.append("--config-file=rlbot.cfg")
    run_bot(RocketLeagueStandaloneBot)
