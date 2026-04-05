"""
Replay parser for Rocket League replay files.

Parses .replay files and extracts statistics for bot analysis.
"""

import os
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from collections import defaultdict
import numpy as np

# Try to import rattlepy (Python replay parser)
try:
    import rattlepy
    HAS_RATTLE = True
except ImportError:
    HAS_RATTLE = False
    print("Warning: rattlepy not installed. Replay parsing will be limited.")


@dataclass
class ReplayStats:
    """Statistics extracted from a replay."""
    
    # Basic info
    replay_name: str = ""
    duration_seconds: float = 0.0
    game_mode: str = ""
    
    # Score
    team_score: int = 0
    opponent_score: int = 0
    result: str = ""  # "win", "loss", "draw"
    
    # Player stats
    goals: int = 0
    assists: int = 0
    saves: int = 0
    shots: int = 0
    demos_inflicted: int = 0
    demos_received: int = 0
    
    # Advanced stats
    ball_touches: int = 0
    aerials: int = 0
    aerial_goals: int = 0
    boost_usage: float = 0.0
    average_boost: float = 0.0
    top_speed: float = 0.0
    average_speed: float = 0.0
    
    # Positioning
    time_in_attacking_third: float = 0.0
    time_in_defensive_third: float = 0.0
    time_in_midfield: float = 0.0
    time_on_ground: float = 0.0
    time_in_air: float = 0.0
    
    # Efficiency
    shot_conversion_rate: float = 0.0
    save_rate: float = 0.0
    boost_efficiency: float = 0.0
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "replay_name": self.replay_name,
            "duration_seconds": self.duration_seconds,
            "game_mode": self.game_mode,
            "team_score": self.team_score,
            "opponent_score": self.opponent_score,
            "result": self.result,
            "goals": self.goals,
            "assists": self.assists,
            "saves": self.saves,
            "shots": self.shots,
            "demos_inflicted": self.demos_inflicted,
            "demos_received": self.demos_received,
            "ball_touches": self.ball_touches,
            "aerials": self.aerials,
            "aerial_goals": self.aerial_goals,
            "boost_usage": self.boost_usage,
            "average_boost": self.average_boost,
            "top_speed": self.top_speed,
            "average_speed": self.average_speed,
            "time_in_attacking_third": self.time_in_attacking_third,
            "time_in_defensive_third": self.time_in_defensive_third,
            "time_in_midfield": self.time_in_midfield,
            "time_on_ground": self.time_on_ground,
            "time_in_air": self.time_in_air,
            "shot_conversion_rate": self.shot_conversion_rate,
            "save_rate": self.save_rate,
            "boost_efficiency": self.boost_efficiency,
        }


class ReplayParser:
    """
    Parser for Rocket League replay files.
    
    Extracts statistics and events from .replay files for
    bot performance analysis.
    """
    
    def __init__(self):
        """Initialize replay parser."""
        self.replay_data = None
        self.player_name = None
    
    def parse(self, replay_path: str, player_name: Optional[str] = None) -> ReplayStats:
        """
        Parse a replay file and extract statistics.
        
        Args:
            replay_path: Path to .replay file
            player_name: Name of player to analyze (optional)
        
        Returns:
            ReplayStats object with extracted statistics
        """
        self.player_name = player_name
        
        if not os.path.exists(replay_path):
            raise FileNotFoundError(f"Replay file not found: {replay_path}")
        
        stats = ReplayStats()
        stats.replay_name = os.path.basename(replay_path)
        
        if HAS_RATTLE:
            stats = self._parse_with_rattle(replay_path, stats)
        else:
            # Fallback to basic parsing
            stats = self._parse_basic(replay_path, stats)
        
        return stats
    
    def _parse_with_rattle(self, replay_path: str, stats: ReplayStats) -> ReplayStats:
        """Parse replay using rattlepy library."""
        try:
            # This is a placeholder for actual rattlepy usage
            # The actual implementation would depend on rattlepy's API
            replay = rattlepy.parse_replay(replay_path)
            
            # Extract basic info
            stats.duration_seconds = replay.header.get("duration", 0)
            stats.game_mode = replay.header.get("game_mode", "Unknown")
            
            # Extract player stats
            # This would iterate through frames and events
            # For now, return basic stats
            
            return stats
        except Exception as e:
            print(f"Error parsing replay with rattlepy: {e}")
            return stats
    
    def _parse_basic(self, replay_path: str, stats: ReplayStats) -> ReplayStats:
        """Basic replay parsing without external libraries."""
        # This is a minimal implementation
        # In practice, you'd use rattlepy or similar
        
        print(f"Basic parsing for: {replay_path}")
        print("Note: Install rattlepy for full replay analysis")
        
        return stats
    
    def parse_directory(
        self,
        directory: str,
        player_name: Optional[str] = None,
    ) -> List[ReplayStats]:
        """
        Parse all replays in a directory.
        
        Args:
            directory: Path to directory containing .replay files
            player_name: Name of player to analyze
        
        Returns:
            List of ReplayStats objects
        """
        all_stats = []
        
        for filename in os.listdir(directory):
            if filename.endswith(".replay"):
                replay_path = os.path.join(directory, filename)
                try:
                    stats = self.parse(replay_path, player_name)
                    all_stats.append(stats)
                except Exception as e:
                    print(f"Error parsing {filename}: {e}")
        
        return all_stats


def analyze_replay(replay_path: str, player_name: Optional[str] = None) -> ReplayStats:
    """
    Convenience function to analyze a single replay.
    
    Args:
        replay_path: Path to replay file
        player_name: Name of player to analyze
    
    Returns:
        ReplayStats object
    """
    parser = ReplayParser()
    return parser.parse(replay_path, player_name)


def analyze_replays(
    replay_dir: str,
    player_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Analyze multiple replays and aggregate statistics.
    
    Args:
        replay_dir: Directory containing replay files
        player_name: Name of player to analyze
    
    Returns:
        Dictionary with aggregated statistics
    """
    parser = ReplayParser()
    all_stats = parser.parse_directory(replay_dir, player_name)
    
    if not all_stats:
        return {"error": "No replays found or parsed"}
    
    # Aggregate statistics
    aggregated = {
        "total_replays": len(all_stats),
        "wins": sum(1 for s in all_stats if s.result == "win"),
        "losses": sum(1 for s in all_stats if s.result == "loss"),
        "draws": sum(1 for s in all_stats if s.result == "draw"),
        "total_goals": sum(s.goals for s in all_stats),
        "total_saves": sum(s.saves for s in all_stats),
        "total_shots": sum(s.shots for s in all_stats),
        "total_demos": sum(s.demos_inflicted for s in all_stats),
        "average_goals": np.mean([s.goals for s in all_stats]),
        "average_saves": np.mean([s.saves for s in all_stats]),
        "average_shots": np.mean([s.shots for s in all_stats]),
        "win_rate": sum(1 for s in all_stats if s.result == "win") / len(all_stats),
    }
    
    return aggregated