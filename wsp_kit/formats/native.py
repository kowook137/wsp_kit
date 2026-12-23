"""Kit-native episode logs (wsp_kit.core.episode.EpisodeLog)."""
from ..core.episode import EpisodeLog


def load(path, max_episodes=None, **_):
    L = EpisodeLog(path); eps = L.load()
    return (eps[:max_episodes] if max_episodes else eps), L.layout
