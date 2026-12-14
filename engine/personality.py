"""The four personalities: how often a pet does what, and how it moves."""
from __future__ import annotations

from dataclasses import dataclass, field

ACTIONS = ("stay", "look", "sit", "nap", "walk", "hop", "twirl")


@dataclass(frozen=True, eq=False)
class Personality:
    key: str
    title: str
    blurb: str
    weights: dict[str, float]
    cooldowns: dict[str, float]  # seconds; an action's weight recovers over its cooldown
    idle_seconds: tuple[float, float]  # time between decisions
    sleep_after: float  # seconds without any interaction -> doze off
    nap_seconds: tuple[float, float]
    walk_speed: float  # character heights per second
    look_radius: float  # character widths: a cursor this close gets looked at
    breath_period: float  # seconds
    breath_amp: float  # fraction of the height (0.01-0.03)
    hop_height: float  # fraction of the height
    walk_distance: tuple[float, float] = (1.5, 4.0)  # character widths per stroll
    follow_chance: float = 0.0  # chance to walk over to a nearby cursor
    sway_degrees: float = 0.8  # idle sway
    extra: dict[str, float] = field(default_factory=dict)


_COOLDOWNS = {"stay": 0.0, "look": 3.0, "sit": 20.0, "nap": 120.0, "walk": 8.0, "hop": 6.0, "twirl": 30.0}

PERSONALITIES: dict[str, Personality] = {
    "calm": Personality(
        key="calm",
        title="Calm",
        blurb="Mostly still. Breathes slowly and naps now and then.",
        weights={"stay": 5.0, "look": 2.0, "sit": 2.0, "nap": 1.0, "walk": 1.0, "hop": 0.3, "twirl": 0.1},
        cooldowns=dict(_COOLDOWNS),
        idle_seconds=(4.0, 9.0),
        sleep_after=300.0,
        nap_seconds=(40.0, 120.0),
        walk_speed=0.6,
        look_radius=2.5,
        breath_period=4.2,
        breath_amp=0.015,
        hop_height=0.12,
        walk_distance=(1.2, 3.0),
        sway_degrees=0.6,
    ),
    "playful": Personality(
        key="playful",
        title="Playful",
        blurb="Bouncy. Wanders around, hops and shows off.",
        weights={"stay": 2.0, "look": 2.0, "sit": 0.5, "nap": 0.2, "walk": 4.0, "hop": 3.0, "twirl": 1.0},
        cooldowns={**_COOLDOWNS, "hop": 3.0, "twirl": 15.0, "walk": 4.0},
        idle_seconds=(1.5, 4.0),
        sleep_after=600.0,
        nap_seconds=(20.0, 50.0),
        walk_speed=1.2,
        look_radius=3.0,
        breath_period=2.6,
        breath_amp=0.025,
        hop_height=0.25,
        walk_distance=(2.0, 6.0),
        sway_degrees=1.2,
    ),
    "sleepy": Personality(
        key="sleepy",
        title="Sleepy",
        blurb="Dozes off easily. Slow, soft and cosy.",
        weights={"stay": 3.0, "look": 1.0, "sit": 3.0, "nap": 4.0, "walk": 0.5, "hop": 0.1, "twirl": 0.05},
        cooldowns={**_COOLDOWNS, "nap": 60.0},
        idle_seconds=(5.0, 12.0),
        sleep_after=90.0,
        nap_seconds=(90.0, 240.0),
        walk_speed=0.45,
        look_radius=1.5,
        breath_period=5.0,
        breath_amp=0.03,
        hop_height=0.08,
        walk_distance=(1.0, 2.5),
        sway_degrees=0.5,
    ),
    "curious": Personality(
        key="curious",
        title="Curious",
        blurb="Watches your mouse and comes over to see what you're doing.",
        weights={"stay": 2.0, "look": 5.0, "sit": 1.0, "nap": 0.5, "walk": 3.0, "hop": 1.0, "twirl": 0.3},
        cooldowns={**_COOLDOWNS, "look": 1.5},
        idle_seconds=(2.0, 5.0),
        sleep_after=420.0,
        nap_seconds=(30.0, 80.0),
        walk_speed=0.9,
        look_radius=6.0,
        breath_period=3.2,
        breath_amp=0.02,
        hop_height=0.18,
        walk_distance=(1.5, 4.5),
        follow_chance=0.35,
        sway_degrees=0.9,
    ),
}


def get(key: str | None) -> Personality:
    """The personality called ``key``; anything unknown is calm."""
    return PERSONALITIES.get(str(key or "").lower(), PERSONALITIES["calm"])
