"""The pet's brain: a state machine that turns time, the screen and the mouse
into a pose for the renderer. Pure Python (no Qt), so it is fully testable
with a fake clock.

Everything is relative to the feet: squash and stretch scale about them, and
jumps move the drawing up from them, so the pet never floats off its floor.
"""
from __future__ import annotations

import math
import random
from collections import deque

from engine import motion
from engine.motion import Pendulum, Spring, bump, ease_in_out_cubic, ease_in_out_sine, ease_out_cubic
from engine.personality import ACTIONS, Personality
from engine.pose import Effect, Pose, S, TickResult, World

__all__ = ["PetController", "S", "World", "Pose", "Effect", "TickResult"]

GRAVITY = 2600.0  # px/s^2 for falling
JUMP_GRAVITY = 2200.0  # a little floatier for hops
TURN_SECONDS = 0.28
MAX_THROW = 2400.0  # px/s, release speed cap
CROUCH = 0.1  # seconds of anticipation before a jump
LAND_WOBBLE = 0.35  # seconds of squash wobble after a hop

_FAST_STATES = {S.LOOK, S.WALK, S.HOP, S.REACT, S.SPECIAL, S.DRAG, S.FALL, S.LAND}


class PetController:
    def __init__(
        self,
        width: float,
        height: float,
        personality: Personality,
        *,
        foot: tuple[float, float],
        rng: random.Random | None = None,
        quiet: bool = False,
    ) -> None:
        self.w = max(1.0, float(width))
        self.h = max(1.0, float(height))
        self.p = personality
        self.rng = rng or random.Random()
        self.quiet = quiet
        self.foot: tuple[float, float] = (float(foot[0]), float(foot[1]))
        self.state = S.IDLE
        self.facing = 1

        self._started = False
        self._since = 0.0
        self._last_tick: float | None = None
        self._last_interaction = 0.0
        self._next_decision = 0.0
        self._next_chatter = 0.0
        self._last_used: dict[str, float] = {}
        self._phase0 = self.rng.uniform(0.0, 10.0)

        self._effects: list[Effect] = []
        self._sound: str | None = None
        self._say: str | None = None
        self._settled = False

        self._turn: tuple[float, int] | None = None  # (start, facing before)
        self._last_turn = -10.0
        self._hovered = False
        self._cursor_near = False

        self._last_pose = Pose()
        self._blend_from: Pose | None = None
        self._blend_t0 = 0.0
        self._blend_len = 0.0

        # walking
        self._walk_target = self.foot[0]
        self._walk_start = 0.0
        self._walk_phase = 0.0
        self._walk_speed = 0.0
        # hops / reactions
        self._hops_left = 0
        self._hop_from_x = self.foot[0]
        self._hop_to_x = self.foot[0]
        self._hop_height = 0.0
        self._hop_air = 0.3
        self._hop_t0 = 0.0
        self._special_kind = "special"
        self._tiny = False
        # sitting / looking / sleeping
        self._sit_until = 0.0
        self._rise_t0: float | None = None
        self._look_until = 0.0
        self._look_back: tuple[float, int] | None = None
        self._lean = 0.0
        self._sleep_kind = "deep"
        self._sleep_until = math.inf
        self._next_z = 0.0
        self._waking_t0: float | None = None
        # dragging / falling / landing
        self._grab = (0.0, -self.h / 2.0)
        self._cursor = self.foot
        self._hist: deque[tuple[float, float, float]] = deque(maxlen=24)
        self._vel = (0.0, 0.0)
        self._acc = (0.0, 0.0)
        self._pendulum = Pendulum(self.h * 0.5)
        self._pick_t0 = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._rot = Spring(0.0, 0.0, stiffness=140.0, damping=9.0)
        self._rot_pivot: tuple[float, float] | None = None
        self._land = Spring(0.0, 0.0, stiffness=420.0, damping=13.0)
        self._land_t0 = 0.0
        self._dropping = False
        self._fade_t0: float | None = None

    # ------------------------------------------------------------------ public

    @property
    def sleeping(self) -> bool:
        return self.state is S.SLEEP and self._waking_t0 is None

    def tick(self, now: float, world: World) -> TickResult:
        self._ensure_started(now)
        dt = 0.0 if self._last_tick is None else min(max(now - self._last_tick, 0.0), 0.1)
        self._last_tick = now
        self._fit_world(world, now)

        handler = {
            S.IDLE: self._idle,
            S.LOOK: self._look,
            S.WALK: self._walk,
            S.HOP: self._hop,
            S.SIT: self._sit,
            S.SLEEP: self._sleep,
            S.REACT: self._react,
            S.SPECIAL: self._special,
            S.DRAG: self._drag,
            S.FALL: self._fall,
            S.LAND: self._landing,
        }[self.state]
        pose = handler(now, dt, world)
        pose = self._apply_turn(pose, now)
        if self._fade_t0 is not None:
            k = motion.ease_out_cubic((now - self._fade_t0) / 0.3)
            pose.alpha *= k
            if k >= 1.0:
                self._fade_t0 = None
        if self._blend_from is not None:
            t = (now - self._blend_t0) / self._blend_len if self._blend_len > 0 else 1.0
            if t >= 1.0:
                self._blend_from = None
            else:
                pose = motion.blend(self._blend_from, pose, ease_in_out_sine(t))
        pose.state, pose.t = self.state.value, now - self._since
        self._last_pose = pose

        fast = (
            self.state in _FAST_STATES
            or self._turn is not None
            or self._blend_from is not None
            or self._fade_t0 is not None
            or (self.state is S.SIT and (now - self._since < 0.5 or self._rise_t0 is not None))
            or (self.state is S.SLEEP and (now - self._since < 1.3 or self._waking_t0 is not None))
        )
        result = TickResult(pose, self.foot, fast, self._effects, self._sound, self._say, self._settled)
        self._effects, self._sound, self._say, self._settled = [], None, None, False
        return result

    def hover(self, inside: bool, now: float) -> None:
        self._ensure_started(now)
        self._hovered = inside
        if inside:
            self._last_interaction = now
            if self.sleeping:
                self.wake(now)

    def click(self, now: float) -> None:
        self._ensure_started(now)
        self._last_interaction = now
        if self.state is S.SLEEP:
            self.wake(now)
            return
        if self.state in (S.DRAG, S.FALL):
            return
        if self.quiet:
            self._effects.append(Effect("heart", 1))
            self._start_jump(S.REACT, now, height=0.0, tiny=True)
            return
        self._effects += [Effect("heart", 3), Effect("sparkle", 2)]
        self._sound = "pop"
        if self.rng.random() < 0.35:
            self._say = ""
        height = min(0.45, max(0.2, self.p.hop_height * 1.8)) * self.h
        self._start_jump(S.REACT, now, height=height)

    def double_click(self, now: float) -> None:
        self._ensure_started(now)
        self._last_interaction = now
        if self.state in (S.DRAG, S.FALL, S.SLEEP):
            return
        if self.quiet:
            self._effects.append(Effect("heart", 1))
            self._start_jump(S.REACT, now, height=0.0, tiny=True)
            return
        self._effects += [Effect("sparkle", 6), Effect("note", 1)]
        self._sound = "pop"
        self._start_special(now, "special")

    def drag_begin(self, grab: tuple[float, float], now: float) -> None:
        self._ensure_started(now)
        self._last_interaction = now
        gx = min(max(grab[0], -self.w * 0.6), self.w * 0.6)
        gy = min(max(grab[1], -self.h * 1.1), 0.0)
        self._grab = (gx, gy)
        self._cursor = (self.foot[0] + gx, self.foot[1] + gy)
        self._hist.clear()
        self._hist.append((now, *self._cursor))
        self._vel = (0.0, 0.0)
        self._acc = (0.0, 0.0)
        length = min(max(math.hypot(gx, gy + self.h / 2.0), self.h * 0.35), self.h * 1.2)
        self._pendulum = Pendulum(length)
        self._pendulum.angle = math.radians(self._rot.value) if self._rot_pivot is not None else 0.0
        self._pick_t0 = now
        self._waking_t0 = None
        self._turn = None
        self._dropping = False
        self._enter(S.DRAG, now, blend=0.12)

    def drag_to(self, cursor: tuple[float, float], now: float) -> None:
        if self.state is not S.DRAG:
            return
        self._cursor = (float(cursor[0]), float(cursor[1]))
        self._hist.append((now, *self._cursor))
        self._last_interaction = now

    def drag_end(self, now: float) -> None:
        if self.state is not S.DRAG:
            return
        self._last_interaction = now
        vx, vy = self._cursor_velocity(now)
        speed = math.hypot(vx, vy)
        if speed > MAX_THROW:
            vx, vy = vx * MAX_THROW / speed, vy * MAX_THROW / speed
        self._vx, self._vy = vx, vy
        self._rot = Spring(math.degrees(self._pendulum.angle), 0.0, stiffness=140.0, damping=9.0)
        self._rot.velocity = math.degrees(self._pendulum.velocity)
        self._rot_pivot = self._grab
        self._enter(S.FALL, now, blend=0.0)

    def sleep_now(self, now: float) -> None:
        self._ensure_started(now)
        if self.state in (S.DRAG, S.FALL):
            return
        self._start_sleep(now, "deep")

    def wake(self, now: float) -> None:
        self._ensure_started(now)
        self._last_interaction = now
        if self.state is S.SLEEP and self._waking_t0 is None:
            self._waking_t0 = now
            self._sound = "wake"
            if self.rng.random() < 0.25:
                self._say = ""

    def drop_in(self, world: World, now: float) -> None:
        """Appear above the floor, fall and land (used when a pet is created or shown)."""
        self._ensure_started(now)
        lo, hi = _range(world)
        x = min(max(self.foot[0], lo), hi)
        self.foot = (x, world.floor_y - max(2.2 * self.h, 160.0))
        self._vx, self._vy = 0.0, 0.0
        self._rot = Spring(0.0, 0.0, stiffness=140.0, damping=9.0)
        self._rot_pivot = None
        self._dropping = True
        self._fade_t0 = now
        self._waking_t0 = None
        self._enter(S.FALL, now, blend=0.0)

    def set_personality(self, p: Personality) -> None:
        self.p = p

    def set_quiet(self, on: bool) -> None:
        self.quiet = bool(on)
        if self.quiet and self.state in (S.WALK, S.HOP, S.SIT, S.SPECIAL) and self._started:
            now = self._last_tick or 0.0
            self._settled = self.state in (S.WALK, S.HOP)
            self._enter(S.IDLE, now, blend=0.3)

    def resize(self, width: float, height: float) -> None:
        self.w = max(1.0, float(width))
        self.h = max(1.0, float(height))

    # ------------------------------------------------------------------ helpers

    def _ensure_started(self, now: float) -> None:
        if self._started:
            return
        self._started = True
        self._since = now
        self._last_interaction = now
        self._next_decision = now + self.rng.uniform(1.0, 2.5)
        self._next_chatter = now + self.rng.uniform(120.0, 240.0)
        self._last_turn = now - 10.0

    def _enter(self, state: S, now: float, blend: float = 0.2) -> None:
        if blend > 0.0:
            self._blend_from = self._last_pose
            self._blend_t0 = now
            self._blend_len = blend
        else:
            self._blend_from = None
        self.state = state
        self._since = now

    def _to_idle(self, now: float, blend: float = 0.25) -> None:
        self._enter(S.IDLE, now, blend=blend)
        self._next_decision = now + self.rng.uniform(*self.p.idle_seconds)

    def _fit_world(self, world: World, now: float) -> None:
        """Keep a pet standing on the floor when the screen or taskbar changes."""
        if self.state in (S.DRAG, S.FALL):
            return
        x, y = self.foot
        lo, hi = _range(world)
        if x < lo or x > hi:
            x = min(max(x, lo), hi)
            self._settled = True
        if y < world.floor_y - 1.5 and self.state not in (S.HOP, S.REACT, S.SPECIAL):
            self.foot = (x, y)
            self._vx, self._vy = 0.0, 0.0
            self._rot_pivot = None
            self._enter(S.FALL, now, blend=0.1)
            return
        if y > world.floor_y + 0.5 or (y < world.floor_y - 1.5):
            y = world.floor_y
            self._settled = True
        self.foot = (x, y)

    def _breath(self, now: float, period_mul: float = 1.0, amp_mul: float = 1.0) -> tuple[float, float]:
        period = max(0.5, self.p.breath_period * period_mul)
        s = math.sin(math.tau * (now - self._phase0) / period)
        amp = self.p.breath_amp * amp_mul
        return 1.0 - amp * 0.6 * s, 1.0 + amp * s

    def _sway(self, now: float, mul: float = 1.0) -> float:
        period = max(0.5, self.p.breath_period * 1.9)
        return self.p.sway_degrees * mul * math.sin(math.tau * (now - self._phase0) / period + 0.7)

    def _breathing_pose(self, now: float, period_mul: float = 1.0, amp_mul: float = 1.0, sway: float = 1.0) -> Pose:
        sx, sy = self._breath(now, period_mul, amp_mul)
        return Pose(sx=sx, sy=sy, rot=self._sway(now, sway), flip=self.facing < 0)

    def _start_turn(self, facing: int, now: float) -> bool:
        facing = 1 if facing >= 0 else -1
        if facing == self.facing:
            return False
        self._turn = (now, self.facing)
        self.facing = facing
        self._last_turn = now
        return True

    def _apply_turn(self, pose: Pose, now: float) -> Pose:
        if self._turn is None:
            pose.flip = self.facing < 0
            return pose
        t0, before = self._turn
        u = ease_in_out_sine((now - t0) / TURN_SECONDS)
        if u >= 1.0:
            self._turn = None
            pose.flip = self.facing < 0
            return pose
        pose.flip = (before < 0) if u < 0.5 else (self.facing < 0)
        pose.sx *= max(0.12, abs(1.0 - 2.0 * u))
        return pose

    def _cursor_in_reach(self, world: World, radius_widths: float) -> tuple[bool, float]:
        if world.cursor is None:
            return False, 0.0
        cx, cy = world.cursor
        dx = cx - self.foot[0]
        if abs(dx) > radius_widths * self.w:
            return False, dx
        if cy < world.floor_y - 5.0 * self.h or cy > world.floor_y + self.h:
            return False, dx
        return True, dx

    def _track_cursor(self, world: World, now: float) -> bool:
        """Face a nearby cursor. True when the cursor has just come close."""
        near, dx = self._cursor_in_reach(world, self.p.look_radius)
        newly = near and not self._cursor_near
        self._cursor_near = near
        if near and abs(dx) > 0.3 * self.w and self._turn is None and now - self._last_turn > 0.6:
            self._start_turn(1 if dx > 0 else -1, now)
        return newly

    def _effective_weight(self, action: str, now: float) -> float:
        weight = self.p.weights.get(action, 0.0)
        cooldown = self.p.cooldowns.get(action, 0.0)
        last = self._last_used.get(action)
        if cooldown <= 0.0 or last is None:
            return weight
        return weight * motion.smoothstep((now - last) / cooldown)

    def _choose(self, now: float, world: World) -> str:
        lo, hi = _range(world)
        allowed = []
        for action in ACTIONS:
            if self.quiet and action not in ("stay", "look"):
                continue
            if action == "walk" and hi - lo < self.w * 0.8:
                continue
            allowed.append(action)
        weights = [self._effective_weight(a, now) for a in allowed]
        total = sum(weights)
        if total <= 0.0:
            return "stay"
        pick = self.rng.uniform(0.0, total)
        for action, weight in zip(allowed, weights):
            pick -= weight
            if pick <= 0.0:
                return action
        return allowed[-1]

    # ------------------------------------------------------------------ states

    def _idle(self, now: float, dt: float, world: World) -> Pose:
        newly = self._track_cursor(world, now)
        if newly and self.p.look_radius >= 4.0 and not self.quiet:
            # Curious pets perk up when the mouse comes by.
            self._start_look(now, lean=1.0, hold=self.rng.uniform(0.8, 1.4))
            if self.rng.random() < 0.2:
                self._effects.append(Effect("question", 1))
            return self._look(now, dt, world)
        if not self.quiet and now - self._last_interaction > self.p.sleep_after:
            self._start_sleep(now, "deep")
            return self._sleep(now, dt, world)
        if now >= self._next_chatter:
            self._next_chatter = now + self.rng.uniform(150.0, 300.0)
            self._say = ""
        if now >= self._next_decision:
            self._decide(now, world)
            if self.state is not S.IDLE:
                return {
                    S.LOOK: self._look,
                    S.WALK: self._walk,
                    S.HOP: self._hop,
                    S.SIT: self._sit,
                    S.SLEEP: self._sleep,
                    S.SPECIAL: self._special,
                }[self.state](now, dt, world)
        return self._breathing_pose(now)

    def _decide(self, now: float, world: World) -> None:
        self._next_decision = now + self.rng.uniform(*self.p.idle_seconds)
        lo, hi = _range(world)
        if not self.quiet and self.p.follow_chance > 0.0 and self._effective_weight("walk", now) > 0.3:
            near, dx = self._cursor_in_reach(world, 8.0)
            if near and abs(dx) > 1.8 * self.w and self.rng.random() < self.p.follow_chance:
                target = world.cursor[0] - math.copysign(1.3 * self.w, dx)  # type: ignore[index]
                self._last_used["walk"] = now
                self._start_walk(now, min(max(target, lo), hi))
                return
        action = self._choose(now, world)
        self._last_used[action] = now
        if action == "stay":
            return
        if action == "look":
            # With the mouse close by, keep watching it instead of glancing away.
            watching, _ = self._cursor_in_reach(world, self.p.look_radius)
            self._start_look(now, lean=0.6 if watching else 0.4, hold=self.rng.uniform(1.0, 2.2), around=not watching)
        elif action == "sit":
            self._enter(S.SIT, now, blend=0.15)
            self._rise_t0 = None
            low, high = (14.0, 30.0) if self.p.key == "sleepy" else (7.0, 16.0)
            self._sit_until = now + self.rng.uniform(low, high)
        elif action == "nap":
            self._start_sleep(now, "nap")
        elif action == "walk":
            if self.p.follow_chance > 0.0:
                near, dx = self._cursor_in_reach(world, 8.0)
                if near:
                    # Curious pets stroll over to the mouse and stop beside it.
                    if abs(dx) < 1.4 * self.w:
                        return
                    toward = 1.0 if dx > 0 else -1.0
                    reach = min(abs(dx) - 0.9 * self.w, self.p.walk_distance[1] * self.w)
                    self._start_walk(now, min(max(self.foot[0] + toward * reach, lo), hi))
                    return
            target = self._pick_walk_target(lo, hi)
            if target is None:
                return
            self._start_walk(now, target)
        elif action == "hop":
            self._hops_left = 1 if self.rng.random() < 0.6 else 2
            forward = self.facing * 0.35 * self.w if self.rng.random() < 0.6 else 0.0
            self._start_hop(now, forward, world)
        elif action == "twirl":
            self._effects.append(Effect("sparkle", 3))
            self._start_special(now, "twirl")

    def _pick_walk_target(self, lo: float, hi: float) -> float | None:
        x = self.foot[0]
        dist = self.rng.uniform(*self.p.walk_distance) * self.w
        direction = self.facing if self.rng.random() < 0.65 else -self.facing
        if x + direction * dist > hi or x + direction * dist < lo:
            direction = -direction
        target = min(max(x + direction * dist, lo), hi)
        if abs(target - x) < 0.5 * self.w:
            return None
        return target

    def _start_walk(self, now: float, target: float) -> None:
        x = self.foot[0]
        if abs(target - x) < 2.0:
            return
        turned = self._start_turn(1 if target > x else -1, now)
        self._walk_target = target
        self._walk_start = now + (TURN_SECONDS if turned else 0.0)
        self._walk_phase = 0.0
        self._walk_speed = 0.0
        self._enter(S.WALK, now, blend=0.15)

    def _walk(self, now: float, dt: float, world: World) -> Pose:
        lo, hi = _range(world)
        self._walk_target = min(max(self._walk_target, lo), hi)
        x, y = self.foot
        remaining = self._walk_target - x
        vmax = self.p.walk_speed * self.h
        base = self._breathing_pose(now, amp_mul=0.5, sway=0.0)
        if now < self._walk_start:
            return base
        if abs(remaining) < 0.5:
            self.foot = (self._walk_target, y)
            self._settled = True
            self._to_idle(now, blend=0.2)
            return base
        accel = ease_in_out_sine((now - self._walk_start) / 0.35)
        decel = motion.smoothstep(abs(remaining) / (0.6 * self.w))
        speed = max(vmax * min(accel, decel), min(12.0, vmax))
        step = min(abs(remaining), speed * dt)
        direction = 1.0 if remaining > 0 else -1.0
        if direction != self.facing and self._turn is None:
            self._start_turn(int(direction), now)
        self.foot = (x + direction * step, y)
        self._walk_speed = speed
        k = speed / vmax if vmax > 0 else 0.0
        steps_per_second = min(max(vmax / (0.32 * self.w), 1.6), 3.6)
        self._walk_phase += math.tau * steps_per_second * dt * k / 2.0
        s = math.sin(self._walk_phase)
        bounce = (0.08 if self.p.key == "playful" else 0.05) * self.h
        contact = 1.0 - abs(s)
        base.dy = -bounce * abs(s) * k
        base.rot = 5.0 * s * k
        base.sy *= 1.0 - 0.035 * contact * k
        base.sx *= 1.0 + 0.02 * contact * k
        return base

    def _start_look(self, now: float, lean: float, hold: float, around: bool = False) -> None:
        self._lean = lean
        self._look_until = now + hold
        self._look_back = None
        if around:
            before = self.facing
            self._start_turn(-self.facing, now)
            if self.rng.random() < 0.5:
                self._look_back = (now + hold * 0.6, before)
        self._enter(S.LOOK, now, blend=0.15)

    def _look(self, now: float, dt: float, world: World) -> Pose:
        if self._look_back is not None and now >= self._look_back[0]:
            self._start_turn(self._look_back[1], now)
            self._look_back = None
        if self._look_back is None:
            self._track_cursor(world, now)
        pose = self._breathing_pose(now, sway=0.3)
        span = max(0.01, self._look_until - self._since)
        k = bump((now - self._since) / span)
        pose.rot += self.facing * 4.0 * self._lean * k
        pose.sy *= 1.0 + 0.02 * self._lean * k
        if now >= self._look_until:
            self._to_idle(now, blend=0.2)
        return pose

    def _sit(self, now: float, dt: float, world: World) -> Pose:
        self._track_cursor(world, now)
        down = ease_in_out_cubic((now - self._since) / 0.45)
        if self._rise_t0 is None and now >= self._sit_until:
            if self.p.key == "sleepy" and not self.quiet and self.rng.random() < 0.3:
                self._start_sleep(now, "nap")
                return self._sleep(now, dt, world)
            self._rise_t0 = now
        amount = down
        if self._rise_t0 is not None:
            r = (now - self._rise_t0) / 0.4
            amount = down * (1.0 - motion.ease_out_back(r, 2.2))
            if r >= 1.0:
                self._rise_t0 = None
                self._to_idle(now, blend=0.15)
        pose = self._breathing_pose(now, period_mul=1.4, sway=0.5)
        pose.sy *= 1.0 - 0.1 * amount
        pose.sx *= 1.0 + 0.05 * amount
        return pose

    def _start_sleep(self, now: float, kind: str) -> None:
        self._sleep_kind = kind
        # A deep sleep lasts until someone says hello, or a good while at most.
        span = self.p.nap_seconds if kind == "nap" else (900.0, 2400.0)
        self._sleep_until = now + self.rng.uniform(*span)
        self._next_z = now + 1.2
        self._waking_t0 = None
        self._enter(S.SLEEP, now, blend=0.2)

    def _sleep(self, now: float, dt: float, world: World) -> Pose:
        settle = ease_in_out_sine((now - self._since) / 1.2)
        if self._waking_t0 is None and now >= self._sleep_until:
            self.wake(now)
        stretch = 0.0
        if self._waking_t0 is not None:
            w = (now - self._waking_t0) / 0.9
            settle *= 1.0 - ease_out_cubic(min(1.0, w / 0.6))
            stretch = bump((w - 0.4) / 0.6) if w > 0.4 else 0.0
            if w >= 1.0:
                self._waking_t0 = None
                self._last_interaction = now
                self._to_idle(now, blend=0.2)
        elif now >= self._next_z:
            self._next_z = now + self.rng.uniform(1.8, 2.4)
            self._effects.append(Effect("z", 1, at=(self.facing * 0.25 * self.w, -0.85 * self.h)))
        pose = self._breathing_pose(now, period_mul=1.7, amp_mul=1.4, sway=0.0)
        pose.rot = self.facing * 6.0 * settle
        pose.sy *= (1.0 - 0.06 * settle) * (1.0 + 0.08 * stretch)
        pose.sx *= (1.0 + 0.04 * settle) * (1.0 - 0.04 * stretch)
        pose.dim = 0.35 * settle
        return pose

    # jumps (hop, react, special) ------------------------------------------------

    def _start_jump(self, state: S, now: float, height: float, tiny: bool = False) -> None:
        self._hop_height = height
        self._hop_air = max(0.26, 2.0 * math.sqrt(2.0 * max(height, 1.0) / JUMP_GRAVITY))
        self._hop_from_x = self._hop_to_x = self.foot[0]
        self._hop_t0 = now
        self._tiny = tiny
        self._enter(state, now, blend=0.06)

    def _start_hop(self, now: float, forward: float, world: World) -> None:
        lo, hi = _range(world)
        self._start_jump(S.HOP, now, self.p.hop_height * self.h)
        self._hop_to_x = min(max(self.foot[0] + forward, lo), hi)
        self._sound = "hop"

    def _jump_pose(self, now: float, base: Pose, travel: bool) -> tuple[Pose, bool]:
        """Crouch, fly and wobble on landing. Returns (pose, finished)."""
        t = now - self._hop_t0
        y = self.foot[1]
        if t < CROUCH:
            k = ease_out_cubic(t / CROUCH)
            base.sy *= 1.0 - 0.16 * k
            base.sx *= 1.0 + 0.1 * k
            return base, False
        t -= CROUCH
        if t < self._hop_air:
            u = t / self._hop_air
            base.dy = -self._hop_height * 4.0 * u * (1.0 - u)
            stretch = 0.12 * (1.0 - u) ** 2 + 0.05 * u ** 4
            base.sy *= 1.0 + stretch
            base.sx *= 1.0 / math.sqrt(1.0 + stretch)
            if travel:
                self.foot = (motion.lerp(self._hop_from_x, self._hop_to_x, ease_in_out_sine(u)), y)
            return base, False
        if travel:
            self.foot = (self._hop_to_x, y)
        t -= self._hop_air
        if t < LAND_WOBBLE:
            s = 0.16 * math.exp(-7.0 * t) * math.cos(16.0 * t)
            base.sy *= 1.0 - s
            base.sx *= 1.0 + 0.6 * s
            return base, False
        return base, True

    def _hop(self, now: float, dt: float, world: World) -> Pose:
        pose, done = self._jump_pose(now, self._breathing_pose(now, amp_mul=0.5, sway=0.0), travel=True)
        if done:
            self._hops_left -= 1
            moved = abs(self._hop_to_x - self._hop_from_x) > 0.5
            if self._hops_left > 0:
                lo, hi = _range(world)
                forward = self._hop_to_x - self._hop_from_x
                self._start_jump(S.HOP, now, self.p.hop_height * self.h * 0.8)
                self._hop_to_x = min(max(self.foot[0] + forward, lo), hi)
                self._sound = "hop"
            else:
                self._settled = moved
                self._to_idle(now, blend=0.1)
        return pose

    def _react(self, now: float, dt: float, world: World) -> Pose:
        base = self._breathing_pose(now, sway=0.0)
        if self._tiny:
            t = (now - self._hop_t0) / 0.35
            k = bump(t)
            base.sy *= 1.0 + 0.05 * k
            base.sx *= 1.0 - 0.03 * k
            if t >= 1.0:
                self._to_idle(now, blend=0.1)
            return base
        pose, done = self._jump_pose(now, base, travel=False)
        if done:
            self._to_idle(now, blend=0.1)
        return pose

    def _start_special(self, now: float, kind: str) -> None:
        self._special_kind = kind
        height = (0.3 if kind == "special" else 0.18) * self.h
        self._start_jump(S.SPECIAL, now, height)
        self._hop_air = 0.8 if kind == "special" else 0.6

    def _special(self, now: float, dt: float, world: World) -> Pose:
        t = now - self._hop_t0
        spin_len = CROUCH + self._hop_air
        if t < spin_len + LAND_WOBBLE:
            pose, _ = self._jump_pose(now, self._breathing_pose(now, sway=0.0), travel=False)
            if t > CROUCH:
                u = ease_in_out_sine((t - CROUCH) / self._hop_air)
                pose.sx *= math.cos(math.tau * u)
            return pose
        # Two happy little bounces.
        b = t - spin_len - LAND_WOBBLE
        pose = self._breathing_pose(now, sway=0.0)
        if b < 0.5:
            u = (b % 0.25) / 0.25
            pose.dy = -0.08 * self.h * 4.0 * u * (1.0 - u)
            pose.sy *= 1.0 + 0.04 * math.sin(math.pi * u)
            return pose
        self._to_idle(now, blend=0.15)
        return pose

    # drag, fall, land ----------------------------------------------------------

    def _cursor_velocity(self, now: float) -> tuple[float, float]:
        recent = [s for s in self._hist if now - s[0] <= 0.08]
        if len(recent) < 2:
            return 0.0, 0.0
        t0, x0, y0 = recent[0]
        t1, x1, y1 = recent[-1]
        span = t1 - t0
        if span < 1e-3:
            return 0.0, 0.0
        # A cursor that stopped moving a moment ago has no speed left.
        if now - t1 > 0.05:
            return 0.0, 0.0
        return (x1 - x0) / span, (y1 - y0) / span

    def _drag(self, now: float, dt: float, world: World) -> Pose:
        vel = self._cursor_velocity(now)
        if dt > 0.0:
            ax = (vel[0] - self._vel[0]) / dt
            ay = (vel[1] - self._vel[1]) / dt
            self._acc = (0.5 * self._acc[0] + 0.5 * ax, 0.5 * self._acc[1] + 0.5 * ay)
        self._vel = vel
        self._pendulum.step(dt, max(-20000.0, min(20000.0, self._acc[0])), max(-20000.0, min(20000.0, self._acc[1])))
        gx, gy = self._grab
        cx, cy = self._cursor
        self.foot = (cx - gx, cy - gy)
        k = ease_out_cubic((now - self._pick_t0) / 0.25)
        pose = Pose(sx=1.0 - 0.03 * k, sy=1.0 + 0.06 * k, flip=self.facing < 0)
        pose.rot = math.degrees(self._pendulum.angle)
        pose.pivot = self._grab
        return pose

    def _fall(self, now: float, dt: float, world: World) -> Pose:
        lo, hi = _range(world)
        x, y = self.foot
        if y > world.floor_y + 0.5:
            # Let go below the floor (on the taskbar): pop up onto it.
            self.foot = (min(max(x, lo), hi), world.floor_y)
            self._start_land(now, 300.0)
            return self._landing(now, dt, world)
        self._vy += GRAVITY * dt
        self._vx *= 1.0 - min(0.6 * dt, 1.0)
        x += self._vx * dt
        y += self._vy * dt
        if x < lo:
            x, self._vx = lo, abs(self._vx) * 0.45
        elif x > hi:
            x, self._vx = hi, -abs(self._vx) * 0.45
        if y >= world.floor_y:
            self.foot = (x, world.floor_y)
            self._start_land(now, self._vy)
            return self._landing(now, dt, world)
        self.foot = (x, y)
        k = min(1.0, abs(self._vy) / 2400.0)
        pose = Pose(sx=1.0 - 0.06 * k, sy=1.0 + 0.12 * k, flip=self.facing < 0)
        if self._rot_pivot is not None:
            pose.rot = self._rot.step(dt)
            pose.pivot = self._rot_pivot
        return pose

    def _start_land(self, now: float, impact: float) -> None:
        impact = max(0.0, impact)
        amount = min(max(impact / 2600.0 * 0.32, 0.06), 0.32)
        self._land = Spring(-amount, 0.0, stiffness=420.0, damping=13.0)
        self._land_t0 = now
        self._effects.append(Effect("dust", 2 + int(4 * amount / 0.32), at=(0.0, 0.0)))
        if self._dropping:
            self._effects.append(Effect("sparkle", 4))
            self._sound = "pop"
            self._dropping = False
        elif impact > 500.0:
            self._sound = "land"
        self._vx = self._vy = 0.0
        self._enter(S.LAND, now, blend=0.0)

    def _landing(self, now: float, dt: float, world: World) -> Pose:
        s = self._land.step(dt)
        pose = self._breathing_pose(now, amp_mul=0.3, sway=0.0)
        pose.sy *= 1.0 + s
        pose.sx *= 1.0 - 0.7 * s
        if self._rot_pivot is not None:
            pose.rot = self._rot.step(dt)
            pose.pivot = self._rot_pivot
            if self._rot.settled(0.05):
                self._rot_pivot = None
        if (self._land.settled(2e-3) and self._rot_pivot is None) or now - self._land_t0 > 1.2:
            self._rot_pivot = None
            self._settled = True
            self._to_idle(now, blend=0.2)
        return pose


def _range(world: World) -> tuple[float, float]:
    lo, hi = world.min_x, world.max_x
    if hi < lo:
        mid = (lo + hi) / 2.0
        return mid, mid
    return lo, hi
