"""The pet's brain (controller), personalities, motion helpers and particles.

Everything here is pure Python driven by a fake clock, so minutes of pet life
run in well under a second.
"""
from __future__ import annotations

import _env  # noqa: F401

import math
import random
import unittest

from engine import motion, personality
from engine.controller import PetController
from engine.particles import KINDS, MAX_PARTICLES, ParticleSystem
from engine.pose import Pose, S, World

W, H = 100.0, 112.0
FLOOR = 1000.0
WORLD = World(floor_y=FLOOR, min_x=60.0, max_x=1860.0, cursor=None)


def make(key: str = "calm", *, quiet: bool = False, seed: int = 1, x: float = 900.0) -> PetController:
    return PetController(W, H, personality.get(key), foot=(x, FLOOR), rng=random.Random(seed), quiet=quiet)


class Sim:
    """Ticks a controller with a fake clock and keeps every result."""

    def __init__(self, ctrl: PetController, world: World = WORLD, fps: float = 30.0, t: float = 100.0) -> None:
        self.ctrl, self.world, self.dt, self.t = ctrl, world, 1.0 / fps, t
        self.results = []
        self.states = []

    def run(self, seconds: float, world: World | None = None):
        out = []
        for _ in range(int(round(seconds / self.dt))):
            self.t += self.dt
            r = self.ctrl.tick(self.t, world or self.world)
            out.append(r)
            self.states.append(self.ctrl.state)
        self.results += out
        return out


def finite_pose(p: Pose) -> bool:
    return all(math.isfinite(v) for v in (p.sx, p.sy, p.rot, p.dx, p.dy, p.dim, p.alpha))


class DropAndLandTests(unittest.TestCase):
    def test_drop_in_falls_lands_and_settles_once(self) -> None:
        c = make()
        sim = Sim(c)
        c.drop_in(WORLD, sim.t)
        self.assertLess(c.foot[1], FLOOR - 150)
        out = sim.run(2.5)
        self.assertEqual(c.foot[1], FLOOR)
        self.assertIn(S.LAND, sim.states)
        self.assertEqual(sum(r.settled for r in out), 1, "the landing should be saved exactly once")
        kinds = [e.kind for r in out for e in r.effects]
        self.assertIn("dust", kinds)
        self.assertIn("sparkle", kinds)
        self.assertIn("pop", [r.sound for r in out])
        # It fades in and squashes on landing.
        self.assertLess(out[0].pose.alpha, 0.6)
        self.assertLess(min(r.pose.sy for r in out), 0.95)
        self.assertTrue(all(finite_pose(r.pose) for r in out))

    def test_let_go_below_the_floor_pops_back_up(self) -> None:
        c = make()
        sim = Sim(c)
        c.drag_begin((0.0, -50.0), sim.t)
        c.drag_to((900.0, FLOOR + 80.0), sim.t + 0.01)
        sim.run(0.1)
        c.drag_end(sim.t)
        sim.run(1.5)
        self.assertEqual(c.foot[1], FLOOR)
        self.assertIn(c.state, (S.IDLE, S.LAND, S.LOOK))

    def test_floor_moves_down_then_up(self) -> None:
        c = make(quiet=True)
        sim = Sim(c)
        sim.run(0.5)
        lower = World(FLOOR + 40.0, WORLD.min_x, WORLD.max_x)
        out = sim.run(1.5, lower)
        self.assertEqual(c.foot[1], FLOOR + 40.0, "taskbar hidden: the pet should drop to the new floor")
        self.assertIn(S.FALL, sim.states)
        self.assertTrue(any(r.settled for r in out))
        higher = World(FLOOR - 30.0, WORLD.min_x, WORLD.max_x)
        out = sim.run(0.2, higher)
        self.assertEqual(c.foot[1], FLOOR - 30.0, "taskbar shown: the pet should stand on it, not under it")
        self.assertTrue(any(r.settled for r in out))

    def test_screen_shrinks_keeps_pet_inside(self) -> None:
        c = make(x=1800.0, quiet=True)
        sim = Sim(c)
        out = sim.run(0.3, World(FLOOR, 60.0, 1200.0))
        self.assertLessEqual(c.foot[0], 1200.0)
        self.assertTrue(any(r.settled for r in out))


class IdleTests(unittest.TestCase):
    def test_breathing_is_gentle_and_anchored_at_the_feet(self) -> None:
        for key in personality.PERSONALITIES:
            c = make(key, quiet=True)
            sim = Sim(c)
            out = sim.run(15.0)
            idle = [r for r, s in zip(out, sim.states) if s is S.IDLE and not r.fast]
            self.assertGreater(len(idle), 100, key)
            amp = max(abs(r.pose.sy - 1.0) for r in idle)
            self.assertGreaterEqual(amp, 0.009, f"{key}: breathing should be visible")
            self.assertLessEqual(amp, 0.031, f"{key}: breathing should stay within 1-3 %")
            self.assertTrue(all(r.pose.dx == 0.0 and r.pose.dy == 0.0 for r in idle), key)
            self.assertTrue(all(abs(r.pose.rot) <= 1.5 for r in idle), key)
            self.assertEqual({r.foot for r in out}, {(900.0, FLOOR)}, key)

    def test_quiet_mode_never_wanders_hops_or_sleeps(self) -> None:
        c = make("playful", quiet=True, seed=5)
        sim = Sim(c, fps=10.0)
        sim.run(900.0)
        self.assertTrue(set(sim.states) <= {S.IDLE, S.LOOK}, set(sim.states))
        self.assertEqual(c.foot, (900.0, FLOOR))

    def test_idle_is_slow_frame_rate(self) -> None:
        c = make("calm", quiet=True)
        sim = Sim(c)
        out = sim.run(30.0)
        slow = sum(not r.fast for r in out) / len(out)
        self.assertGreater(slow, 0.8, "an idle pet should mostly tick at the low frame rate")

    def test_faces_a_nearby_cursor(self) -> None:
        c = make("curious", quiet=True)
        c.facing = 1
        sim = Sim(c)
        left = World(FLOOR, WORLD.min_x, WORLD.max_x, cursor=(700.0, FLOOR - 50.0))
        sim.run(1.0, left)
        self.assertEqual(c.facing, -1)
        flips = [r.pose.flip for r in sim.run(0.5, left)]
        self.assertTrue(all(flips), "facing left = drawn mirrored")
        right = World(FLOOR, WORLD.min_x, WORLD.max_x, cursor=(1100.0, FLOOR - 50.0))
        out = sim.run(1.0, right)
        self.assertEqual(c.facing, 1)
        # The turn is eased: the drawing narrows through the middle of the turn.
        self.assertLess(min(r.pose.sx for r in out), 0.5)

    def test_far_cursor_is_ignored(self) -> None:
        c = make("calm", quiet=True)
        c.facing = 1
        sim = Sim(c)
        sim.run(2.0, World(FLOOR, WORLD.min_x, WORLD.max_x, cursor=(100.0, 300.0)))
        self.assertEqual(c.facing, 1)


class WanderTests(unittest.TestCase):
    def test_walks_stay_inside_and_face_the_way_they_go(self) -> None:
        world = World(FLOOR, 400.0, 1000.0)
        c = make("playful", seed=11, x=700.0)
        sim = Sim(c, world)
        last_x = c.foot[0]
        walked = 0.0
        states = set()
        for _ in range(int(240 * 30)):
            sim.t += 1 / 30
            r = c.tick(sim.t, world)
            states.add(c.state)
            x = r.foot[0]
            self.assertGreaterEqual(x, 400.0 - 1e-6)
            self.assertLessEqual(x, 1000.0 + 1e-6)
            if c.state is S.WALK:
                self.assertLessEqual(abs(r.pose.rot), 5.0 + 1e-6, "waddle rock is at most 5 degrees")
                if abs(x - last_x) > 0.01 and c._turn is None:
                    self.assertEqual(c.facing, 1 if x > last_x else -1, "walking backwards")
                walked += abs(x - last_x)
            last_x = x
        self.assertGreater(walked, 600.0, "a playful pet should stroll around")
        self.assertTrue({S.HOP, S.LOOK, S.SPECIAL} <= states, states)

    def test_cooldown_lowers_an_action_and_recovers(self) -> None:
        c = make("playful")
        c._ensure_started(0.0)
        full = c._effective_weight("walk", 0.0)
        c._last_used["walk"] = 10.0
        self.assertEqual(c._effective_weight("walk", 10.0), 0.0)
        self.assertLess(c._effective_weight("walk", 11.0), full)
        self.assertEqual(c._effective_weight("walk", 10.0 + c.p.cooldowns["walk"]), full)

    def test_curious_pet_comes_over(self) -> None:
        world = World(FLOOR, WORLD.min_x, WORLD.max_x, cursor=(1300.0, FLOOR - 40.0))
        for seed in range(5):
            c = make("curious", seed=seed, x=900.0)
            sim = Sim(c, world, fps=10.0)
            out = sim.run(120.0)
            later = [abs(r.foot[0] - 1300.0) for r in out[len(out) // 2:]]
            self.assertLess(sum(later) / len(later), 260.0, f"seed {seed}: a curious pet should hang around the mouse")


class SleepTests(unittest.TestCase):
    def test_sleep_dims_snores_and_wakes_on_hover(self) -> None:
        c = make("calm", seed=2)
        sim = Sim(c)
        sim.run(0.5)
        c.sleep_now(sim.t)
        out = sim.run(4.0)
        self.assertTrue(c.sleeping)
        self.assertTrue(any(e.kind == "z" for r in out for e in r.effects))
        self.assertGreater(out[-1].pose.dim, 0.3)
        self.assertGreater(abs(out[-1].pose.rot), 3.0, "a sleeping pet tilts")
        self.assertFalse(out[-1].fast, "sleep runs at the low frame rate")
        c.hover(True, sim.t)
        out = sim.run(1.5)
        self.assertFalse(c.sleeping)
        self.assertIn("wake", [r.sound for r in out])
        self.assertLess(out[-1].pose.dim, 0.01)

    def test_click_wakes_instead_of_jumping(self) -> None:
        c = make("calm")
        sim = Sim(c)
        c.sleep_now(sim.t)
        sim.run(2.0)
        c.click(sim.t)
        out = sim.run(1.5)
        self.assertFalse(c.sleeping)
        self.assertTrue(all(r.pose.dy == 0.0 for r in out))

    def test_dozes_off_when_left_alone(self) -> None:
        c = make("sleepy", seed=4)
        sim = Sim(c, fps=10.0)
        sim.run(c.p.sleep_after + 30.0)
        self.assertIn(S.SLEEP, sim.states)

    def test_deep_sleep_ends_eventually(self) -> None:
        c = make("calm", seed=4)
        sim = Sim(c, fps=5.0)
        c.sleep_now(sim.t)
        sim.run(2500.0)
        self.assertIs(sim.states[0], S.SLEEP)
        self.assertIn(S.IDLE, sim.states, "nobody woke it, but it should get up by itself eventually")


class ReactTests(unittest.TestCase):
    def test_click_jumps_with_hearts(self) -> None:
        c = make("playful", seed=7)
        sim = Sim(c)
        sim.run(0.5)
        c.click(sim.t)
        out = sim.run(1.6)
        self.assertIn(S.REACT, sim.states)
        self.assertLess(min(r.pose.dy for r in out), -0.15 * H, "a click makes the pet jump")
        self.assertGreater(max(r.pose.sy for r in out), 1.05, "stretch in the air")
        self.assertLess(min(r.pose.sy for r in out), 0.9, "squash before/after")
        self.assertIn("heart", [e.kind for r in out for e in r.effects])
        self.assertIn("pop", [r.sound for r in out])
        self.assertIsNot(c.state, S.REACT)

    def test_quiet_click_is_a_tiny_heart(self) -> None:
        c = make("playful", quiet=True)
        sim = Sim(c)
        c.click(sim.t)
        out = sim.run(1.0)
        effects = [e for r in out for e in r.effects]
        self.assertEqual([(e.kind, e.count) for e in effects], [("heart", 1)])
        self.assertTrue(all(r.pose.dy == 0.0 for r in out))
        self.assertTrue(all(r.sound is None for r in out))

    def test_double_click_spins(self) -> None:
        c = make("playful")
        sim = Sim(c)
        c.click(sim.t)
        sim.run(0.05)
        c.double_click(sim.t)
        out = sim.run(2.6)
        self.assertIn(S.SPECIAL, sim.states)
        self.assertLess(min(r.pose.sx for r in out), -0.8, "the spin passes through a mirrored pose")
        self.assertIn("sparkle", [e.kind for r in out for e in r.effects])
        self.assertIn(c.state, (S.IDLE, S.LOOK, S.WALK, S.HOP, S.SIT))


class DragTests(unittest.TestCase):
    def _drag(self, c: PetController, sim: Sim, path: list[tuple[float, float]]) -> list:
        out = []
        for x, y in path:
            sim.t += sim.dt
            c.drag_to((x, y), sim.t)
            out.append(c.tick(sim.t, sim.world))
        return out

    def test_dangles_like_a_pendulum(self) -> None:
        c = make()
        sim = Sim(c)
        sim.run(0.2)
        grab = (0.0, -80.0)
        c.drag_begin(grab, sim.t)
        start = (900.0, FLOOR - 80.0)
        # Lift, then yank to the right quickly and stop.
        path = [(start[0], start[1] - 10 * i) for i in range(10)]
        path += [(start[0] + 25 * i * i / 4, start[1] - 100) for i in range(1, 12)]
        out = self._drag(c, sim, path)
        self.assertEqual(c.state, S.DRAG)
        gx, gy = grab
        self.assertEqual(c.foot, (path[-1][0] - gx, path[-1][1] - gy), "the pet hangs from the grab point")
        self.assertEqual(out[-1].pose.pivot, grab)
        self.assertGreater(max(r.pose.rot for r in out), 8.0, "pulled right: the body lags behind (clockwise)")
        # Holding still: the swing dies down.
        hold = [path[-1]] * 120
        out = self._drag(c, sim, hold)
        self.assertLess(abs(out[-1].pose.rot), 2.0)

    def test_throw_flies_and_lands_inside(self) -> None:
        c = make()
        sim = Sim(c)
        c.drag_begin((0.0, -60.0), sim.t)
        path = [(900.0 + 30 * i, FLOOR - 300.0) for i in range(12)]
        self._drag(c, sim, path)
        c.drag_end(sim.t)
        self.assertEqual(c.state, S.FALL)
        self.assertGreater(c._vx, 500.0)
        out = sim.run(3.0)
        self.assertEqual(c.foot[1], FLOOR)
        self.assertGreater(c.foot[0], 1300.0, "thrown to the right")
        self.assertLessEqual(c.foot[0], WORLD.max_x)
        self.assertTrue(any(r.settled for r in out))
        self.assertIn("land", [r.sound for r in out])

    def test_throw_into_a_wall_bounces(self) -> None:
        world = World(FLOOR, 400.0, 1000.0)
        c = make(x=900.0)
        sim = Sim(c, world)
        c.drag_begin((0.0, -60.0), sim.t)
        path = [(900.0 + 40 * i, FLOOR - 400.0) for i in range(8)]
        for x, y in path:
            sim.t += sim.dt
            c.drag_to((x, y), sim.t)
            c.tick(sim.t, world)
        c.drag_end(sim.t)
        sim.run(3.0)
        self.assertLessEqual(c.foot[0], 1000.0)
        self.assertEqual(c.foot[1], FLOOR)

    def test_drag_wakes_and_interrupts(self) -> None:
        c = make()
        sim = Sim(c)
        c.sleep_now(sim.t)
        sim.run(2.0)
        c.drag_begin((0.0, -50.0), sim.t)
        self.assertEqual(c.state, S.DRAG)
        self.assertFalse(c.sleeping)


class SoakTests(unittest.TestCase):
    def test_long_random_life_keeps_every_invariant(self) -> None:
        world = World(FLOOR, 60.0, 1860.0)
        for key in personality.PERSONALITIES:
            for quiet in (False, True):
                rng = random.Random(hash((key, quiet)) & 0xFFFF)
                c = make(key, quiet=quiet, seed=rng.randrange(1000))
                t = 0.0
                dragging = False
                c.drop_in(world, t)
                for _ in range(int(20 * 60 * 15)):
                    t += 1 / 15
                    roll = rng.random()
                    cursor = (rng.uniform(0, 1920), rng.uniform(FLOOR - 600, FLOOR + 40)) if roll < 0.7 else None
                    w = World(FLOOR, 60.0, 1860.0, cursor)
                    if dragging:
                        c.drag_to((c.foot[0] + rng.uniform(-30, 30), c.foot[1] - 60 + rng.uniform(-30, 30)), t)
                        if roll < 0.05:
                            c.drag_end(t)
                            dragging = False
                    elif roll < 0.0015:
                        c.click(t)
                    elif roll < 0.002:
                        c.double_click(t)
                    elif roll < 0.0025:
                        c.drag_begin((rng.uniform(-40, 40), rng.uniform(-100, 0)), t)
                        dragging = True
                    elif roll < 0.003:
                        c.hover(rng.random() < 0.5, t)
                    elif roll < 0.0032:
                        c.sleep_now(t)
                    r = c.tick(t, w)
                    p = r.pose
                    self.assertTrue(finite_pose(p), (key, c.state, p))
                    self.assertTrue(0.0 <= p.alpha <= 1.0 and 0.0 <= p.dim <= 1.0, p)
                    self.assertLessEqual(abs(p.rot), 80.0, (key, c.state, p))
                    self.assertTrue(-1.3 <= p.sx <= 1.3 and 0.6 <= p.sy <= 1.4, (key, c.state, p))
                    if c.state not in (S.DRAG, S.FALL):
                        self.assertTrue(60.0 - 1e-6 <= r.foot[0] <= 1860.0 + 1e-6, (key, c.state, r.foot))
                        self.assertEqual(r.foot[1], FLOOR, (key, c.state))
                    if quiet:
                        self.assertNotIn(c.state, (S.WALK, S.HOP, S.SIT, S.SPECIAL), key)


class PersonalityTests(unittest.TestCase):
    def test_all_personalities_are_complete(self) -> None:
        self.assertEqual(set(personality.PERSONALITIES), {"calm", "playful", "sleepy", "curious"})
        for p in personality.PERSONALITIES.values():
            self.assertEqual(set(p.weights), set(personality.ACTIONS), p.key)
            self.assertTrue(set(p.cooldowns) >= set(personality.ACTIONS), p.key)
            self.assertTrue(0.01 <= p.breath_amp <= 0.03, p.key)
            self.assertTrue(p.title and p.blurb and len(p.blurb) < 80, p.key)

    def test_unknown_is_calm(self) -> None:
        self.assertEqual(personality.get("grumpy").key, "calm")
        self.assertEqual(personality.get(None).key, "calm")
        self.assertEqual(personality.get("PLAYFUL").key, "playful")

    def test_personalities_feel_different(self) -> None:
        """Over the same hour, playful moves far more than calm, and sleepy sleeps most."""
        stats = {}
        for key in personality.PERSONALITIES:
            c = make(key, seed=21)
            sim = Sim(c, fps=10.0)
            sim.run(1800.0)
            moving = sum(s in (S.WALK, S.HOP) for s in sim.states) / len(sim.states)
            asleep = sum(s is S.SLEEP for s in sim.states) / len(sim.states)
            stats[key] = (moving, asleep)
        self.assertGreater(stats["playful"][0], 2 * stats["calm"][0], stats)
        self.assertGreater(stats["sleepy"][1], stats["playful"][1], stats)


class MotionTests(unittest.TestCase):
    def test_easings_start_and_end_in_place(self) -> None:
        for f in (motion.ease_in_out_sine, motion.ease_out_cubic, motion.ease_in_out_cubic,
                  motion.ease_out_back, motion.ease_out_elastic, motion.smoothstep, motion.ease_in_cubic):
            self.assertAlmostEqual(f(0.0), 0.0, places=6, msg=f.__name__)
            self.assertAlmostEqual(f(1.0), 1.0, places=6, msg=f.__name__)
            self.assertAlmostEqual(f(-1.0), 0.0, places=6, msg=f.__name__)
            self.assertAlmostEqual(f(2.0), 1.0, places=6, msg=f.__name__)
        self.assertGreater(max(motion.ease_out_back(i / 100) for i in range(101)), 1.0)
        self.assertAlmostEqual(motion.bump(0.5), 1.0)
        self.assertAlmostEqual(motion.bump(0.0), 0.0)

    def test_spring_settles_on_target(self) -> None:
        s = motion.Spring(-0.3, 0.0, stiffness=420.0, damping=13.0)
        overshoot = 0.0
        for _ in range(60):
            overshoot = max(overshoot, s.step(1 / 30))
        self.assertGreater(overshoot, 0.0, "underdamped: a squash bounces back past rest")
        self.assertTrue(s.settled(2e-3))

    def test_pendulum_lags_and_damps(self) -> None:
        p = motion.Pendulum(60.0)
        for _ in range(6):
            p.step(1 / 30, ax=8000.0)
        self.assertGreater(p.angle, 0.1)
        for _ in range(150):
            p.step(1 / 30)
        self.assertLess(abs(p.angle), 0.02)
        self.assertLessEqual(abs(p.angle), p.limit)

    def test_blend(self) -> None:
        a = Pose(sx=1.0, sy=1.0, rot=0.0, dy=0.0, flip=False)
        b = Pose(sx=0.5, sy=1.5, rot=10.0, dy=-20.0, flip=True, pivot=(0.0, -10.0))
        m = motion.blend(a, b, 0.5)
        self.assertAlmostEqual(m.sx, 0.75)
        self.assertAlmostEqual(m.rot, 5.0)
        self.assertAlmostEqual(m.dy, -10.0)
        self.assertTrue(m.flip)
        self.assertEqual(m.pivot, (0.0, -10.0))
        self.assertFalse(motion.blend(a, b, 0.4).flip)


class ParticleTests(unittest.TestCase):
    def test_every_kind_lives_and_dies(self) -> None:
        for kind in KINDS:
            ps = ParticleSystem()
            ps.emit(kind, (500.0, 500.0), 3, random.Random(1))
            self.assertEqual(len(ps.particles), 3)
            seen_visible = False
            for _ in range(200):
                alive = ps.update(1 / 30)
                for p in ps.particles:
                    self.assertTrue(0.0 <= p.alpha <= 1.0, (kind, p))
                    self.assertTrue(math.isfinite(p.x) and math.isfinite(p.y))
                    seen_visible |= p.alpha > 0.5
                if not alive:
                    break
            self.assertFalse(ps.active, kind)
            self.assertTrue(seen_visible, kind)

    def test_hearts_rise_and_dust_stays_low(self) -> None:
        ps = ParticleSystem()
        ps.emit("heart", (0.0, 0.0), 1, random.Random(2))
        for _ in range(15):
            ps.update(1 / 30)
        self.assertLess(ps.particles[0].y, -15.0)
        ps = ParticleSystem()
        ps.emit("dust", (0.0, 0.0), 2, random.Random(2))
        for _ in range(9):
            ps.update(1 / 30)
        self.assertTrue(all(p.y > -12.0 for p in ps.particles))

    def test_needs_smooth_and_cap(self) -> None:
        ps = ParticleSystem()
        ps.emit("z", (0.0, 0.0), 1)
        self.assertTrue(ps.active)
        self.assertFalse(ps.needs_smooth, "z's are slow: the low frame rate is fine")
        ps.emit("heart", (0.0, 0.0), 1)
        self.assertTrue(ps.needs_smooth)
        ps.emit("sparkle", (0.0, 0.0), 500)
        self.assertLessEqual(len(ps.particles), MAX_PARTICLES)
        ps.emit("bogus", (0.0, 0.0), 1)  # unknown kinds don't crash
        ps.clear()
        self.assertFalse(ps.active)


if __name__ == "__main__":
    unittest.main()
