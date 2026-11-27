import numpy as np


def _apply_close_evasion(bird, world, away_radius: float = 28.0, nudge: float = 0.22):
    if getattr(bird, "w_crow", None) is None or world.crow is None:
        return
    offset = bird.position - world.crow.position
    dist = float(np.linalg.norm(offset))
    if 0.0 < dist < away_radius:
        bird.velocity += (offset / dist) * nudge


def _finalize_bird(bird, world, dt: float):
    bird.limit_speed()
    bird.position += bird.velocity * dt
    bird.position = np.clip(bird.position, 2.0, world.size - 2.0)
    bird.update_heading()


def step_euler(bird, acc, world, dt: float):
    bird.velocity = bird.velocity + acc * dt
    _apply_close_evasion(bird, world)
    _finalize_bird(bird, world, dt)


def step_verlet(bird, acc, world, dt: float, compute_acc_fn):
    return 


def step_rk4(bird, world, dt: float, compute_acc_fn):
    return