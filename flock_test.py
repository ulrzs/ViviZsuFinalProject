import numpy as np
from entities.pigeon import Pigeon
from entities.crow import Crow
from sim.world import World

rng = np.random.default_rng(42)  # fixed seed so runs are identical

N = 20
dt = 0.65
steps = 500
noise_strength = 0.07

# Create the world and give it the tuned boundary settings from main.py
world = World(size=200.0, margin=20.0, boundary_strength=0.45)

# Create the flock with parameters matching main.py
pigeons = []
for _ in range(N):
    pos = rng.uniform(55.0, 145.0, size=2)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    speed = rng.uniform(1.0, 2.0)
    vel = np.array([np.cos(angle), np.sin(angle)]) * speed

    p = Pigeon(pos, vel, max_speed=2.2)
    p.max_force = 0.3
    p.perception_radius = 70.0
    p.separation_radius = 15.0
    p.evade_radius = 45.0
    p.w_separation = 16.0
    p.w_alignment = 0.35
    p.w_cohesion = 0.035
    p.w_food = 9.0
    p.w_crow = 55.0
    p.update_heading()
    pigeons.append(p)
world.pigeons = pigeons

food_pos = np.array([100.0, 100.0])

# Create the crow and attach it to the world
crow_pos = rng.uniform(30.0, 170.0, size=2)
crow_angle = rng.uniform(0.0, 2.0 * np.pi)
crow_vel = np.array([np.cos(crow_angle), np.sin(crow_angle)]) * 2.0
crow = Crow(crow_pos, crow_vel, max_speed=2.7, chase_radius=75.0, patrol_weight=0.25)
crow.max_force = 0.3
crow.update_heading()
world.crow = crow

# Build the k-d tree once for the initial positions before the loop starts
world.build_neighbour_tree()


def average_spread(flock):
    center = np.mean([p.position for p in flock], axis=0)
    distances = [np.linalg.norm(p.position - center) for p in flock]
    return np.mean(distances)


def order_parameter(flock):
    headings = []
    for p in flock:
        speed = np.linalg.norm(p.velocity)
        if speed > 0:
            headings.append(p.velocity / speed)
    return np.linalg.norm(np.mean(headings, axis=0))


for step in range(steps):
    # Drop the breadcrumb once
    if step == 100:
        world.add_breadcrumb(food_pos)

    # Phase 1: compute every acceleration BEFORE moving anyone
    accels = [
        p.compute_acceleration(world) + rng.normal(0.0, noise_strength, size=2)
        for p in pigeons
    ]
    crow_acc = (
        crow.compute_acceleration(world) + rng.normal(0.0, noise_strength * 0.6, size=2)
        if crow is not None
        else None
    )

    # Phase 2: apply them and clamp positions inside the arena
    for p, acc in zip(pigeons, accels):
        p.velocity += acc * dt
        if crow is not None:
            offset = p.position - crow.position
            dist = float(np.linalg.norm(offset))
            if 0.0 < dist < 28.0:
                away = offset / dist
                p.velocity += away * 0.22
        p.limit_speed()
        p.position += p.velocity * dt
        p.position = np.clip(p.position, 2.0, world.size - 2.0)
        p.update_heading()

    if crow is not None and crow_acc is not None:
        crow.velocity += crow_acc * dt
        crow.limit_speed()
        crow.position += crow.velocity * dt
        crow.position = np.clip(crow.position, 2.0, world.size - 2.0)
        crow.update_heading()

    # Rebuild the k-d tree once per step after positions update
    world.build_neighbour_tree()

    # Phase 2b: eating and cleanup
    crumbs_before = len(world.breadcrumbs)
    world.update_breadcrumbs(dt)
    if len(world.breadcrumbs) < crumbs_before:
        print(f"crumb eaten at step {step}")

    # Phase 3: measure
    if step % 10 == 0 and step >= 90:
        center = np.mean([p.position for p in pigeons], axis=0)
        print(f"step {step:3d}  distance to food = {np.linalg.norm(center - food_pos):.1f}  crumbs = {len(world.breadcrumbs)}")

    if step % 50 == 0:
        avg_speed = np.mean([np.linalg.norm(p.velocity) for p in pigeons])
        lonely = sum(1 for p in pigeons if len(world.get_neighbours(p)) == 0)

        min_dist = min(np.linalg.norm(p.position - crow.position) for p in pigeons) if pigeons else float("inf")
        crow_state = "chasing" if min_dist < crow.chase_radius else "patrol"

        print(f"step {step:3d}  spread = {average_spread(pigeons):.2f}  speed = {avg_speed:.2f}  order = {order_parameter(pigeons):.2f}  alone = {lonely}  crumbs = {len(world.breadcrumbs)}")
        print(f"          crow pos = ({crow.position[0]:.1f}, {crow.position[1]:.1f})  state = {crow_state}  nearest pigeon = {min_dist:.1f}")