from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from scipy.ndimage import rotate

from entities.crow import Crow
from entities.pigeon import Pigeon
from plotting import (
    plot_order_vs_chaos,
    plot_saved_results,
    plot_speed_distribution,
)
from sim.integrators import step_euler, step_rk4, step_verlet
from sim.world import World

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
PIG_SPRITE_PATH = BASE_DIR / "assets" / "pig.png"
CROW_SPRITE_PATH = BASE_DIR / "assets" / "crow.png"

#--------------------------------------------------------------------------------------------------------
#helper functions for sprite loading and rotation caching

def load_sprite(path: Path) -> np.ndarray:
    img = plt.imread(path)
    if img.dtype == np.uint8:
        img = img.astype(float) / 255.0
    if img.shape[-1] == 3:
        alpha = np.ones((img.shape[0], img.shape[1], 1), dtype=float)
        img = np.concatenate([img, alpha], axis=-1)
    return img

def get_cached_rotated(sprite: np.ndarray, heading_rad: float, cache: dict, step_deg: int = 10) -> np.ndarray:
    deg = int(round(np.degrees(heading_rad) / step_deg) * step_deg) % 360
    if deg not in cache:
        rotated = rotate(sprite, angle=float(deg), reshape=True, order=0)
        cache[deg] = np.clip(rotated, 0.0, 1.0)
    return cache[deg]


#--------------------------------------------------------------------------------------------------------
#helper functions for user prompts

def prompt_solver() -> str:
    while True:
        print("\nChoose integration method:")
        print("  [1] Forward Euler")
        print("  [2] Velocity-Verlet")
        print("  [3] Runge-Kutta 4th Order (RK4)")
        choice = input("Select method (1/2/3): ").strip()

        mapping = {
            "1": "euler",
            "2": "verlet",
            "3": "rk4",
        }
        if choice in mapping:
            return mapping[choice]
        print("Invalid selection. Please enter 1, 2, or 3.")

def prompt_post_stop_action() -> str:
    while True:
        print("\nAnimation stopped. Choose an option:")
        print("  1. Stop")
        print("  2. Choose method")
        print("  3. Analyze")
        choice = input("Enter 1, 2, or 3: ").strip()
        if choice in ("1", "2", "3"):
            return choice
        print("Please enter 1, 2, or 3.")

def prompt_analysis_choice():
    while True:
        print("\nAnalyze — Choose a plot from plotting.py:")
        print("  1. Saved solver results comparison (Euler / Verlet / RK4)")
        print("  2. Order vs. chaos (noise sweep)")
        print("  3. Speed distribution (Maxwell-Boltzmann)")
        print("  4. Back")
        choice = input("Enter 1, 2, 3, or 4: ").strip()

        if choice == "1":
            plot_saved_results(RESULTS_DIR)
            return
        if choice == "2":
            try:
                plot_order_vs_chaos(results_dir=RESULTS_DIR)
            except NotImplementedError as exc:
                print(f"Note: {exc}")
            return
        if choice == "3":
            try:
                plot_speed_distribution(results_dir=RESULTS_DIR)
            except NotImplementedError as exc:
                print(f"Note: {exc}")
            return
        if choice == "4":
            return
        print("Please enter 1, 2, 3, or 4.")
#--------------------------------------------------------------------------------------------------------
#metric/data logging helpers

def compute_spread(pigeons) -> float:
    if not pigeons:
        return 0.0
    center = np.mean([p.position for p in pigeons], axis=0)
    return float(np.mean([np.linalg.norm(p.position - center) for p in pigeons]))

#calculates how aligned the pigeons' flight directions are on a scale from 0.0 to 1.0
def compute_order(pigeons) -> float:
    headings = []
    for p in pigeons:
        speed = float(np.linalg.norm(p.velocity))
        if speed > 0.0:
            headings.append(p.velocity / speed)
    if not headings:
        return 0.0
    return float(np.linalg.norm(np.mean(headings, axis=0)))


def compute_min_crow_dist(pigeons, crow) -> float:
    if not pigeons or crow is None:
        return np.nan
    return float(min(np.linalg.norm(p.position - crow.position) for p in pigeons))


def save_run_data(solver: str, history: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"run_{solver}.npz"
    speeds_arr = (
        np.array(history["speeds"], dtype=float)
        if history["speeds"]
        else np.empty((0, 0), dtype=float)
    )
    np.savez(
        out_path,
        solver=np.array(solver),
        time=np.array(history["time"], dtype=float),
        spread=np.array(history["spread"], dtype=float),
        order=np.array(history["order"], dtype=float),
        avg_speed=np.array(history["avg_speed"], dtype=float),
        min_crow_dist=np.array(history["min_crow_dist"], dtype=float),
        speeds=speeds_arr,
    )
    print(f"Saved {len(history['time'])} frames to {out_path}")

#--------------------------------------------------------------------------------------------------------

def run_simulation(solver: str, pig_sprite: np.ndarray, crow_sprite: np.ndarray):
    rng = np.random.default_rng(42)
    num_pigeons = 20
    dt = 0.65
    noise_strength = 0.07

    pig_cache = {}
    crow_cache = {}

    world = World(size=200.0, margin=20.0, boundary_strength=0.45)

    pigeons = []
    for _ in range(num_pigeons):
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

    crow_pos = rng.uniform(30.0, 170.0, size=2)
    crow_angle = rng.uniform(0.0, 2.0 * np.pi)
    crow_vel = np.array([np.cos(crow_angle), np.sin(crow_angle)]) * 2.0
    crow = Crow(crow_pos, crow_vel, max_speed=2.7, chase_radius=75.0, patrol_weight=0.25)
    crow.max_force = 0.3
    crow.update_heading()
    world.crow = crow

    world.build_neighbour_tree()

    history = {
        "time": [],
        "spread": [],
        "order": [],
        "avg_speed": [],
        "min_crow_dist": [],
        "speeds": [],
    }
    state = {"sim_time": 0.0, "paused": False, "saved": False}

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.set_xlim(0, world.size)
    ax.set_ylim(0, world.size)
    ax.set_aspect("equal")
    ax.set_facecolor("#77BD278D")
    ax.set_title(f"Pigeon Flock & Crow [{solver.upper()}] — Click: crumb | Space: pause | Close: stop")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    crumb_scatter = ax.scatter([], [], c="#c88a2b", s=40, edgecolors="#5c3d0c", linewidths=0.8, zorder=2)

    pig_boxes = []
    pig_images = []
    for p in world.pigeons:
        img_box = OffsetImage(
            get_cached_rotated(pig_sprite, p.heading, pig_cache),
            zoom=0.7,
            interpolation="nearest",
        )
        box = AnnotationBbox(img_box, (p.position[0], p.position[1]), frameon=False, zorder=3)
        ax.add_artist(box)
        pig_images.append(img_box)
        pig_boxes.append(box)

    crow_box = None
    crow_img_box = None
    if world.crow is not None:
        crow_img_box = OffsetImage(
            get_cached_rotated(crow_sprite, world.crow.heading, crow_cache),
            zoom=1.0,
            interpolation="nearest",
        )
        crow_box = AnnotationBbox(
            crow_img_box,
            (world.crow.position[0], world.crow.position[1]),
            frameon=False,
            zorder=4,
        )
        ax.add_artist(crow_box)

    def pigeon_acc_fn(bird):
        return bird.compute_acceleration(world) + rng.normal(0.0, noise_strength, size=2)

    def crow_acc_fn(bird):
        return bird.compute_acceleration(world) + rng.normal(0.0, noise_strength * 0.6, size=2)

    def update(_frame):
        if state["paused"]:
            return [crumb_scatter, *pig_boxes, *([crow_box] if crow_box is not None else [])]

        pig_accels = [pigeon_acc_fn(p) for p in world.pigeons]
        crow_acc = crow_acc_fn(world.crow) if world.crow is not None else None

        for p, acc in zip(world.pigeons, pig_accels):
            if solver == "euler":
                step_euler(p, acc, world, dt)
            elif solver == "verlet":
                step_verlet(p, acc, world, dt, pigeon_acc_fn)
            elif solver == "rk4":
                step_rk4(p, world, dt, pigeon_acc_fn)

        if world.crow is not None and crow_acc is not None:
            if solver == "euler":
                step_euler(world.crow, crow_acc, world, dt)
            elif solver == "verlet":
                step_verlet(world.crow, crow_acc, world, dt, crow_acc_fn)
            elif solver == "rk4":
                step_rk4(world.crow, world, dt, crow_acc_fn)

        world.build_neighbour_tree()
        world.update_breadcrumbs(dt)

        frame_speeds = [float(np.linalg.norm(p.velocity)) for p in world.pigeons]
        state["sim_time"] += dt
        history["time"].append(state["sim_time"])
        history["spread"].append(compute_spread(world.pigeons))
        history["order"].append(compute_order(world.pigeons))
        history["avg_speed"].append(float(np.mean(frame_speeds)) if frame_speeds else 0.0)
        history["min_crow_dist"].append(compute_min_crow_dist(world.pigeons, world.crow))
        history["speeds"].append(frame_speeds)

        if world.breadcrumbs:
            crumb_coords = np.array([c.position for c in world.breadcrumbs])
            crumb_scatter.set_offsets(crumb_coords)
        else:
            crumb_scatter.set_offsets(np.empty((0, 2)))

        for p, box, img_box in zip(world.pigeons, pig_boxes, pig_images):
            img_box.set_data(get_cached_rotated(pig_sprite, p.heading, pig_cache))
            pos = (float(p.position[0]), float(p.position[1]))
            box.xy = pos
            box.xybox = pos

        if world.crow is not None and crow_box is not None and crow_img_box is not None:
            crow_img_box.set_data(get_cached_rotated(crow_sprite, world.crow.heading, crow_cache))
            c_pos = (float(world.crow.position[0]), float(world.crow.position[1]))
            crow_box.xy = c_pos
            crow_box.xybox = c_pos

        artists = [crumb_scatter, *pig_boxes]
        if crow_box is not None:
            artists.append(crow_box)
        return artists

    anim = FuncAnimation(fig, update, interval=50, blit=False)

    def stop_and_save_once():
        event_source = getattr(anim, "event_source", None)
        if event_source is not None:
            try:
                event_source.stop()
            except Exception:
                pass
        if not state["saved"]:
            state["saved"] = True
            save_run_data(solver, history)

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        world.add_breadcrumb([float(event.xdata), float(event.ydata)])

    def on_key(event):
        if event.key == " ":
            state["paused"] = not state["paused"]
            if state["paused"]:
                event_source = getattr(anim, "event_source", None)
                if event_source is not None:
                    try:
                        event_source.stop()
                    except Exception:
                        pass
                ax.set_title(f"PAUSED [{solver.upper()}] — Space: resume | Close window to stop")
            else:
                event_source = getattr(anim, "event_source", None)
                if event_source is not None:
                    try:
                        event_source.start()
                    except Exception:
                        pass
                ax.set_title(f"Pigeon Flock & Crow [{solver.upper()}] — Click: crumb | Space: pause | Close: stop")
            fig.canvas.draw_idle()
        elif event.key in ("q", "escape"):
            stop_and_save_once()
            plt.close(fig)

    def on_close(_event):
        stop_and_save_once()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)

    plt.tight_layout()
    plt.show()
    stop_and_save_once()


def main():
    pig_sprite = load_sprite(PIG_SPRITE_PATH)
    crow_sprite = load_sprite(CROW_SPRITE_PATH)

    solver = prompt_solver()
    run_simulation(solver, pig_sprite, crow_sprite)

    while True:
        action = prompt_post_stop_action()
        if action == "1":
            print("Stopping program.")
            break
        if action == "2":
            solver = prompt_solver()
            run_simulation(solver, pig_sprite, crow_sprite)
        elif action == "3":
            prompt_analysis_choice()


if __name__ == "__main__":
    main()