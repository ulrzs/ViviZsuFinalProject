import numpy as np
from entities.bird import Bird


class Crow(Bird):
    def __init__(self, position, velocity, max_speed=5.0, chase_radius=80.0, patrol_weight=0.25):
        super().__init__(position, velocity, max_speed)
        self.chase_radius = chase_radius
        self.patrol_weight = patrol_weight #how gently crow drifts toward the flock when out of chase range
        self.max_force = 0.6

    def compute_acceleration(self, world):
        if not world.pigeons: #if pigeon list is empty
            return world.boundary_force(self)

        nearest_pigeon = None
        min_dist = float("inf")

        for p in world.pigeons:
            dist = np.linalg.norm(p.position - self.position)
            if dist < min_dist:
                min_dist = dist
                nearest_pigeon = p

        to_target = nearest_pigeon.position - self.position
        dist = min_dist

        #how the crow steers (desired acceleration vector) depending on whether the closest pigeon is inside chasing range or farther away
        if 0 < dist < self.chase_radius:
            desired = (to_target / dist) * self.max_force
        else:
            flock_center = np.mean([p.position for p in world.pigeons], axis=0)
            to_center = flock_center - self.position
            center_dist = np.linalg.norm(to_center)
            if center_dist > 0:
                desired = (to_center / center_dist) * (self.max_force * self.patrol_weight)
            else:
                desired = np.zeros(2)

        force_length = np.linalg.norm(desired)
        if force_length > self.max_force:
            desired = (desired / force_length) * self.max_force

        return desired + world.boundary_force(self)