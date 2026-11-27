from entities.bird import Bird
import numpy as np

class Pigeon(Bird):
    def __init__(self, position, velocity, max_speed=4.0):
        super().__init__(position, velocity, max_speed) # runs Birds setup first so pos, vel, max_s and heading already exist
        self.perception_radius = 50.0
        self.separation_radius = 15.0
        self.evade_radius = 40.0 
        self.max_force = 0.5
        #behavior weights
        self.w_separation = 1.5
        self.w_alignment = 1.0
        self.w_cohesion = 1.0
        self.w_food = 0.0
        self.w_crow = 4.0 #crow evasion weight
        


    def separation(self, neighbours): # to avoid crowding push yourself this way, just gives the desired direction
        total = np.zeros(2)
        for pig in neighbours:
            offset = self.position - pig.position
            dist = np.linalg.norm(offset)
            if 0 < dist < self.separation_radius:
                # Stronger push as dist -> 0, smooth 0 at separation_radius
                strength = (self.separation_radius - dist) / self.separation_radius
                total += (offset / dist) * strength
        return total

    def alignment(self, neighbours): #steers the pigeon toward the average velocity of nearby pigeons so they fly in the same general direction
        if len(neighbours) == 0:
            return np.zeros(2)
        desired = np.mean([pig.velocity for pig in neighbours], axis=0) - self.velocity
        norm = np.linalg.norm(desired)
        return desired / norm if norm > 0 else np.zeros(2)
    

    def cohesion(self, neighbours): #steers the pigeon toward the average position (center of the nearby group) so birds don't get isolated
        if len(neighbours) == 0:
            return np.zeros(2)
        desired = np.mean([pig.position for pig in neighbours], axis=0) - self.position
        norm = np.linalg.norm(desired)
        return desired / norm if norm > 0 else np.zeros(2)


    def compute_acceleration(self, world):
        neighbours = world.get_neighbours(self)
        sep = self.separation(neighbours)
        ali = self.alignment(neighbours)
        coh = self.cohesion(neighbours)
        food = self.seek_food(world.breadcrumbs)
        evade = self.evade_crow(world.crow)
        total = (self.w_separation * sep + self.w_alignment * ali + self.w_cohesion * coh + self.w_food * food + self.w_crow * evade)
                
        force_length = np.linalg.norm(total)
        if force_length > self.max_force:
            total = total / force_length * self.max_force

        return total + world.boundary_force(self)
    
    def seek_food(self, breadcrumbs): #returns unit vector pointing toward nearest breadcrumb within perception radius
        nearest = None
        nearest_dist = self.perception_radius

        for crumb in breadcrumbs:
            dist = np.linalg.norm(crumb.position - self.position)
            if 0 < dist < nearest_dist:
                nearest = crumb
                nearest_dist = dist

        if nearest is None:
            return np.zeros(2)
            
        return (nearest.position - self.position) / nearest_dist

    def evade_crow(self, crow):
        if crow is None:
            return np.zeros(2)

        offset = self.position - crow.position #pig-crow: vector pointing away from crow to pigeon
        dist = np.linalg.norm(offset)

        if 0 < dist < self.evade_radius:
            return offset / (dist ** 2) #inverse square repulsion force to steer away from the crow (like separation)

        return np.zeros(2) #if crow is outside the evade radius, no force is applied



