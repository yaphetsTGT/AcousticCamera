# class for particle filtering of uav
import numpy as np
import Constants
import DelayAndSumBeamformer
import Geometry
import DetectorInterface

class CSingleParticle:

    # single particle is defined with position, weight and velocity
    def __init__(self, x, y, z, vx, vy, vz, weight):
        self.x = x
        self.y = y
        self.z = z
        self.vx = vx
        self.vy = vy
        self.vz = vz
        self.weight = weight
        self.IterationsCounter = 0

    def set_weight(self, new_weight):
        self.weight = new_weight

    def get_weight(self):
        return self.weight

    def get_position(self):
        return (self.x, self.y, self.z)

    def get_velocity(self):
        return (self.vx, self.vy, self.vz)

    def set_position(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def set_velocity(self, vx, vy, vz):
        self.vx = vx
        self.vy = vy
        self.vz = vz

    def move_particle(self, dt):
        # update position based on velocity and time step
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.z += self.vz * dt
        self.IterationsCounter += 1

class CParticleFilter:

    def __init__(self, num_particles):
        self.num_particles = num_particles
        self.particles = []
        for _ in range(num_particles):
            self.particles.append(self.CreateNewParticle())

    def CreateNewParticle(self):
        x = -Geometry.CameraWidth / 2 + np.random.uniform(0, Geometry.CameraWidth)
        y = -Geometry.CameraHeight / 2 + np.random.uniform(0, Geometry.CameraHeight)
        z = 2 * Geometry.CameraDistance * np.random.uniform(0, 1)
        vx = np.random.normal(0, 3)
        vy = np.random.normal(0, 3)
        vz = np.random.normal(0, 3)
        return CSingleParticle(x, y, z, vx, vy, vz, 1.0 / self.num_particles)  

    def ProcessNewMeasurement(self, measurement):
        dt = measurement.shape[0] / Constants.SAMPLE_RATE
        self.predict(dt)
        self.update_weights(measurement)
        self.resample()

    def predict(self, dt):
        for particle in self.particles:
            particle.move_particle(dt)

    def update_weights(self, measurement):
        total_weight = 0.0
        for particle in self.particles:
            # Calculate weight based on measurement likelihood (e.g., Gaussian)
            y = DelayAndSumBeamformer.DelayAndSumBeamformer(measurement, particle.get_position())
            weight = np.sum(y**2)  # Example: weight based on energy of the beamformed signal
            particle.set_weight(weight)
            total_weight += weight

        # Normalize weights
        for particle in self.particles:
            particle.set_weight(particle.get_weight() / total_weight)

    def resample(self):
        # one fourth of the particles with the lowest weights are replaced with new random particles
        # one half of the particles with the lowest weights are replaced by random modification of existing particles
        # the remaining particles with highest weights are kept as is
        weights = np.array([particle.get_weight() for particle in self.particles])
        sorted_indices = np.argsort(weights)
        num_lowest = self.num_particles // 4
        num_modified = self.num_particles // 2
        # Replace the lowest weight particles with new random particles
        for i in range(num_lowest):
            self.particles[sorted_indices[i]] = self.CreateNewParticle()
        # Replace the next lowest weight particles by random modification of existing particles
        for i in range(num_lowest, num_lowest + num_modified):
            old_particle = self.particles[sorted_indices[i]]
            new_particle = self.CreateNewParticle()
            new_particle.set_position(
                old_particle.x + np.random.uniform(-1, 1),
                old_particle.y + np.random.uniform(-1, 1),
                old_particle.z + np.random.uniform(-1, 1)
            )
            new_particle.set_velocity(
                old_particle.vx + np.random.uniform(-1, 1),
                old_particle.vy + np.random.uniform(-1, 1),
                old_particle.vz + np.random.uniform(-1, 1)
            )
            self.particles[sorted_indices[i]] = new_particle

    def GetHeatMap(self):
        # Create a heatmap based on the particle positions and weights
        heatmap = np.ones((50, 50)) * 1e-10
        for particle in self.particles:
            if particle.IterationsCounter < 2:  # Only consider particles that have been around for at least 5 iterations
                continue
            x_idx = int((particle.x + Geometry.CameraWidth / 2) / Geometry.CameraWidth * heatmap.shape[1])
            y_idx = int((particle.y + Geometry.CameraHeight / 2) / Geometry.CameraHeight * heatmap.shape[0])
            if 0 <= x_idx < heatmap.shape[1] and 0 <= y_idx < heatmap.shape[0]:
                # add up a gaussian mixture model inspired by the particles weight and position to the heatmap
                x = np.linspace(-Geometry.CameraWidth / 2, Geometry.CameraWidth / 2, heatmap.shape[1])
                y = np.linspace(-Geometry.CameraHeight / 2, Geometry.CameraHeight / 2, heatmap.shape[0])
                X, Y = np.meshgrid(x, y)
                sigma = 0.5  # Standard deviation for the Gaussian
                gaussian = np.exp(-((X - particle.x) ** 2 + (Y - particle.y) ** 2) / (2 * sigma ** 2))
                heatmap += gaussian * particle.get_weight()
                #heatmap[y_idx, x_idx] += particle.get_weight()
        return heatmap

class CParticleFilterDetector(DetectorInterface.CDetectorInterface):

    def __init__(self, num_particles=100):
        super().__init__(Constants.SAMPLE_RATE)
        self.particle_filter = CParticleFilter(num_particles)

    def ProcessNewBlock(self, block):
        self.particle_filter.ProcessNewMeasurement(block)
        heatmap = self.particle_filter.GetHeatMap()
        heatmap /= np.sum(heatmap)  # Normalize the heatmap to sum to 1
        return heatmap