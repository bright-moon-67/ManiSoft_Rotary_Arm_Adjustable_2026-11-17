"""Advance the bundled PyElastica model one PositionVerlet step at a time."""

import elastica as ea
import numpy as np


class ElasticaSimulator(
    ea.BaseSystemCollection,
    ea.Constraints,
    ea.Connections,
    ea.Forcing,
    ea.Damping,
    ea.Contact,
    ea.CallBacks,
):
    def __init__(self, dt):
        super().__init__()
        self.dt = dt
        self._time_tracker = np.float64(0.0)
        self._stepper = ea.PositionVerlet()

    def finalize(self):
        super().finalize()
        self._do_step, self._stages = ea.extend_stepper_interface(self._stepper, self)

    def step(self):
        self._time_tracker = self._do_step(
            self._stepper, self._stages, self, self._time_tracker, self.dt,
        )
