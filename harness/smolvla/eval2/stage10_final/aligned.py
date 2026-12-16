"""Optional horizontal visual servo. The model controls z, rotation and fingers."""

import numpy as np


class Aligned:
    def __init__(self, client, cap):
        self.client = client
        self.cap = cap
        self.count = 0

    def predict(self, obs, options=None):
        actions = self.client.predict(obs, options=options).copy()
        position = obs['states'][:3]

        # Here we calculate the horizontal distance between the gripper and target.
        xy = (self.cap[:2] - position[:2]) / 0.05
        self.count += 1

        native_xy = actions[:, :2].copy()

        # This limits the correction so the robot does not move too far at once.
        guided_xy = np.clip(xy, -0.22, 0.22)

        # Combine the model prediction and visual guidance equally.
        # The model still controls height, rotation, and the gripper.
        actions[:, :2] = 0.5 * native_xy + 0.5 * guided_xy

        print(
            'ALIGN',
            self.count,
            np.round(position, 3),
            np.round(actions[:, 2].mean(), 3),
            np.round(actions[:, 6].mean(), 2)
        )

        return actions