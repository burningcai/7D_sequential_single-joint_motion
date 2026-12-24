"""Recent executed motion, shared by training and deployment."""
import numpy as np

WINDOW = 4
WIDTH = 10
HISTORY_DIM = WINDOW * WIDTH
PROGRESS_M = .005
SMALL_DEG = 6.
REPEAT_COST = .25
IDLE_COST = .10


class MotionHistory:
    """Newest command first. Empty slots have no active joint."""
    def __init__(self):
        self.rows = np.zeros((WINDOW, WIDTH), np.float32)

    def reset(self):
        self.rows.fill(0)

    def record(self, joint, degrees, progress):
        self.rows[1:] = self.rows[:-1]
        row = self.rows[0]
        row.fill(0)
        row[joint - 1] = 1.
        row[7:] = degrees / 30., progress / .05, float(abs(progress) < PROGRESS_M)
        # Permit a productive run on one joint and large detours around obstacles.
        recent = self.rows[:3]
        if (recent[:, joint - 1].all() and np.max(np.abs(recent[:, 7])) <= SMALL_DEG / 30.
                and recent[:, 8].sum() < PROGRESS_M / .05):
            return REPEAT_COST
        if self.rows[:, 9].all() and np.max(np.abs(self.rows[:, 7])) <= SMALL_DEG / 30.:
            return IDLE_COST
        return 0.
