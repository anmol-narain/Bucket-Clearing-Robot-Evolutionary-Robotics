"""Play one arena episode with the saved ANN controller."""

from pathlib import Path

import numpy as np
import yaml

from ann import ANN
from test_arena import BucketArena, PygameRenderer, RobotSensors


def main():
    root = Path(__file__).resolve().parent
    with (root / "config.yaml").open() as config_file:
        config = yaml.safe_load(config_file)

    controller = ANN(max_wheel_speed=config["robot"]["v_max"])
    controller.weights = np.load(root / "bestmodels/best_ann_model_best_20.npy")

    arena = BucketArena(config, seed=None, robot_pose=None)
    sensors = RobotSensors(arena)
    renderer = PygameRenderer(arena, sensors)

    try:
        while True:
            obs = sensors.read()
            left, right = controller.forward(obs)
            done = arena.step(v_left=left, v_right=right)
            if not renderer.render(obs) or done:
                break
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
