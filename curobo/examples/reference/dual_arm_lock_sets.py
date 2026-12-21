# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Switch between moving one UR10e and moving both.

Each active joint set needs its own planner and CUDA graphs. Keep both planners
around and update the held arm from the latest full joint state before reuse.
The example uses the previous plan's endpoint in place of a measurement.
"""

import torch

from curobo.config_io import join_path, load_yaml
from curobo.content import get_robot_configs_path
from curobo.kinematics import KinematicsCfg
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import JointState

ROBOT = "dual_ur10e.yml"


def make_planner(locks: dict[str, float]) -> MotionPlanner:
    robot = load_yaml(join_path(get_robot_configs_path(), ROBOT))
    robot["robot_cfg"]["kinematics"]["lock_joints"] = locks
    return MotionPlanner(MotionPlannerCfg.create(robot=robot, use_cuda_graph=True))


def main() -> None:
    """Move one arm, move both, then hold the second arm at its new position."""
    robot = load_yaml(join_path(get_robot_configs_path(), ROBOT))
    cspace = robot["robot_cfg"]["kinematics"]["cspace"]
    names = cspace["joint_names"]
    position = torch.tensor([cspace["default_joint_position"]], device="cuda")
    # The YAML lists six joints per arm. Planner order can differ from YAML order.
    single = make_planner(dict(zip(names[6:], position[0, 6:].tolist())))
    both = make_planner({})

    for planner in (single, both, single):
        state = JointState.from_position(position.clone(), joint_names=names)
        if planner is single:
            locks = dict(zip(names[6:], position[0, 6:].tolist()))
            cfg = KinematicsCfg.from_robot_yaml_file(ROBOT, lock_joints=locks)
            planner.kinematics.update_kinematics_config(cfg.kinematics_config)
            planner.reset_seed()

        start = planner.kinematics.get_active_js(state)
        goal = start.clone()
        goal.position[0, planner.joint_names.index(names[0])] += 0.08
        if planner is both:
            goal.position[0, planner.joint_names.index(names[6])] += 0.06

        result = planner.plan_cspace(goal, start, max_attempts=2)
        if result is None or not result.success.all():
            raise RuntimeError("Dual-arm planning failed")

        # Interpolated plans already include the locked joints.
        plan = result.get_interpolated_plan().reorder(names)
        samples = plan.position.reshape(-1, len(names))
        if planner is single:
            torch.testing.assert_close(samples[:, 6:], position[:, 6:].expand_as(samples[:, 6:]))
        position = samples[-1:].clone()
        print(f"{len(planner.joint_names)} active joints, shoulder angles {position[0, [0, 6]].tolist()}")


if __name__ == "__main__":
    main()
