"""Opt-in object pilot. XY guidance during pick only. Preserve original RPent on disk."""

import sys
import numpy as np

from cases import target, visual
from aligned import Aligned
from assist import anchors, plausible
from robots.libero.toolkit import LiberoToolkit
from robots.libero.prompts import evaluate
from rpent.cli.main import main
from rpent.tools import ToolResult


PICK = dict(
    prompt='pick up the ' + target,
    max_chunks=24,
    gripper_open_thresh=.010,
    lift_thresh=.035,
    descent_thresh=.065
)

# We Keep the original RPent functions so we can still use them when needed.
original_execute = LiberoToolkit._execute_primitive
original_state = LiberoToolkit.get_env_state


def native_pick(self, handler, reason, **kwargs):
    print("NATIVE_FALLBACK", reason, flush=True)

    out = original_execute(self, handler, **kwargs)

    if not out.is_error:
        data = out.data
        data["assistance"] = "native SmolVLA fallback"
        data["fallback_reason"] = reason
        data["original_lift_check"] = data.get("success", False)

        gap = float(self.primitives._last_obs_gripper)
        lift = float(data.get("peak_lift_m", 0) or 0)

        # We check both the lift height and finger gap before considering a possible hold.
        possible_hold = (
            not data.get("truncated", False)
            and lift >= kwargs.get("lift_thresh", .035)
            and plausible(gap)
        )

        data["possible_hold"] = bool(possible_hold)

        data["grasp_verification"] = (
            "Possible hold after lift. Verify visually."
            if possible_hold else "Hold not verified."
        )

        data["success"] = bool(
            data["original_lift_check"] and plausible(gap)
        )

    return out


def execute(self, handler, **kwargs):
    # Only the picking operation needs the additional visual guidance.
    if handler.name != 'pi0_pick':
        return original_execute(self, handler, **kwargs)

    robot = self.primitives
    language = robot.env.get_task_language()

    if target not in language.lower():
        raise RuntimeError('Task mismatch ' + language)

    print('INSTRUCTION', language)

    boxes = []

    # Here we use SAM3 to locate both the target object and the basket.
    for text in (visual, 'the woven basket with white liner'):
        item = robot.segment(
            prompt=text,
            step=-1,
            state=self._state
        ).data

        print('DETECTION', text, item.get('score'), item.get('box'))

        if (
            not item.get('found')
            or (item.get('score') or 0) < .5
            or item.get('image_artifact') != 'agentview_high.png'
        ):
            return native_pick(
                self, handler, 'SAM3 localization rejected', **kwargs
            )

        boxes.append(item['box'])

    # This is for when the depth information is unreliable, use SmolVLA without the XY correction.
    try:
        cap, drop = anchors(
            self._state.load(
                'agentview_world_high.npz',
                step=item['step']
            ),
            *boxes
        )

    except ValueError as exc:
        return native_pick(self, handler, str(exc), **kwargs)

    client = robot.model
    robot.model = Aligned(client, cap)

    # Temporarily use the aligned model during picking and restore it afterward.
    try:
        out = original_execute(self, handler, **kwargs)
    finally:
        robot.model = client

    if out.is_error:
        return out

    data = out.data
    data['assistance'] = 'SAM3 RGB-D XY servo; SmolVLA vertical, rotation and gripper'
    data['cap_xyz'] = cap.tolist()
    data['basket_xy'] = drop.tolist()
    data['original_lift_check'] = data.get('success', False)

    gap = float(robot._last_obs_gripper)
    lift = float(data.get('peak_lift_m', 0) or 0)

    possible_hold = (
        not data.get('truncated', False)
        and lift >= kwargs.get('lift_thresh', .035)
        and plausible(gap)
    )

    data['possible_hold'] = bool(possible_hold)

    data['grasp_verification'] = (
        'Possible hold after lift. Verify visually.'
        if possible_hold else 'Hold not verified.'
    )

    data['success'] = bool(
        robot.env.terminated or (
            data['original_lift_check'] and plausible(gap)
        )
    )

    # If the pick succeeds, suggest intermediate positions toward the basket.
    # These moves keep the gripper closed until the release step.
    if data['success'] and not robot.env.terminated:
        start = robot._last_obs_eef_pos[:2]

        targets = [
            [*xy, cap[2] + .145]
            for xy in np.linspace(start, drop, 4)
        ] + [[*drop, cap[2] + .055]]

        data['carry_steps'] = [
            dict(
                action='move_to',
                xyz=list(map(float, p)),
                gripper=1,
                max_steps=80,
                step_clip=.018,
                tol=.005
            )
            for p in targets
        ]

        data['carry_steps'].append(
            dict(action='release', max_steps=25)
        )

    return out


def observation(self, *, command, result, elapsed_s):
    out = original_state(
        self,
        command=command,
        result=result,
        elapsed_s=elapsed_s
    )

    gap = float(self.primitives._last_obs_gripper)

    # Give the planner the finger gap in mm so it can check the grasp.
    out.data['finger_gap_mm'] = round(1000 * gap, 2)

    if not self.primitives.env.terminated:
        out.data['grasp_feedback'] = (
            'Possible hold. Confirm after lift.'
            if plausible(gap)
            else 'No credible hold. Do not carry.'
        )

    return out


def install():
    # This changes the toolkit functions at runtime without editing RPent itself.
    LiberoToolkit._execute_primitive = execute
    LiberoToolkit.get_env_state = observation

    evaluate.ACTION = """Assisted object pilot. Start with pi0_pick using these arguments: """ + str(PICK) + """.
This is SmolVLA with SAM3 XY guidance. If pick success or possible_hold is true, inspect the current images to verify that the correct object is held. Treat returned carry_steps as suggestions rather than mandatory commands. Refresh basket localization before transport and placement. Keep gripper +1 on every carry move. Stop the carry if the gap collapses. Only simulator termination confirms task success. If localization fails, the pick tool may use native SmolVLA without XY assistance. If a native pick reports a possible hold but no carry_steps, inspect the object after lifting and use the available movement tools only if the hold is credible. If possible_hold is true, visually verify whether the
correct object is held before attempting another grasp.
A failed descent check alone does not mean the grasp failed.
If the object is held, maintain gripper +1 during transport.
Re-localize the basket using current RGB-D observations.
Move above the basket center before descending vertically.
Release near the basket opening while avoiding rim collisions.
Use current basket geometry rather than the original object height.
Do not repeat an identical failed grasp without changing the
approach, position, or viewing angle.
If repeated grasp attempts fail, inspect the latest observations
and select a different approach.
A plausible finger gap alone does not prove that the object is held.
After release, check simulator success.
If the pick fails and no object is held, change the approach
before retrying. Stop immediately if the simulator is
terminated or truncated."""


if __name__ == '__main__':
    install()
    sys.exit(main())