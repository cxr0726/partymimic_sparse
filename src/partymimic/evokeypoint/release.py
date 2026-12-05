"""Fork a held-carton rollout to verify release over the bin and stop after settling."""

import numpy as np


def verified_release(
    scene,
    controller,
    initial_state,
    rows,
    actions,
    windows,
    hand,
    grasp,
    recorded,
    target,
    bin_xy,
    observe,
    measure,
    tolerance,
):
    """Return a shortened, physically executed trajectory, or keep the recorded release.

    Each probe uses the same planned body references for its short settling interval.
    The controller receives the new post-release observations. A failed probe restores
    both the MuJoCo integration state and the controller's history before continuing.
    """
    milk = np.array([r["milk"][:3] for r in rows])
    contact = np.array([r["task_contact"] for r in rows])
    wrist = np.array([r["actual"][3, :3] for r in rows])
    had_lift = np.maximum.accumulate(
        (milk[:, 2] > milk[0, 2] + 0.045)
        & (contact[:, 1] > 0.05)
        & (contact[:, 2] < 0.05)
        & (np.arange(len(rows)) >= grasp)
    )
    aligned = np.max(np.abs(milk[:, :2] - bin_xy), axis=1) <= 0.12
    eligible = had_lift & aligned & (contact[:, 1] > 0.05)
    eligible &= np.linalg.norm(wrist - target[: len(rows), 3, :3], axis=1) <= tolerance
    candidates = np.flatnonzero(eligible & (np.arange(len(rows)) < recorded))
    attempts = []
    if (
        not len(candidates)
        or np.linalg.norm(wrist[grasp] - target[grasp, 3, :3]) > tolerance
    ):
        return None, attempts

    end_state, end_history = scene.snapshot(), controller.snapshot()
    scene.restore(initial_state)
    controller.reset()
    cursor = 0
    last_probe = -5
    for f in candidates:
        if f - last_probe < 5:
            continue
        f = int(f)
        for i in range(cursor, f):
            controller.act(windows[i])  # advance the saved observation/action history
            scene.step(actions[i], hand[i])
        cursor = last_probe = f
        state, history = scene.snapshot(), controller.snapshot()
        branch_rows, branch_actions = [], []
        # One second covers free fall, impact and a ten-tick stable-contact test.
        for i in range(f, min(f + 50, len(actions))):
            branch_rows.append(observe(scene))
            action = controller.act(windows[i])
            branch_actions.append(action)
            scene.step(action, [hand[i, 0], 0.0])
        branch_rows.append(observe(scene))
        trial = rows[:f] + branch_rows
        audit, _ = measure(trial, target, grasp, f, bin_xy)
        attempts.append(
            {
                "frame": f,
                "passed": audit["passed"],
                "failed_checks": [key for key, ok in audit["checks"].items() if not ok],
            }
        )
        if audit["passed"]:
            return (f, trial, actions[:f] + branch_actions), attempts
        scene.restore(state)
        controller.restore(history)
    scene.restore(end_state)
    controller.restore(end_history)
    return None, attempts
