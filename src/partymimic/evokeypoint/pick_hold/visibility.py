"""Pixel visibility of a pick target in the pre-action VLA observation."""

from copy import copy
from operator import index

import mujoco as mj
import numpy as np

# Match l9.vla_export without importing the exporter and its training dependencies.
_WIDTH, _HEIGHT = 640, 360
_GEOM = int(mj.mjtObj.mjOBJ_GEOM)


def _shift_view(view, axis, shift):
    for camera in view.camera:
        delta = shift * (camera.frustum_top - camera.frustum_bottom) / _HEIGHT
        if axis == 1:
            camera.frustum_center += delta
        else:
            camera.frustum_top -= delta
            camera.frustum_bottom -= delta


def _clipped(renderer, mask):
    """Check the adjacent off-screen pixel strip if the silhouette touches an edge."""
    # A silhouette occupying the last pixel may still fit entirely on screen.
    # Shift the private GL frustum one pixel, preserving the focal length.
    for side, shift in ((0, -1), (-1, 1)):
        for axis in (0, 1):
            if not mask.take(side, axis=axis).any():
                continue
            _shift_view(renderer.scene, axis, shift)
            outside = renderer.render().take(side, axis=axis)
            _shift_view(renderer.scene, axis, -shift)
            if (outside[:, 1] == _GEOM).any():
                return True
    return False


def measure_visibility(
    scene, asset: str, qpos: np.ndarray, frames: list[int]
) -> list[dict]:
    """Measure occlusion separately from cropping in the 640x360 ego camera.

    The denominator is the target alone *inside* this frame. A fully off-screen
    target has zero solo pixels, zero visible fraction and clipped=True. A fully
    occluded in-frame target still has a nonzero denominator.
    """
    model = scene.model
    qpos = np.asarray(qpos)
    if qpos.ndim != 2 or qpos.shape[1] != model.nq:
        raise ValueError(f"Expected pre-action qpos of shape (T, {model.nq})")
    frames = [index(f) for f in frames]
    if any(f < 0 or f >= len(qpos) for f in frames):
        raise IndexError("Visibility frame outside the pre-action trajectory")
    if not frames:
        return []

    target = model.body(asset).id
    geom_ids = np.flatnonzero(model.geom_bodyid == target)
    if not geom_ids.size:
        raise ValueError(f"Body {asset!r} has no geoms")
    # Multisampling averages adjacent color-coded IDs into unrelated geom IDs.
    # Disable it only for the private label pass, keeping training RGB intact.
    if model.vis.quality.offsamples:
        model = copy(model)
        model.vis.quality.offsamples = 0
    data = mj.MjData(model)
    rows = {}
    with mj.Renderer(model, height=_HEIGHT, width=_WIDTH) as renderer:
        renderer.enable_segmentation_rendering()
        for frame in dict.fromkeys(frames):
            data.qpos[:] = qpos[frame]
            mj.mj_fwdPosition(model, data)
            renderer.update_scene(data, camera="ego")

            full = renderer.render()
            target_pixels = (full[..., 1] == _GEOM) & np.isin(full[..., 0], geom_ids)

            # segid=-1 excludes a geom from the segmentation pass, including
            # its depth. update_scene rebuilds these private geoms next frame.
            view = renderer.scene
            for geom in view.geoms[: view.ngeom]:
                if geom.objtype != _GEOM or model.geom_bodyid[geom.objid] != target:
                    geom.segid = -1
            mask = renderer.render()[..., 1] == _GEOM
            visible = int(np.count_nonzero(target_pixels & mask))
            solo = int(np.count_nonzero(mask))
            rows[frame] = {
                "frame": frame,
                "visible_pixels": visible,
                "solo_pixels": solo,
                "visible_fraction": visible / solo if solo else 0.0,
                "clipped": not solo or _clipped(renderer, mask),
            }
    return [rows[f].copy() for f in frames]
