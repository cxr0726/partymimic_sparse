"""Worker-local Sparse5 scene and controllers shared by offline collectors."""

from pathlib import Path

from .controller import Sparse5Controller


class Sparse5CollectionRuntime:
    """Keep one compiled scene per worker. No rollout state crosses layouts.

    The task supplies the immutable scene key and a factory for a fresh layout.
    The caller must reset its robot after prepare_scene, then capture a fresh
    initial state. Search may use a GPU client, certification always uses ONNX.
    """

    def __init__(self, predictor=None):
        self.predictor = predictor
        self._key = self._scene = self._cpu = self._gpu = None

    def prepare_scene(self, factory, anchors, onnx, *, scene_key=None, use_cpu=False):
        key = (factory if scene_key is None else scene_key, Path(onnx).resolve())
        if self._key != key:
            self._scene = factory(anchors)
            self._key = key
            self._cpu = self._gpu = None
        else:
            self._scene.set_layout(anchors)
        if use_cpu or self.predictor is None:
            controller = self.cpu_controller(onnx, self._scene)
        else:
            if self._gpu is None:
                self._gpu = Sparse5Controller(onnx, self._scene, predictor=self.predictor)
            controller = self._gpu
        controller.reset()
        return self._scene, controller

    def cpu_controller(self, onnx, scene):
        if (
            self._key is None
            or scene is not self._scene
            or self._key[1] != Path(onnx).resolve()
        ):
            raise ValueError("Certification must use the prepared scene and policy")
        if self._cpu is None:
            self._cpu = Sparse5Controller(onnx, scene)
        return self._cpu
