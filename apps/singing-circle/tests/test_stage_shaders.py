"""M5.6 headless GPU gate: compile every WGSL module and dispatch compute.

The whole module skips cleanly when the optional ``[stage]`` extra
(``wgpu``/``rendercanvas``/``glfw``) or a Vulkan adapter is absent, so
``make check`` stays green on a headless CI box.
"""

from __future__ import annotations

import math
import unittest

try:  # optional [stage] extra
    import glfw  # noqa: F401
    import rendercanvas  # noqa: F401
    import wgpu  # noqa: F401

    from singing_circle.stage import renderer

    _HAS_WGPU = True
except Exception:  # pragma: no cover - optional extra not installed
    renderer = None
    _HAS_WGPU = False


@unittest.skipUnless(_HAS_WGPU, "wgpu/rendercanvas/glfw ([stage] extra) not installed")
class TestPortedStageShadersPy(unittest.TestCase):
    def _device(self):
        try:
            return renderer.create_device(force_fallback=True)
        except Exception as exc:  # noqa: BLE001 - environment probe
            self.skipTest(f"no wgpu adapter: {exc}")

    def test_shaders_compile_and_pipelines_build(self) -> None:
        device = self._device()
        modules = renderer.compile_shaders(device)
        self.assertEqual(
            set(modules), {"kene_sim", "fractal", "ritual_overlay", "bloom_tonemap"}
        )
        pipelines = renderer.build_pipelines(device, "rgba16float")
        for name in ("kene", "spore", "fractal", "overlay", "composite"):
            self.assertIn(name, pipelines)

    def test_kene_and_spore_dispatch_reads_finite_values(self) -> None:
        device = self._device()
        sim = renderer.KeneSim(device, size=64, spores=256)
        sim.seed()
        sim.step(uniforms=renderer.blank_uniforms(), score=renderer.blank_score(), beat=1)
        kene = sim.read_kene()
        spores = sim.read_spores()
        self.assertEqual(len(kene), 64 * 64 * 4)
        self.assertEqual(len(spores), 256 * 4)
        self.assertTrue(all(math.isfinite(value) for value in kene))
        self.assertTrue(all(math.isfinite(value) for value in spores))
        self.assertTrue(any(value != 0.0 for value in kene))


if __name__ == "__main__":
    unittest.main()
