"""The 4-pass native Mesa RADV Vulkan stage (wgpu 0.33 + rendercanvas 3.x).

Pass 1 (compute) advances the kené reaction-diffusion and the spores, pass 2
raymarches the HDR KIFS walls, pass 3 adds the ritual overlay, and pass 4 runs
half-res Kawase bloom plus ACES onto the swapchain. Shader resources load only
through ``singing_circle.stage.shaders``.
"""

from __future__ import annotations

import struct
import time
from typing import Any

# Optional [stage] extra: wgpu 0.33 + rendercanvas 3.x.  Imported lazily so the
# package, the shader-resource loader, the UBO packers and the --demo path all
# work on a headless box (make check) without the native GPU stack installed.
try:
    import wgpu
    from rendercanvas.auto import RenderCanvas, loop
except ImportError:  # pragma: no cover - optional extra not installed
    wgpu = None  # type: ignore[assignment]
    RenderCanvas = None  # type: ignore[assignment]
    loop = None  # type: ignore[assignment]

from .audio_fft import AudioFFT
from .shaders import load_all
from .uniforms import ANCESTOR_SIZE, STAGE_UNIFORM_BYTES, StagePacker

HDR_FORMAT = "rgba16float" if wgpu is None else wgpu.TextureFormat.rgba16float
SIM_SIZE = 1024
DEFAULT_SPORES = 262_144
BEAT_SECONDS = 0.5


def _require_wgpu() -> None:
    if wgpu is None:
        raise RuntimeError(
            "stage rendering requires the optional [stage] extra "
            "(wgpu>=0.33,<0.34 + rendercanvas)"
        )


def create_device(*, force_fallback: bool = False) -> Any:
    """Select the discrete GPU (Vega 64) and return a ready device."""
    _require_wgpu()
    adapter = wgpu.gpu.request_adapter_sync(
        power_preference="high-performance",
        force_fallback_adapter=force_fallback,
    )
    if adapter is None and not force_fallback:
        adapter = wgpu.gpu.request_adapter_sync(
            power_preference="low-power", force_fallback_adapter=True
        )
    if adapter is None:
        raise RuntimeError("no Vulkan adapter (install mesa-vulkan-drivers)")
    return adapter.request_device_sync()


def compile_shaders(device: Any) -> dict[str, Any]:
    return {
        name: device.create_shader_module(code=source)
        for name, source in load_all().items()
    }


def blank_uniforms() -> bytes:
    return bytes(STAGE_UNIFORM_BYTES)


def blank_score() -> bytes:
    return bytes(896)


def _texture_entry(binding: int, stage: Any) -> Any:
    return wgpu.BindGroupLayoutEntry(
        binding=binding,
        visibility=stage,
        texture=wgpu.TextureBindingLayout(sample_type="float", view_dimension="2d"),
    )


def _storage_entry(binding: int, stage: Any, read_only: bool = True) -> Any:
    return wgpu.BindGroupLayoutEntry(
        binding=binding,
        visibility=stage,
        buffer=wgpu.BufferBindingLayout(
            type="read-only-storage" if read_only else "storage"
        ),
    )


def _uniform_entry(binding: int, stage: Any) -> Any:
    return wgpu.BindGroupLayoutEntry(
        binding=binding,
        visibility=stage,
        buffer=wgpu.BufferBindingLayout(
            type="uniform", min_binding_size=STAGE_UNIFORM_BYTES
        ),
    )


def _layout(device: Any, entries: list[Any]) -> Any:
    return device.create_bind_group_layout(entries=entries)


def build_pipelines(device: Any, target_format: str) -> dict[str, Any]:
    """Build every compute/render pipeline and return them by pass name."""
    modules = compile_shaders(device)
    compute = wgpu.ShaderStage.COMPUTE
    fragment = wgpu.ShaderStage.FRAGMENT
    both = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT

    kene_layout = _layout(
        device,
        [
            _uniform_entry(0, compute),
            _storage_entry(1, compute),
            _texture_entry(2, compute),
            wgpu.BindGroupLayoutEntry(
                binding=3,
                visibility=compute,
                storage_texture=wgpu.StorageTextureBindingLayout(
                    access="write-only", format=HDR_FORMAT, view_dimension="2d"
                ),
            ),
        ],
    )
    spore_layout0 = _layout(
        device,
        [
            _uniform_entry(0, compute),
            _storage_entry(1, compute),
            # `spore_step` samples `kene_in` (textureDimensions + sample_cell).
            _texture_entry(2, compute),
        ],
    )
    spore_layout1 = _layout(
        device,
        [
            _storage_entry(0, compute),
            _storage_entry(1, compute),
            _storage_entry(2, compute, read_only=False),
        ],
    )
    fractal_layout = _layout(
        device,
        [
            _uniform_entry(0, fragment),
            _texture_entry(1, fragment),
            _storage_entry(2, fragment),
            _storage_entry(3, fragment),
            _texture_entry(4, fragment),
            wgpu.BindGroupLayoutEntry(
                binding=5,
                visibility=fragment,
                sampler=wgpu.SamplerBindingLayout(type="filtering"),
            ),
        ],
    )
    overlay_layout = _layout(
        device,
        [
            _uniform_entry(0, both),
            _storage_entry(1, both),
            _storage_entry(2, both),
            _storage_entry(3, both),
        ],
    )
    bloom_layout = _layout(
        device,
        [
            _uniform_entry(0, fragment),
            _texture_entry(1, fragment),
            _texture_entry(2, fragment),
            _texture_entry(3, fragment),
            wgpu.BindGroupLayoutEntry(
                binding=4,
                visibility=fragment,
                sampler=wgpu.SamplerBindingLayout(type="filtering"),
            ),
        ],
    )

    def pipeline_layout(*groups: Any) -> Any:
        return device.create_pipeline_layout(bind_group_layouts=list(groups))

    def compute_pipeline(layout: Any, entry: str) -> Any:
        return device.create_compute_pipeline(
            layout=layout,
            compute=wgpu.ProgrammableStage(
                module=modules["kene_sim"], entry_point=entry
            ),
        )

    def render_pipeline(
        layout: Any,
        module: str,
        vs: str,
        fs: str,
        fmt: str,
        blend: bool = False,
        constants: dict[str, float] | None = None,
    ) -> Any:
        target: dict[str, Any] = {"format": fmt}
        if blend:
            target["blend"] = {
                "color": {
                    "operation": "add",
                    "src_factor": "src-alpha",
                    "dst_factor": "one",
                },
                "alpha": {
                    "operation": "add",
                    "src_factor": "one",
                    "dst_factor": "one",
                },
            }
        return device.create_render_pipeline(
            layout=layout,
            vertex=wgpu.VertexState(module=modules[module], entry_point=vs),
            fragment=wgpu.FragmentState(
                module=modules[module],
                entry_point=fs,
                targets=[target],
                constants=constants or {},
            ),
            primitive={"topology": "triangle-list"},
        )

    kene_pl = pipeline_layout(kene_layout)
    spore_pl = pipeline_layout(spore_layout0, spore_layout1)
    fractal_pl = pipeline_layout(fractal_layout)
    overlay_pl = pipeline_layout(overlay_layout)
    bloom_pl = pipeline_layout(bloom_layout)
    return {
        "kene": compute_pipeline(kene_pl, "kene_step"),
        "spore": compute_pipeline(spore_pl, "spore_step"),
        "kene_layout": kene_layout,
        "spore_layout0": spore_layout0,
        "spore_layout1": spore_layout1,
        "fractal_layout": fractal_layout,
        "overlay_layout": overlay_layout,
        "bloom_layout": bloom_layout,
        "fractal": render_pipeline(
            fractal_pl, "fractal", "vs_main", "fs_main", HDR_FORMAT
        ),
        "spore_draw": render_pipeline(
            overlay_pl, "ritual_overlay", "spore_vs", "spore_fs", HDR_FORMAT, True
        ),
        "overlay": render_pipeline(
            overlay_pl, "ritual_overlay", "full_vs", "full_fs", HDR_FORMAT, True
        ),
        "bright": render_pipeline(
            bloom_pl, "bloom_tonemap", "vs_main", "bright_fs", HDR_FORMAT
        ),
        "blur": render_pipeline(
            bloom_pl, "bloom_tonemap", "vs_main", "blur_fs", HDR_FORMAT
        ),
        "composite": render_pipeline(
            bloom_pl,
            "bloom_tonemap",
            "vs_main",
            "composite_fs",
            target_format,
            constants={"SRGB": 1.0 if target_format.endswith("-srgb") else 0.0},
        ),
    }

class KeneSim:
    """Ping-pong kené textures plus a spore storage buffer and headless readback."""

    def __init__(
        self,
        device: Any,
        size: int = SIM_SIZE,
        spores: int = DEFAULT_SPORES,
        target_format: str = HDR_FORMAT,
    ) -> None:
        self.device = device
        self.size = ((max(8, int(size)) + 31) // 32) * 32
        self.spores = max(1, int(spores))
        self.pipelines = build_pipelines(device, target_format)
        texture_usage = (
            wgpu.TextureUsage.TEXTURE_BINDING
            | wgpu.TextureUsage.STORAGE_BINDING
            | wgpu.TextureUsage.COPY_SRC
            | wgpu.TextureUsage.COPY_DST
        )
        self.textures = [
            device.create_texture(
                size=(self.size, self.size, 1), format=HDR_FORMAT, usage=texture_usage
            )
            for _ in range(2)
        ]
        self.views = [texture.create_view() for texture in self.textures]
        buffer_usage = (
            wgpu.BufferUsage.STORAGE
            | wgpu.BufferUsage.UNIFORM
            | wgpu.BufferUsage.COPY_SRC
            | wgpu.BufferUsage.COPY_DST
        )
        self.uniform_buf = device.create_buffer(size=STAGE_UNIFORM_BYTES, usage=buffer_usage)
        self.score_buf = device.create_buffer(size=896, usage=buffer_usage)
        self.trust_buf = device.create_buffer(size=196, usage=buffer_usage)
        self.spore_bufs = [
            device.create_buffer(size=self.spores * 16, usage=buffer_usage) for _ in range(2)
        ]
        # Readback staging: `queue.read_buffer` copies from these buffers into
        # its own mapped staging, so they need COPY_SRC (not MAP_READ).
        map_usage = wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        self.spore_staging = device.create_buffer(size=self.spores * 16, usage=map_usage)
        self.kene_stride = ((self.size * 8 + 255) // 256) * 256
        self.kene_staging = device.create_buffer(
            size=self.kene_stride * self.size, usage=map_usage
        )
        self.sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
        self.index = 0
        self.spore_index = 0

    def seed(self) -> None:
        """R=1.0 everywhere with a G=0.5 centre ring, plus a zero spore buffer."""
        row = self.size * 8
        data = bytearray(row * self.size)
        centre = self.size // 2
        radius = max(1, self.size // 8)
        for y in range(self.size):
            for x in range(self.size):
                offset = y * row + x * 8
                inside = (x - centre) ** 2 + (y - centre) ** 2 <= radius * radius
                struct.pack_into(
                    "<4e", data, offset, 1.0, 0.5 if inside else 0.0, 0.0, 1.0
                )
        self.device.queue.write_texture(
            {"texture": self.textures[0]},
            bytes(data),
            {"bytes_per_row": row, "rows_per_image": self.size},
            (self.size, self.size, 1),
        )
        self.device.queue.write_buffer(self.trust_buf, 0, struct.pack("<49f", *([0.5] * 49)))
        self.index = 0
        self.spore_index = 0

    def step(
        self,
        uniforms: bytes,
        score: bytes,
        beat: int = 0,
        trust: bytes | None = None,
    ) -> None:
        """Advance one kené step and one spore step and swap the ping-pong."""
        source = self.index
        target = 1 - source
        self.device.queue.write_buffer(
            self.uniform_buf, 0, uniforms[:STAGE_UNIFORM_BYTES]
        )
        self.device.queue.write_buffer(self.score_buf, 0, score[:896])
        if trust is not None:
            self.device.queue.write_buffer(self.trust_buf, 0, trust[:196])
        kene_bind = self.device.create_bind_group(
            layout=self.pipelines["kene_layout"],
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.uniform_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.score_buf),
                wgpu.BindGroupEntry(binding=2, resource=self.views[source]),
                wgpu.BindGroupEntry(binding=3, resource=self.views[target]),
            ],
        )
        spore_in = self.spore_index
        spore_out = 1 - spore_in
        spore_zero = self.device.create_bind_group(
            layout=self.pipelines["spore_layout0"],
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.uniform_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.score_buf),
                wgpu.BindGroupEntry(binding=2, resource=self.views[target]),
            ],
        )
        spore_one = self.device.create_bind_group(
            layout=self.pipelines["spore_layout1"],
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.trust_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.spore_bufs[spore_in]),
                wgpu.BindGroupEntry(binding=2, resource=self.spore_bufs[spore_out]),
            ],
        )
        encoder = self.device.create_command_encoder()
        kene_pass = encoder.begin_compute_pass()
        kene_pass.set_pipeline(self.pipelines["kene"])
        kene_pass.set_bind_group(0, kene_bind)
        groups = max(1, (self.size + 7) // 8)
        kene_pass.dispatch_workgroups(groups, groups, 1)
        kene_pass.end()
        spore_pass = encoder.begin_compute_pass()
        spore_pass.set_pipeline(self.pipelines["spore"])
        spore_pass.set_bind_group(0, spore_zero)
        spore_pass.set_bind_group(1, spore_one)
        spore_pass.dispatch_workgroups(max(1, (self.spores + 63) // 64), 1, 1)
        spore_pass.end()
        self.device.queue.submit([encoder.finish()])
        self.index = target
        self.spore_index = spore_out

    def read_kene(self) -> list[float]:
        encoder = self.device.create_command_encoder()
        encoder.copy_texture_to_buffer(
            {"texture": self.textures[self.index]},
            {
                "buffer": self.kene_staging,
                "bytes_per_row": self.kene_stride,
                "rows_per_image": self.size,
            },
            (self.size, self.size, 1),
        )
        self.device.queue.submit([encoder.finish()])
        raw = bytes(self.device.queue.read_buffer(self.kene_staging))
        values: list[float] = []
        row_bytes = self.size * 8
        for row in range(self.size):
            start = row * self.kene_stride
            values.extend(
                struct.unpack(f"<{self.size * 4}e", raw[start : start + row_bytes])
            )
        return values

    def read_spores(self) -> list[float]:
        encoder = self.device.create_command_encoder()
        encoder.copy_buffer_to_buffer(
            self.spore_bufs[self.spore_index],
            0,
            self.spore_staging,
            0,
            self.spores * 16,
        )
        self.device.queue.submit([encoder.finish()])
        raw = bytes(self.device.queue.read_buffer(self.spore_staging))
        return list(struct.unpack(f"<{self.spores * 4}f", raw))


class StageRenderer:
    """The live rendercanvas loop: pack, simulate, raymarch, overlay, bloom."""

    def __init__(
        self,
        device: Any,
        context: Any,
        source: Any,
        *,
        spores: int,
        scale: float,
        target_format: str,
    ) -> None:
        self.device = device
        self.context = context
        self.source = source
        self.scale = max(0.25, min(1.0, float(scale)))
        self.packer = StagePacker()
        self.sim = KeneSim(device, SIM_SIZE, spores, target_format=target_format)
        self.sim.seed()
        self.audio = AudioFFT()
        self.audio.start()
        self.pipelines = self.sim.pipelines
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        self.uniform_buf = device.create_buffer(size=STAGE_UNIFORM_BYTES, usage=usage)
        self.score_buf = device.create_buffer(size=896, usage=usage)
        self.trust_buf = device.create_buffer(size=196, usage=usage)
        self.seats_buf = device.create_buffer(size=128, usage=usage)
        self.ancestor_tex = device.create_texture(
            size=(ANCESTOR_SIZE, ANCESTOR_SIZE, 1),
            format=wgpu.TextureFormat.r8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.ancestor_view = self.ancestor_tex.create_view()
        self.sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
        self.hdr: Any = None
        self.bloom_a: Any = None
        self.bloom_b: Any = None
        self.hdr_view: Any = None
        self.bloom_a_view: Any = None
        self.bloom_b_view: Any = None
        self.size = (0, 0)
        self.started = time.monotonic()
        self.last = self.started
        self.elapsed = 0.0

    def _resize(self, width: int, height: int) -> None:
        if self.size == (width, height):
            return
        self.size = (width, height)
        usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING
        self.hdr = self.device.create_texture(
            size=(width, height, 1), format=HDR_FORMAT, usage=usage
        )
        self.hdr_view = self.hdr.create_view()
        half_w, half_h = max(1, width // 2), max(1, height // 2)
        self.bloom_a = self.device.create_texture(
            size=(half_w, half_h, 1), format=HDR_FORMAT, usage=usage
        )
        self.bloom_b = self.device.create_texture(
            size=(half_w, half_h, 1), format=HDR_FORMAT, usage=usage
        )
        self.bloom_a_view = self.bloom_a.create_view()
        self.bloom_b_view = self.bloom_b.create_view()

    def draw(self) -> None:
        now = time.monotonic()
        dt = min(0.05, max(0.0, now - self.last))
        self.last = now
        self.elapsed = now - self.started
        physical = tuple(self.context.physical_size)
        surface_w = max(64, int(physical[0]))
        surface_h = max(64, int(physical[1]))
        width = max(64, int(surface_w * self.scale))
        height = max(64, int(surface_h * self.scale))
        self._resize(width, height)
        view = self.source.snapshot()
        beat_phase = float(view.beat % 16) + (self.elapsed % BEAT_SECONDS) / BEAT_SECONDS
        fft = self.audio.levels(beat_phase, self.elapsed)
        demo_now = self.elapsed if getattr(self.source, "demo", False) else None
        packed = self.packer.pack(
            view,
            fft,
            time_s=self.elapsed,
            dt=dt,
            width=float(surface_w),
            height=float(surface_h),
            render_scale=self.scale,
            zoom_phase=(self.elapsed * 0.03) % 1.0,
            beat_phase=beat_phase,
            now=demo_now,
        )
        device = self.device
        device.queue.write_buffer(self.uniform_buf, 0, packed.uniforms)
        device.queue.write_buffer(self.score_buf, 0, packed.score_steps)
        device.queue.write_buffer(self.trust_buf, 0, packed.trust_mat)
        device.queue.write_buffer(self.seats_buf, 0, packed.seats_buf)
        device.queue.write_texture(
            {"texture": self.ancestor_tex},
            packed.ancestor_tex,
            {"bytes_per_row": 16, "rows_per_image": 16},
            (ANCESTOR_SIZE, ANCESTOR_SIZE, 1),
        )
        self.sim.step(
            packed.uniforms,
            packed.score_steps,
            int(beat_phase),
            trust=packed.trust_mat,
        )
        fractal_bind = device.create_bind_group(
            layout=self.pipelines["fractal_layout"],
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.uniform_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.ancestor_view),
                wgpu.BindGroupEntry(binding=2, resource=self.seats_buf),
                wgpu.BindGroupEntry(binding=3, resource=self.score_buf),
                wgpu.BindGroupEntry(binding=4, resource=self.sim.views[self.sim.index]),
                wgpu.BindGroupEntry(binding=5, resource=self.sampler),
            ],
        )
        overlay_bind = device.create_bind_group(
            layout=self.pipelines["overlay_layout"],
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.uniform_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.seats_buf),
                wgpu.BindGroupEntry(binding=2, resource=self.score_buf),
                wgpu.BindGroupEntry(
                    binding=3, resource=self.sim.spore_bufs[self.sim.spore_index]
                ),
            ],
        )
        layout = self.pipelines["bloom_layout"]
        bright_bind = device.create_bind_group(
            layout=layout,
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.uniform_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.hdr_view),
                wgpu.BindGroupEntry(binding=2, resource=self.hdr_view),
                wgpu.BindGroupEntry(binding=3, resource=self.hdr_view),
                wgpu.BindGroupEntry(binding=4, resource=self.sampler),
            ],
        )
        blur_bind = device.create_bind_group(
            layout=layout,
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.uniform_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.hdr_view),
                wgpu.BindGroupEntry(binding=2, resource=self.bloom_a_view),
                wgpu.BindGroupEntry(binding=3, resource=self.hdr_view),
                wgpu.BindGroupEntry(binding=4, resource=self.sampler),
            ],
        )
        blur2_bind = device.create_bind_group(
            layout=layout,
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.uniform_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.hdr_view),
                wgpu.BindGroupEntry(binding=2, resource=self.bloom_b_view),
                wgpu.BindGroupEntry(binding=3, resource=self.hdr_view),
                wgpu.BindGroupEntry(binding=4, resource=self.sampler),
            ],
        )
        composite_bind = device.create_bind_group(
            layout=layout,
            entries=[
                wgpu.BindGroupEntry(binding=0, resource=self.uniform_buf),
                wgpu.BindGroupEntry(binding=1, resource=self.hdr_view),
                wgpu.BindGroupEntry(binding=2, resource=self.bloom_a_view),
                wgpu.BindGroupEntry(binding=3, resource=self.bloom_b_view),
                wgpu.BindGroupEntry(binding=4, resource=self.sampler),
            ],
        )
        surface = self.context.get_current_texture()
        encoder = device.create_command_encoder()
        fractal = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": self.hdr_view,
                    "clear_value": (0.02, 0.03, 0.05, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )
        fractal.set_pipeline(self.pipelines["fractal"])
        fractal.set_bind_group(0, fractal_bind)
        fractal.draw(3)
        fractal.end()
        overlay = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": self.hdr_view,
                    "load_op": wgpu.LoadOp.load,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )
        overlay.set_pipeline(self.pipelines["spore_draw"])
        overlay.set_bind_group(0, overlay_bind)
        overlay.draw(6, self.sim.spores)
        overlay.set_pipeline(self.pipelines["overlay"])
        overlay.draw(3)
        overlay.end()
        bright = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": self.bloom_a_view,
                    "clear_value": (0.0, 0.0, 0.0, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )
        bright.set_pipeline(self.pipelines["bright"])
        bright.set_bind_group(0, bright_bind)
        bright.draw(3)
        bright.end()
        blur = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": self.bloom_b_view,
                    "clear_value": (0.0, 0.0, 0.0, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )
        blur.set_pipeline(self.pipelines["blur"])
        blur.set_bind_group(0, blur_bind)
        blur.draw(3)
        blur.end()
        blur2 = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": self.bloom_a_view,
                    "clear_value": (0.0, 0.0, 0.0, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )
        blur2.set_pipeline(self.pipelines["blur"])
        blur2.set_bind_group(0, blur2_bind)
        blur2.draw(3)
        blur2.end()
        composite = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": surface.create_view(),
                    "clear_value": (0.0235, 0.0314, 0.0509, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )
        composite.set_pipeline(self.pipelines["composite"])
        composite.set_bind_group(0, composite_bind)
        composite.draw(3)
        composite.end()
        device.queue.submit([encoder.finish()])

    def close(self) -> None:
        self.audio.close()

def _toggle_fullscreen(canvas: Any, enable: bool) -> bool:
    """Best-effort fullscreen (rendercanvas has no public fullscreen API)."""
    try:
        import glfw

        window = getattr(canvas, "_window", None)
        if window is None:
            return False
        if enable:
            monitor = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(monitor)
            glfw.set_window_monitor(
                window,
                monitor,
                0,
                0,
                mode.size.width,
                mode.size.height,
                mode.refresh_rate,
            )
        else:
            glfw.set_window_monitor(window, None, 0, 0, 1280, 720, 0)
        return True
    except Exception:  # noqa: BLE001
        try:
            import glfw

            window = getattr(canvas, "_window", None)
            if window is not None and enable:
                glfw.maximize_window(window)
        except Exception:  # noqa: BLE001,S110
            pass
        return False


def run_stage(args: Any, source: Any) -> int:
    """Create the rendercanvas window and run the 4-pass loop until close."""
    canvas = RenderCanvas(
        size=(1280, 720),
        title="$backend Daykeeper Stage",
        update_mode="continuous",
        vsync=True,
        max_fps=60,
    )
    if args.fullscreen and not _toggle_fullscreen(canvas, True):
        print("daykeeper-stage: fullscreen unavailable; running windowed")
    device = create_device()
    context = canvas.get_wgpu_context()
    target_format = context.get_preferred_format(device.adapter)
    context.configure(device=device, format=target_format)
    renderer = StageRenderer(
        device,
        context,
        source,
        spores=max(1, int(args.spores)),
        scale=float(args.render_scale),
        target_format=target_format,
    )

    def on_key(event: dict[str, Any]) -> None:
        key = event.get("key")
        if key == "Escape":
            canvas.close()
        elif key == "F11":
            full = not getattr(canvas, "_stage_fullscreen", False)
            _toggle_fullscreen(canvas, full)
            canvas._stage_fullscreen = full

    canvas.add_event_handler(on_key, "key_down")
    canvas.request_draw(renderer.draw)
    try:
        loop.run()
    finally:
        renderer.close()
    return 0


__all__ = [
    "DEFAULT_SPORES",
    "HDR_FORMAT",
    "SIM_SIZE",
    "KeneSim",
    "StageRenderer",
    "blank_score",
    "blank_uniforms",
    "build_pipelines",
    "compile_shaders",
    "create_device",
    "run_stage",
]


