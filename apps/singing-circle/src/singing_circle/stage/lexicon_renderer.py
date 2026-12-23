"""Optional Phase-4 Glyph Lexicon render pass hook for the native stage.

Additive and lazy: importing this module does not import ``wgpu``; callers that
do not enable the lexicon pass keep the existing four-pass renderer unchanged.
"""

from __future__ import annotations

from typing import Any

from singing_circle._engine.tribe import DownwardCue

from .lexicon_uniforms import UBO_TOTAL_BYTES, pack_lexicon_ubo
from .shaders import load_glyph_lexicon

LEXICON_UNIFORM_BINDING = 0
DEFAULT_TARGET_FORMAT = "rgba16float"


def compile_lexicon_shader(device: Any) -> Any:
    """Compile the optional glyph lexicon WGSL module on ``device``."""
    return device.create_shader_module(code=load_glyph_lexicon())


def build_lexicon_pipeline(
    device: Any, target_format: str = DEFAULT_TARGET_FORMAT, *, blend: bool = True
) -> dict[str, Any]:
    """Build the optional additive lexicon render pipeline and layouts."""
    import wgpu

    module = compile_lexicon_shader(device)
    uniform_entry = wgpu.BindGroupLayoutEntry(
        binding=LEXICON_UNIFORM_BINDING,
        visibility=wgpu.ShaderStage.FRAGMENT,
        buffer=wgpu.BufferBindingLayout(
            type="uniform", min_binding_size=UBO_TOTAL_BYTES
        ),
    )
    bind_group_layout = device.create_bind_group_layout(entries=[uniform_entry])
    pipeline_layout = device.create_pipeline_layout(
        bind_group_layouts=[bind_group_layout]
    )
    target: dict[str, Any] = {"format": target_format}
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
    pipeline = device.create_render_pipeline(
        layout=pipeline_layout,
        vertex=wgpu.VertexState(module=module, entry_point="vs_main"),
        fragment=wgpu.FragmentState(
            module=module, entry_point="fs_main", targets=[target]
        ),
        primitive={"topology": "triangle-list"},
    )
    return {
        "module": module,
        "pipeline": pipeline,
        "pipeline_layout": pipeline_layout,
        "bind_group_layout": bind_group_layout,
    }


class LexiconPass:
    """Optional owner of the 2,880-byte lexicon UBO and draw helper."""

    def __init__(
        self, device: Any, target_format: str = DEFAULT_TARGET_FORMAT, *, blend: bool = True
    ) -> None:
        import wgpu

        self.device = device
        self.target_format = target_format
        self.pipeline = build_lexicon_pipeline(
            device, target_format, blend=blend
        )
        usage = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        self.uniform_buf = device.create_buffer(size=UBO_TOTAL_BYTES, usage=usage)
        self.uniform_bytes = bytes(UBO_TOTAL_BYTES)

    def update(
        self,
        cue: DownwardCue,
        *,
        time_s: float = 0.0,
        disc_radius: float = 1.0,
    ) -> bytes:
        """Pack and upload one ``DownwardCue``; return the exact UBO bytes."""
        packed = pack_lexicon_ubo(
            cue, time_s=time_s, disc_radius=disc_radius
        )
        self.uniform_bytes = packed
        self.device.queue.write_buffer(self.uniform_buf, 0, packed)
        return packed

    def bind_group(self) -> Any:
        import wgpu

        return self.device.create_bind_group(
            layout=self.pipeline["bind_group_layout"],
            entries=[
                wgpu.BindGroupEntry(
                    binding=LEXICON_UNIFORM_BINDING,
                    resource=self.uniform_buf,
                )
            ],
        )

    def draw(self, encoder: Any, target_view: Any) -> None:
        """Record one additive full-screen lexicon pass onto ``target_view``."""
        import wgpu

        bind = self.bind_group()
        render_pass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": target_view,
                    "load_op": wgpu.LoadOp.load,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )
        render_pass.set_pipeline(self.pipeline["pipeline"])
        render_pass.set_bind_group(0, bind)
        render_pass.draw(3)
        render_pass.end()


__all__ = [
    "DEFAULT_TARGET_FORMAT",
    "LEXICON_UNIFORM_BINDING",
    "LexiconPass",
    "build_lexicon_pipeline",
    "compile_lexicon_shader",
]