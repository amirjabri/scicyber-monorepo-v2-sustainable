# apps/singing-circle (Tier 3 Drop-In Target for V1)

Move your existing V1 singing circle WebGPU shaders, PipeWire audio drivers, and `glass_box.py` scenarios into this directory using `git mv`:

1. Initialize `RitualArcState(roster=circle7_preset())` to preserve the exact 7-seat V1 layout (`seat_0` substrate, `seat_1..seat_5` peers, `seat_6` trickster).
2. Keep `WIRE_VERSION = 1` and the 2,880-byte WebGPU UBO layout unchanged.
3. Import only top-level exports from `glyphlang`, `scicyber`, and `shamanic_engine`.
4. Never import from `apps/dialectic-lab` or any other sibling app under `apps/`.
