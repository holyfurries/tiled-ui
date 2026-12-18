# tiled-ui

Engine-independent 16×16 compute-tiled SDF, Slug-banded GPU Bezier text, and immediate-mode Taffy UI renderer over `wgpu`, inspired by **Blick** (*Compute-Driven Rendering for Immediate UI*) and **ARC** (*A New ImGUI Library*).

Shared across Holy Furries Studio projects (`crowns-adrift`, `inc`).

## Architecture

- **16×16 Compute Tile Renderer (`src/shaders/tile_paint.wgsl`, `src/gpu.rs`):**
  - Front-to-back premultiplied linear RGBA accumulation with workgroup-level early exit (`wg_any_active`) once a tile reaches full opacity.
  - Cooperative 16-command workgroup batching (`wg_cmds`) with per-command precomputed rotation `cos`/`sin` (`wg_rot_cs`).
  - Hardware sRGB decode on composite via `Rgba8UnormSrgb` view of the grow-only 512px-bucketed `Rgba8Unorm` tile cache (`src/shaders/composite.wgsl`).
  - Optional rounded-rect SDF clipping (`clip_radii`) and rotated 2D transforms (`xforms`).
  - Dynamic icon and image atlas uploads, plus optional GPU timestamp pass-through (`TiledGpuRenderer::encode_with_timestamps`).
- **Slug 4×4 Banded GPU Bezier Text (`src/atlas.rs`):**
  - Resolution-independent quadratic Bezier glyph outlines with an inline 1-slot 4×4 horizontal/vertical band header and descending-max sorting for early ray exit.
- **CPU Tile Binner & Zero-Copy Frame Handoff (`src/tiler.rs`, `src/canvas.rs`):**
  - 64-tile bitmask occlusion culling and order-sensitive per-tile command hashing so unchanged tiles do zero GPU work.
  - Reusable `GpuFrameData` handoff via `TiledCanvas::commit_into`, ARC-style retained cursor diffing (`diff_cursor`), and `CommandStampCache` for translation-invariant sub-widgets.
- **Immediate-Mode Taffy Layout (`src/layout.rs`):**
  - Flexbox/Grid layout, hover/focus/drag state machines, and spring/eased motion (`MotionStore`).

## Verification

`tiled-ui` follows an invariant-driven verification strategy:

1. **Compile-time guarantees:** `bytemuck::Pod` layout assertions (`const _: () = assert!(size_of::<...>() == ...)`), explicit types, and static `naga` WGSL validation.
2. **Inline runtime invariants:** `debug_assert!` postconditions on tile binning, command bounds, and stamp-cache pool compaction.
3. **Property-based, swarm, and chaos testing (`tests/invariants.rs`):**
   - `proptest` round-trip properties for flag packing and sRGB quantization.
   - Stateful swarm simulations for `TileGrid::bin`, `CommandStampCache`, `FocusState`, `MotionStore`, and `TiledCanvas::commit_into`.
   - Fuzz-style chaos tests feeding arbitrary bytes into PNG and font decoders.

### Running Checks

```sh
# Static WGSL validation + property/swarm/chaos suite
cargo test

# Release CPU binner benchmark (1920x1080, 501 commands)
cargo test --release -- --ignored --nocapture

# Optional: mutation testing (requires cargo-mutants)
cargo mutants -- --test invariants
```
