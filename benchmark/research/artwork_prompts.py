from pathlib import Path
root=Path('pipeline-new')
def edit(file,old,new):
 p=root/file;s=p.read_text(encoding='utf-8');assert old in s,(file,old);p.write_text(s.replace(old,new),encoding='utf-8')
edit('pipeline_new/dsh_agent.py','from .agent import ', 'from .visual_assets import required_files\nfrom .agent import ')
edit('pipeline_new/dsh_agent.py','__import__("pipeline_new.visual_assets", fromlist=["required_files"]).required_files(tools.ctx, REQUIRED_FILES)','required_files(tools.ctx, REQUIRED_FILES)')
edit('prompts/stage1.txt','patterns belong to presentation. Original pixel-art reproduction is not required.','patterns belong to presentation. Preserve the original artwork and its visual meanings.')
edit('prompts/stage1.txt','Uncertainty about exact original artwork must not block logic generation.','Resolve decision-relevant artwork, especially player and target requirements, before claiming visual extraction complete.')
p=root/'prompts/stage1.txt';s=p.read_text(encoding='utf-8');s+='''
When require_visual_assets is true, also produce visual_assets.json. Read
contracts/ARTWORK.md and templates/visual_assets.json. The MODEL must identify,
select and summarize each game's reusable artwork, per-level differences, roles,
state-dependent transformations, and conditions. Do not just dump every sprite and
leave the renderer to guess meanings. You may author an extractor to read exact
pixels after understanding their use; do not invent replacement glyphs or colors.
Preserve the fixed ARC palette indices. Zero is a visible color; negative sprite
pixels are transparent. Explain dynamic shape/color/rotation mappings for players
and targets, their relative positions, layers, and completion/matching feedback.
Resolve actual source behavior, including initialization and visibility changes;
do not infer meaning from opaque sprite names. Include useful source sprite names
as metadata for mapping, not paths to the source script. Select reusable motifs,
not one flattened screenshot for each level. Do not bake dynamic entities into a
background. Different maps may use different assets; document applicable_maps.

When reference_preview is true, maps.json must retain ALL original layouts and
per-instance visual placement/transform information needed to reconstruct them.
Use asset references in entity properties or data.visual_instances. Preserve level
data, dimensions, grid spacing, initial conditions and original positions. Do not
simplify away walls, decorations, target indicators, or hidden conditional objects.
Keep raw layout records separate from your model-authored semantic summaries.
Do not manually transcribe long pixel arrays or layouts: use your extraction script
and inspect concise inventories. Stage 2 will convert these maps without changing
layouts, and stage 3 will preview them using your artwork package.
''';p.write_text(s,encoding='utf-8')
p=root/'prompts/stage2.txt';s=p.read_text(encoding='utf-8');s+='''
If require_visual_assets is true, read stage1/visual_assets.json for logical identity
mappings, so shape/color/rotation IDs retain their original meanings. The game
remains engine-independent; stage 3 owns pixel drawing.
If reference_preview is true, the original-map access restriction above is lifted
for stage1/maps.json ONLY (not original source). Also read contracts/ARTWORK.md and
write reference_maps.json converting every extracted original layout to your map
protocol. Preserve coordinates, initial attributes, targets, mechanics, and visual
instance metadata. Reuse a compatible map representation to avoid lossy conversion;
a pixel-coordinate model is allowed. Do not redesign, simplify, crop, or replace
original maps with examples. You may still use small example maps for rule tests.
''';p.write_text(s,encoding='utf-8')
p=root/'prompts/stage3.txt';s=p.read_text(encoding='utf-8').replace('distinguishable where they affect decisions. Do not recreate original pixel patterns,\nconsult the original game script or add animation frames. Presentation status unknown\nmay be resolved by a reasonable rendering choice.','distinguishable where they affect decisions. Reuse original pixel patterns and usage\nnotes from stage1/visual_assets.json when supplied. Do not consult the original game\nscript or add animation frames. Do not invent substitute artwork for supplied assets.').replace('sprite encoding. Original visual/behavioral parity is not required. Coordinates,','sprite encoding. Preserve original artwork, palette, motif sizes and visual semantics. Coordinates,')
s+='''
When require_visual_assets is true, read contracts/ARTWORK.md. The worker places an
unchanged visual_assets.json beside adapter.py; load it with
Path(__file__).with_name("visual_assets.json") or embed matching constants. Do not
reference absolute upstream paths or modify the package. Render from current state,
not a frozen original screenshot. Coordinate placement for NEW logical maps may
change, but preserve artwork and the meanings of shape/color/rotation IDs.
Use the fixed ARC palette, never an unused custom RGB table. Draw transparent
pixels by skipping negative values only, not zero. Composite original layers and
relative offsets correctly. Do not draw glyphs in the same color as their filled
background. Render target requirements from the same shape/color/rotation families
as the player. Preserve original glyphs even when symmetric; do not replace shapes
to make tests pass. If logic distinguishes visually identical orientations, retain
the original glyph and add a small consistent orientation cue when necessary.

When reference_preview is true, also read stage2/reference_maps.json and inspect all
original layouts. Preserve their native pixel positioning and scale; do not expand
them into a new centered grid. Use their visual instance data for static structures,
and the game state for dynamic content, target requirements and HUD. Include all
original goals, indicators, floor/wall motifs, switches and information constraints.
Author and run contrastive tests for TARGET shape, color and rotation as well as
player attributes. Change one distinguishable target requirement with player and
layout unchanged and assert a difference inside that target's indicator region.
The native check will render every converted original map to reference_frames.json.
Only stages 1 through 3 are requested for this preview; do not generate a curriculum
or campaigns. A preview is not proof that all original levels are solvable.
''';p.write_text(s,encoding='utf-8')
# Advertise the conditional input mode in every initial and recovered brief.
p=root/'docs/INTERFACES.md';s=p.read_text(encoding='utf-8').replace('原 `stage1/maps.json` 仅保留溯源，不供第二步及之后的模型材料接口读取；脚本上下文中的第一步目录也只投影两份规则文件。','通常原 `stage1/maps.json` 仅保留溯源；启用 `reference_preview` 时允许读取它以转换原始地图。新项目还向后续阶段投影 `visual_assets.json`，保留模型总结的原版素材及用途。');p.write_text(s,encoding='utf-8')
