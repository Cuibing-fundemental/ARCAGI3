"""Extract named local source motifs and a read-only visual calibration scene."""
from pathlib import Path

from pipeline_new.common import ROOT, file_hash, load_module, write_json
from pipeline_new.visual_assets import PALETTE

SOURCE = ROOT.parent / "Kaggle-Starter" / "environment_files" / "official" / "ar25" / "0c556536" / "ar25.py"
HERE = Path(__file__).resolve().parent
source = load_module(SOURCE, "ar25_visual_source")
motifs = {
    "relay_elbow": source.sprites["0007arvfmhagbj"],
    "vertical_axis": source.sprites["0055nwhypaamix"],
    "socket": source.sprites["0001sruqbuvukh"],
}
assets = {key: {"name": sprite.name, "pixels": sprite.pixels.tolist(), "layer": sprite.layer}
          for key, sprite in motifs.items()}
colors = {
    "background": source.BACKGROUND_COLOR, "letter_box": source.PADDING_COLOR,
    "real_relay": int(motifs["relay_elbow"].pixels[0, 0]),
    "axis": int(motifs["vertical_axis"].pixels[0, 0]),
    "socket": int(motifs["socket"].pixels[0, 0]),
    "projection": source.pbtdgroplk, "active": source.wgwntsgkow,
    "inactive": source.kviosqlqki, "fixed_relay": source.avprkivezt, "fixed_axis": source.zdyigzwohq,
}
write_json(HERE / "visual_assets.json", {
    "schema_version": "pipeline-new/visual-assets/v1", "game_id": "ar25",
    "summary": "Source-backed relay, mirror axis and socket motifs. The new board uses a visibly distinct layout.",
    "palette": PALETTE,
    "assets": {key: {"description": f"Source AR25 motif for {key}", "roles": [key],
                     "usage": "Semantic motif in the live mirror compositor.", "pixels": asset["pixels"],
                     "metadata": {"sprite_name": asset["name"], "render_layer": asset["layer"]}}
               for key, asset in assets.items()},
    "bindings": [{"role": key, "asset_ids": [key], "usage": "Compose from the current logical board state.",
                  "parameters": {"colors": colors, "allowance_colors": [source.nfcdkcnytd, source.whhpohgbjq, source.fpgdxtovhe, source.yqfwliwidj, source.whpmefszwn]} if key == "relay_elbow" else {}}
                 for key in assets],
})
