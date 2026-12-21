"""Inspect the official environment only during extraction."""
from pathlib import Path

from pipeline_new.common import ROOT, load_module
from pipeline_new.reference_contract import _sprite
from arcengine import ActionInput, GameAction

SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/vc33/5430563c/vc33.py"
module = load_module(SOURCE)
for index in range(len(module.levels)):
    game = module.Vc33()
    game.set_level(index)
    print("level", index + 1, game.current_level.grid_size, game.current_level._data, {name: getattr(game.camera, '_' + name) for name in ("width","height","background","letter_box")})
    for sprite in game.current_level.get_sprites():
        cols=sprite.width; rows=sprite.height
        print(sprite.name, (sprite.x,sprite.y,cols,rows), sprite.pixels.shape, sprite.layer, sprite.rotation, tuple(sprite.tags), sprite.is_visible,
              "neighbors", [(p.name,p.x,p.y) for p in game.wrcxjliglr.get(sprite, ())])
    if index==0:
        for x,y in ((61,25),(61,33),(60,24),(63,63)):
            game = module.Vc33()
            game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
            before = {(s.name,i):_sprite(s) for i,s in enumerate(game.current_level.get_sprites())}
            result = game.perform_action(ActionInput(id=GameAction.ACTION6,data={"x":x,"y":y}),raw=True)
            after = {(s.name,i):_sprite(s) for i,s in enumerate(game.current_level.get_sprites())}
            print((x,y),game.camera.display_to_grid(x,y), game.level_index,result.state,
                [(k, (before[k]["x"],before[k]["y"],len(before[k]["pixels"])), (v["x"],v["y"],len(v["pixels"]))) for k,v in after.items() if before.get(k)!=v])

