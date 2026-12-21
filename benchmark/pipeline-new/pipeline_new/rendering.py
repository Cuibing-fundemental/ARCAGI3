"""Native ARC compositing for extracted instances, without game rules or source access."""
from . import common  # Register the pinned engine before importing it.
from arcengine import Camera, Sprite


def render_reference(reference, instances=None):
    """Compose editable instance records; the caller supplies all current dynamic values.

    Camera interfaces (HUDs, visibility masks) must be implemented from the extracted
    presentation contract after compositing. This function never advances game state.
    """
    sprites = []
    for item in reference['instances'] if instances is None else instances:
        sprites.append(Sprite(item['pixels'], name=item.get('name'), x=item['x'], y=item['y'],
                              layer=item['layer'], rotation=item.get('rotation', 0),
                              scale=item.get('scale', 1), mirror_lr=item.get('mirror_lr', False),
                              mirror_ud=item.get('mirror_ud', False), visible=item.get('visible', True),
                              collidable=False, tags=item.get('tags', [])))
    return Camera(**reference['camera'], interfaces=[]).render(sprites).tolist()
