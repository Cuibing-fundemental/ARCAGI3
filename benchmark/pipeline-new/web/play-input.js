export function canvasClickAction(canvas, event) {
  const bounds = canvas.getBoundingClientRect();
  const style = getComputedStyle(canvas);
  const left = parseFloat(style.borderLeftWidth);
  const top = parseFloat(style.borderTopWidth);
  const width = bounds.width - left - parseFloat(style.borderRightWidth);
  const height = bounds.height - top - parseFloat(style.borderBottomWidth);
  const x = Math.floor((event.clientX - bounds.left - left) * 64 / width);
  const y = Math.floor((event.clientY - bounds.top - top) * 64 / height);
  if (!(x >= 0 && x < 64 && y >= 0 && y < 64)) return null;
  return 0x1000 | (y << 6) | x;
}

const wideHeader = [0, 65, 82, 67, 51, 1];

export function decodeActionPath(bytes, previewLimit = 20000) {
  const wide = wideHeader.every((value, index) => bytes[index] === value);
  const start = wide ? wideHeader.length : 0;
  const wordSize = wide ? 2 : 1;
  const payloadSize = bytes.length - start;
  if (payloadSize % wordSize !== 0) throw new Error('Invalid binary action path.');
  const actions = [];
  for (let offset = start; offset < bytes.length; offset += wordSize) {
    const action = wide ? bytes[offset] | (bytes[offset + 1] << 8) : bytes[offset];
    if (!(action >= 1 && action <= (wide ? 7 : 6)) && !(wide && action >= 0x1000 && action < 0x2000)) {
      throw new Error('Invalid binary action path.');
    }
    if (actions.length < previewLimit) actions.push(action);
  }
  return { encoding: wide ? 'uint16le/arc-actions-v1' : 'uint8/discrete-1-6', count: payloadSize / wordSize, actions };
}

export function describePathAction(action, ui) {
  if (action < 0x1000) return ui('Action {action}', {action});
  return ui('Click ({x}, {y})', {x: action & 0x3f, y: (action >> 6) & 0x3f});
}
