// Decode serialized tool payloads without interpreting escapes in plain text.
function unpack(value) {
  for (let depth = 0; depth < 4 && typeof value === 'string'; depth++) {
    try {
      const parsed = JSON.parse(value);
      if (parsed === value) break;
      value = parsed;
    } catch {
      // Older events cut serialized JSON mid-string. Recover complete tokens only.
      const match = value.match(/^\s*\{\s*"(?:content|output)"\s*:\s*("(?:[^"\\]|\\(?:["\\/bfnrt]|u[\da-fA-F]{4}))*)/);
      if (match) {
        try { return JSON.parse(match[1] + '"'); } catch { /* Keep the original payload. */ }
      }
      break;
    }
  }
  return value;
}

function formatValue(value, translate) {
  if (typeof value === 'string') return value;
  if (value === null || typeof value !== 'object') return String(value);
  if (Array.isArray(value)) return value.map(item => formatValue(item, translate)).join('\n');
  return Object.entries(value).map(([key, item]) => {
    const body = formatValue(item, translate);
    if (key === 'content' || key === 'output') return body;
    return `${translate(key)}: ${body.includes('\n') ? '\n' : ''}${body}`;
  }).join('\n');
}

export function formatEvent(row, translate = text => text) {
  const time = new Date(row.time).toLocaleTimeString('en-GB', { hour12: false });
  const stage = row.stage ? '  ' + translate('Stage {stage}', { stage: row.stage }) : '';
  const header = `${time}  ${translate(row.kind)}${stage}${row.tool ? '  ' + row.tool : ''}`;
  const fields = Object.entries(row).filter(([key]) => !['id', 'time', 'kind', 'stage', 'tool'].includes(key));
  const body = fields.map(([key, value]) => {
    if (key === 'summary') return formatValue(unpack(value), translate);
    if (['content', 'output', 'error'].includes(key)) return formatValue(value, translate);
    return formatValue({ [key]: value }, translate);
  }).join('\n');
  return header + (body ? '\n' + body : '') + '\n\n';
}
