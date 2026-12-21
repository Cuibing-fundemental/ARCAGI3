import { stripTypeScriptTypes } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const source = new URL('./app.ts', import.meta.url);
const output = new URL('./app.js', import.meta.url);
writeFileSync(output, stripTypeScriptTypes(readFileSync(source, 'utf8'), { mode: 'strip' }));
console.log('Built ' + fileURLToPath(output));
