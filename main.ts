// A valid entry that solves nothing: an all-empty grid of each puzzle's size, one line a row of '.' cells, in the
// stated format and worth no points. puzzle.txt's form is generator/subject/generate.mjs's header in the kit, and the
// checker (scorer/checker/check.mjs) is what reads your grid. Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node starter/main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const rows = Array.from({ length: height! }, () => '.'.repeat(width!));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
