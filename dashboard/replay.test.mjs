// The JS decoder must reproduce the Python decoder's final stats on every recording.
import assert from "node:assert";
import { readdirSync, readFileSync } from "node:fs";
import { makeDecoder } from "./replay.js";

const dir = new URL("./demo/", import.meta.url);
const files = readdirSync(dir).filter(f => f.endsWith(".json"));
assert(files.length, "no recordings: run python -m src.export_demo");
for (const f of files) {
  const rec = JSON.parse(readFileSync(new URL(f, dir)));
  const step = makeDecoder(rec.threshold);
  let last;
  for (const e of rec.events) last = step(e);
  assert.deepStrictEqual(last.stats, rec.expected_stats, f);
  console.log("ok", f);
}
