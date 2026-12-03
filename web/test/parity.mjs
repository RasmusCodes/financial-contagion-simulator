// Node runner: node web/test/parity.mjs  (exit code 1 on any mismatch)
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { runParity } from "./parity_core.js";

const here = dirname(fileURLToPath(import.meta.url));
const data = join(here, "..", "data");
const index = JSON.parse(readFileSync(join(data, "index.json"), "utf8"));
const payloads = {};
for (const n of index.networks) payloads[n.file] = JSON.parse(readFileSync(join(data, "networks", n.file), "utf8"));
const vectors = JSON.parse(readFileSync(join(here, "vectors.json"), "utf8"));
const res = runParity(payloads, vectors);
const bad = res.filter((r) => !r.ok);
for (const r of bad) console.log("FAIL", r.name, r.detail);
console.log(`${res.length - bad.length} / ${res.length} parity checks passed`);
process.exit(bad.length ? 1 : 0);
