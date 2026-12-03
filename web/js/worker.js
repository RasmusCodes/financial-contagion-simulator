// Module worker: runs Monte Carlo off the main thread so the page stays responsive.
// Receives prepared engine inputs (typed arrays survive structured cloning), so the main thread can apply an
// intervention first and the worker simulates exactly what it is given.
import { runMonteCarlo } from "./montecarlo.js";

self.onmessage = (ev) => {
  const { id, inp, params, cfg, meta, baseShock } = ev.data;
  try {
    const mc = runMonteCarlo(inp, params, cfg, meta, baseShock, (k) => self.postMessage({ id, progress: k / cfg.n_paths }));
    self.postMessage({ id, done: true, mc });
  } catch (e) {
    self.postMessage({ id, error: String(e && e.message ? e.message : e) });
  }
};
