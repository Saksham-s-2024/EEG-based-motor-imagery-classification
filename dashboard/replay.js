// Static-site stand-in for the server's /stream endpoint: plays back dashboard/demo/*.json.
// makeDecoder is a port of StreamingDecoder.step/summary in src/streaming.py; keep the two in sync.
// Check with: node dashboard/replay.test.mjs
export function makeDecoder(threshold, alpha = 0.35, gain = 0.18) {
  let evidence = 0.5, cursor = 0, command = "IDLE";
  const s = { windows: 0, artifacts: 0, cue_windows: 0, cue_commands: 0, cue_correct: 0,
    rest_windows: 0, rest_false_activations: 0, hits_left: 0, hits_right: 0, wrong_target_hits: 0 };
  const ratio = (a, b) => b ? Math.round(a / b * 1e4) / 1e4 : null;
  return row => {
    s.windows++;
    if (row.artifact) {
      s.artifacts++;
      evidence = 0.5 + (evidence - 0.5) * 0.5;
      command = "IDLE";
    } else {
      evidence = (1 - alpha) * evidence + alpha * row.p_right;
      if (evidence >= threshold) command = "RIGHT";
      else if (evidence <= 1 - threshold) command = "LEFT";
      else if (Math.abs(evidence - 0.5) < (threshold - 0.5) * 0.6) command = "IDLE";
    }
    let target_hit = null;
    const label = row.window_label, isCue = label === "LEFT HAND" || label === "RIGHT HAND";
    if (command !== "IDLE") cursor += gain * (evidence - 0.5) * 2 / (threshold - 0.5) * 0.5;
    else cursor *= 0.92;
    if (Math.abs(cursor) >= 1) {
      target_hit = cursor > 0 ? "RIGHT" : "LEFT";
      s[target_hit === "RIGHT" ? "hits_right" : "hits_left"]++;
      if (isCue && !label.startsWith(target_hit)) s.wrong_target_hits++;
      cursor = 0;
    }
    if (isCue) {
      s.cue_windows++;
      if (command !== "IDLE") { s.cue_commands++; if (label.startsWith(command)) s.cue_correct++; }
    } else if (label === "REST") {
      s.rest_windows++;
      if (command !== "IDLE") s.rest_false_activations++;
    }
    return { ...row, evidence, command, cursor, target_hit, stats: { ...s,
      command_accuracy: ratio(s.cue_correct, s.cue_commands),
      cue_coverage: ratio(s.cue_commands, s.cue_windows),
      rest_false_activation_rate: ratio(s.rest_false_activations, s.rest_windows) } };
  };
}

// Same surface the page uses on EventSource: onmessage, onerror, close().
export function openReplay(subject, { speed, threshold }) {
  const src = { onmessage: null, onerror: null, close() { closed = true; clearTimeout(timer); } };
  let closed = false, timer;
  fetch(`demo/S${String(subject).padStart(3, "0")}.json`)
    .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
    .then(rec => {
      const step = makeDecoder(+threshold);
      let i = 0;
      const tick = () => {
        if (closed) return;
        const d = i < rec.events.length ? { ...step(rec.events[i++]), duration: rec.duration } : { done: true };
        if (!d.done) timer = setTimeout(tick, 500 / speed);
        src.onmessage({ data: JSON.stringify(d) });
      };
      tick();
    })
    .catch(e => { if (!closed) src.onerror(e); });
  return src;
}
