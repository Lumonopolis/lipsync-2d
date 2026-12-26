async ({fps, clips, duration}) => {
  const studio = window.__LIPSYNC_STUDIO_DEMO__;
  const state = () => window.__lipsyncStudioState;
  const el = selector => document.querySelector(selector);
  const rect = selector => el(selector).getBoundingClientRect();
  const middle = r => [r.left + r.width / 2, r.top + r.height / 2];
  const frame = t => Math.round(t * fps);
  const paint = () => new Promise(resolve => requestAnimationFrame(resolve));
  const shots = [
    [0, "rows"], [1.3, "table"], [5.8, "close"], [7, "chart"],
    [8.2, "close"], [10.6, "face"], [13.5, "header"], [14.8, "table"],
    [18.9, "header"], [20.1, "table"], [21.7, "table"], [24.9, "deliver"], [26.6, "desk"],
  ];
  const cuts = shots.map(([t]) => frame(t));
  const review = shots.map(([t], j) => frame((t + (shots[j+1]?.[0] ?? duration)) / 2));
  const edit = [
    0, .7, 1.1, 6.4, 7.1, 7.6, 8.3, 8.6, 9.3, 9.4, 9.8, 12,
    14.17, 14.6, 19.7, 20.4, 21, 21.5, 22.2, 25, 25.7, 28,
  ].map(frame);
  const actions = cuts.concat([7.3, 8.4, 8.9, 9.2, 9.6, 13.7, 14, 19.1, 19.4, 20.4, 21.3, 24.8, 25.2].map(frame));
  const desk = el("#desk"), sheet = rect("#sheet"), art = rect(".table-art");
  const chart = rect("#chart"), paper = rect("#desk");
  const [cx] = middle(sheet), [, cy] = middle(rect('[data-frame="52"]'));
  const pitch = rect("[data-shape=E]").left - rect("[data-shape=D]").left;
  const cameras = {
    rows: [cx, rect('[data-frame="13"]').bottom - 360 / 3.17, 3.17],
    header: [cx, rect('[data-frame="0"]').bottom - 360 / 3.06, 3.06],
    face: [art.x + 400, art.y + 298, 2.2],
    table: [art.x + 410, art.y + 315, 1.46],
    close: [cx, cy, 720 / (17 * rect('[data-frame="52"]').height)],
    chart: [middle(rect("[data-shape=D]"))[0] - pitch / 2, chart.top + 32, 1280 / (pitch * 4)],
    deliver: [390 - 640 / 3.1, 704 + 360 / 3.1, 3.1],
    desk: [...middle(paper), Math.min(1280 / paper.width, 720 / paper.height)],
  };
  desk.style.transformOrigin = "0 0";
  const shoot = ([x, y, zoom]) => {
    const dx = 640 - zoom * x + (zoom - 1) * paper.left;
    const dy = 360 - zoom * y + (zoom - 1) * paper.top;
    desk.style.transform = "translate(" + dx + "px," + dy + "px) scale(" + zoom + ")";
  };
  const checks = [], transitions = new WeakMap();
  const check = (i, ok, message) => {
    if (!ok) throw new Error("Frame " + i + ": " + message);
    checks.push({i, message});
  };
  const cues = state().cues;
  const middleTime = (cues[20].start + cues[20].end) / 2;
  const boundary = Math.round(cues[21].start * 24);
  check(0, state().fps === 24 && cues[20].value === "B" && boundary === 57, "EN cue 20, B at 24 fps");
  const loading = new Map([[0, ["en", .25, 1.05]], [frame(13.7), ["ja", 14.1, 14.7]], [frame(19.1), ["es", 19.1, 19.7]]]);
  let writing, from, to, origin, destination;
  let playback;
  const play = (clip, time) => {
    studio.setPlaying(time >= clip.at && time < clip.end);
    playback = clip.offset + Math.max(0, Math.min(clip.end - 1/48000, time) - clip.at);
    studio.setTime(playback);
  };
  window.film = async i => {
    const t = i / fps, shot = cuts.findLastIndex(cut => cut <= i);
    playback = undefined;
    const action = {changed: i === cuts[shot] || actions.includes(i) || !!writing};
    if (i === cuts[shot]) shoot(cameras[shots[shot][1]]);
    if (loading.has(i)) {
      const [name, start, end] = loading.get(i);
      const expected = clips[name === "en" ? 0 : name === "ja" ? 2 : 3].name;
      if (i) await studio.loadSample(name);
      for (let n = 0; n < 60; n++) {
        await paint();
        writing = el("#xsheet").getAnimations({subtree: true}).filter(a => a.effect.target.closest(".notation"));
        if (state().audioFileName === expected && state().cuesCount && writing.length === 3) break;
      }
      check(i, state().cuesCount > 0 && state().audioFileName === expected, name + " ready");
      check(i, writing.length === 3, "notation animation");
      from = start;
      to = end;
      for (const a of writing) a.pause();
    }
    if (writing) {
      const fraction = Math.max(0, Math.min(1, (t - from) / (to - from)));
      const span = Math.max(...writing.map(a => a.effect.getComputedTiming().endTime));
      for (const a of writing) a.currentTime = fraction * span;
      if (fraction === 1) writing = null;
    }
    if (shot === 1) play(clips[0], t);
    if (i === frame(5.8)) {
      studio.setPlaying(false);
      studio.setTime(middleTime);
      studio.selectCue(20);
    }
    if (i === frame(7)) studio.selectCue(null);
    if (i === frame(7.3) || i === frame(8.4)) el("[data-shape=D]").click();
    if (i === frame(8.2)) studio.selectCue(20);
    if (i === frame(8.9)) origin = middle(rect('[data-boundary="21"]'));
    if (i === frame(8.9) || i === frame(9.2) || i === frame(9.6)) {
      const rows = i === frame(8.9) ? 0 : i === frame(9.2) ? 1 : 2;
      action.drag = [origin[0], origin[1] - rows * rect("#xsheet").height / 40];
      action.down = rows === 0;
      action.up = rows === 2;
    }
    if (i === frame(9.3) || i === frame(9.8)) {
      const snap = boundary - (i === frame(9.3) ? 1 : 2);
      check(i, Math.abs(state().cues[21].start - snap / 24) < .0001, "boundary 21 at " + state().cues[21].start);
    }
    if (i === frame(10.6)) {
      check(i, state().cues[20].value === "D" && state().isEdited, "cue 20 rewritten D");
      studio.selectCue(null);
    }
    if (shot === 5) play(clips[1], t);
    if (i === frame(14)) el("[data-style=indie]").click();
    if (shot === 7) play(clips[2], t);
    if (i === frame(19.4)) {
      el("[data-style=custom]").click();
      studio.setCustomRigPlacement(50, 50, 26);
    }
    if (i === frame(20.4)) {
      origin = middle(rect("#cross"));
      const p = new DOMPoint(50, 66).matrixTransform(el("#field").getScreenCTM());
      destination = [p.x, p.y];
    }
    if (i >= frame(20.4) && i <= frame(21.3)) {
      const q = (i - frame(20.4)) / (frame(21.3) - frame(20.4));
      action.drag = origin.map((v, k) => v + (destination[k] - v) * q * q * (3 - 2*q));
      action.down = i === frame(20.4);
      action.up = i === frame(21.3);
    }
    if (i === frame(21.7)) {
      const {x, y} = el("#cross").dataset;
      check(i, Math.abs(x - 50) < .15 && Math.abs(y - 66) < .15, "registered " + x + ", " + y);
      el("#guide").click();
    }
    if (shot === 10) play(clips[3], t);
    if (i === frame(25.2)) action.export = middle(rect("[data-export=ae]"));
    if (i === frame(26.6)) check(i, el("#sent").textContent === "es_demo_ae.jsx", "After Effects download");
    if (playback !== undefined || action.changed || action.drag || shot === 11) await paint();
    if (playback !== undefined) {
      const drawing = Math.floor(playback * 24 + 1e-6) + 1;
      const ready = () => state().currentTime === playback && +el(".drawing-number").textContent === drawing;
      for (let n = 0; n < 5 && !ready(); n++) await paint();
      if (!ready()) throw new Error("Out of sync at frame " + i);
      action.changed = true;
    }
    if (shot === 3 || shot === 11) {
      const target = el(shot === 3 ? "#chart" : "#deliver");
      for (const a of target.getAnimations({subtree: true})) {
        if (a.playState === "finished") continue;
        if (!transitions.has(a)) {
          transitions.set(a, i);
          a.pause();
        }
        a.currentTime = (i - transitions.get(a)) * 1000 / fps;
        if (a.currentTime >= a.effect.getComputedTiming().endTime) a.finish();
        action.changed = true;
      }
    }
    if (action.drag || i === frame(25.2) + 1) action.changed = true;
    return action;
  };
  film.checks = checks;
  return {cuts, review, edit, actions, clips, cameras};
}
