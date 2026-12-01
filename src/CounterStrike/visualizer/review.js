import {loadHudAssets, paintHUD} from "./hud/overlay.js";

const el = id => document.getElementById(id);
const audio = el("audio");
const params = new URLSearchParams(location.search);
const fallbackColors = ["#e67578", "#e6a455", "#cfca58", "#84c86a", "#51b6a0",
                        "#63adcf", "#6d8ce5", "#a38cdd", "#cd83bf", "#c6a594"];
let catalog, prefix, request, round, tiles = [], selected, hudAssets;
let playing = false, time = 0, anchor = 0, duration = 0, tickRate = 64, animation;

async function read(path, type, signal, priority = "auto", cache = "default") {
  const res = await fetch(prefix + path, {signal, priority, cache});
  if (!res.ok) throw Error(path + " returned HTTP " + res.status);
  return res[type]();
}

function report(error) {
  if (error.name === "AbortError") return;
  el("error").hidden = false;
  el("error").textContent = error.message;
}

function formatTime(t) {
  const cs = Math.round(t * 100);
  return Math.floor(cs / 6000) + ":" + String(Math.floor(cs / 100) % 60).padStart(2, "0") +
         "." + String(cs % 100).padStart(2, "0");
}

function eventName(event) {
  const name = id => {
    const clip = round.clips.find(c => c.player === id);
    return clip ? "P" + clip.pov : "World";
  };
  if (event.event === "player_death") {
    return name(event.attacker_id) + " killed " + name(event.player_id) + (event.headshot ? " · headshot" : "");
  }
  const title = {bomb_planted:"Bomb planted", bomb_defused:"Bomb defused", bomb_exploded:"Bomb exploded", round_end:"Round ended"};
  return title[event.event] + (event.player_id == null ? "" : " · " + name(event.player_id));
}

function markEvents(track, events) {
  for (const event of events) {
    const t = (event.tick - round.start) / tickRate;
    const mark = document.createElement("button");
    mark.className = "mark " + (event.event.startsWith("bomb_") ? "objective" : event.event === "round_end" ? "result" : "");
    mark.style.left = (100 * t / duration) + "%";
    mark.title = formatTime(t) + " · " + eventName(event);
    mark.setAttribute("aria-label", mark.title);
    mark.onclick = () => seek(t);
    track.append(mark);
  }
}

function drawWave(tile, waves) {
  const canvas = tile.node.querySelector(".wave");
  const ctx = canvas.getContext("2d");
  const left = 13 + (canvas.width - 13) * tile.offset / duration;
  const width = (canvas.width - 13) * tile.length / duration;
  waves.forEach((samples, ch) => {
    const y = (ch + .5) * canvas.height / waves.length;
    ctx.fillStyle = ch ? "#dfab78" : "#8ac3d6";
    ctx.font = "10px monospace";
    ctx.fillText(ch ? "R" : "L", 2, y + 3);
    samples.forEach((value, i) => {
      const height = Math.max(.5, value * (canvas.height / waves.length - 2));
      ctx.fillRect(left + width * i / samples.length, y - height / 2, width / samples.length, height);
    });
  });
  canvas.onclick = event => {
    const x = event.offsetX / canvas.clientWidth * canvas.width;
    seek((x - 13) / (canvas.width - 13) * duration);
  };
}

function colorSample(label, rgb) {
  const sample = document.createElement("span"), swatch = document.createElement("i"), value = document.createElement("code");
  sample.className = "color-sample";
  swatch.style.backgroundColor = "rgb(" + rgb + ")";
  value.textContent = "#" + rgb.map(channel => channel.toString(16).padStart(2, "0")).join("").toUpperCase();
  sample.append(swatch, label, value);
  return sample;
}

function showLegend(clips) {
  const legend = el("legend"), dropped = el("dropped-color");
  legend.replaceChildren();
  dropped.replaceChildren();
  for (const clip of clips) {
    const body = clip.colors[2 + clip.pov], weapon = clip.colors[12 + clip.pov];
    if (!body || !weapon) continue;
    const entry = document.createElement("div"), player = document.createElement("strong");
    player.textContent = "P" + clip.pov + " · " + clip.team;
    entry.append(player, colorSample("Body", body), colorSample("Weapon", weapon));
    legend.append(entry);
    if (!dropped.childElementCount && clip.colors[22]) dropped.append(colorSample("Dropped weapon", clip.colors[22]));
  }
  el("mask-legend").hidden = !legend.childElementCount;
}

function makeTile(clip) {
  const node = el("tile").content.firstElementChild.cloneNode(true);
  const header = node.querySelector(".player"), video = node.querySelector("video");
  const tile = {clip, node, header, video, path:"clip/" + clip.id + "/",
                offset:(clip.start - round.start) / tickRate, length:clip.frames / clip.fps,
                canvas:node.querySelector(".game-hud"), ended:node.querySelector(".ended"), presentedFrame:0, hudFrame:-1};
  header.querySelector("strong").textContent = "P" + clip.pov;
  const rgb = clip.colors[2 + clip.pov];
  const swatch = header.querySelector("i");
  swatch.style.backgroundColor = rgb ? "rgb(" + rgb + ")" : fallbackColors[clip.pov % 10];
  header.onclick = () => selectAudio(tile);
  const signal = request.signal;
  function onVideoFrame(_, metadata) {
    if (signal.aborted) return;
    tile.presentedFrame = Math.round(metadata.mediaTime * clip.fps);
    paintHUD(tile, tile.presentedFrame, round, tiles, hudAssets, el("hud").checked);
    video.requestVideoFrameCallback(onVideoFrame);
  }
  video.requestVideoFrameCallback?.(onVideoFrame);
  video.onseeked = () => {
    tile.presentedFrame = Math.floor(video.currentTime * clip.fps + 1e-7);
    paintHUD(tile, tile.presentedFrame, round, tiles, hudAssets, el("hud").checked);
  };
  el(clip.team === "CT" ? "ct" : "t").append(node);
  const relevant = round.events.filter(e => e.event !== "player_death" || e.player_id === clip.player || e.attacker_id === clip.player);
  markEvents(node.querySelector(".events"), relevant);
  return tile;
}

function syncMedia(media, target, active, force) {
  if (!media.currentSrc || media.readyState < 1) return;
  const delta = target - media.currentTime;
  // Seeking ten decoders for small clock differences can repeatedly discard frames in flight.
  if (force || (!media.seeking && media.readyState >= 3 && Math.abs(delta) > .6)) {
    if (Math.abs(delta) > .001) media.currentTime = target;
  }
  const rate = Math.abs(delta) > .04 && !force ? 1 + .08 * Math.sign(delta) : 1;
  if (media.playbackRate !== rate) media.playbackRate = rate;
  if (playing && active && media.paused && !media.ended) media.play().catch(report);
  if ((!playing || !active) && !media.paused) media.pause();
}

function refresh(force = false) {
  if (!round) return;
  el("time").value = formatTime(time) + " / " + formatTime(duration);
  el("tick").value = "Demo tick " + Math.floor(round.start + time * tickRate);
  el("seek").value = time;

  for (const tile of tiles) {
    const {clip} = tile, local = time - tile.offset;
    const active = local >= 0 && local < tile.length;
    const target = Math.max(0, Math.min(local, tile.length - 1 / clip.fps));
    syncMedia(tile.video, target, active, force);
    if (selected === tile && audio.dataset.clip === String(clip.id)) syncMedia(audio, target, active, force);
    tile.active = active;
    const ended = active ? "" : local < 0 ? "POV starts later" : "POV ended";
    if (tile.ended.textContent !== ended) tile.ended.textContent = ended;
    const frame = tile.video.requestVideoFrameCallback ? tile.presentedFrame : Math.floor(tile.video.currentTime * clip.fps + 1e-7);
    paintHUD(tile, frame, round, tiles, hudAssets, el("hud").checked);
  }
}

function advance() {
  if (!playing) return;
  time = Math.min(duration, (performance.now() - anchor) / 1000);
  if (time >= duration) setPlaying(false);
  else { refresh(); animation = requestAnimationFrame(advance); }
}
function setPlaying(value) {
  if (value && el("play").disabled) return;
  if (value && time >= duration) time = 0;
  playing = value;
  el("play").textContent = playing ? "Pause" : "Play";
  anchor = performance.now() - time * 1000;
  cancelAnimationFrame(animation);
  refresh(true);
  if (playing) animation = requestAnimationFrame(advance);
}

function seek(t) {
  if (!round) return;
  time = Math.min(duration, Math.max(0, t));
  anchor = performance.now() - time * 1000;
  refresh(true);
}

function selectAudio(tile) {
  if (selected === tile) return;
  selected = tile;
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  delete audio.dataset.clip;
  for (const item of tiles) {
    item.node.classList.toggle("listening", item === tile);
    item.header.setAttribute("aria-pressed", String(item === tile));
    item.header.querySelector("span").textContent = item === tile ? "Audio" : "";
  }
  const signal = request.signal;
  tile.audioURL ??= read(tile.path + "audio", "blob", signal).then(blob => {
    signal.throwIfAborted();
    return remember(blob);
  });
  tile.audioURL.then(url => {
    if (selected !== tile || signal.aborted) return;
    audio.src = url;
    audio.dataset.clip = tile.clip.id;
  }).catch(report);
}
audio.onloadeddata = () => {
  if (!selected || audio.dataset.clip !== String(selected.clip.id)) return;
  const local = time - selected.offset;
  syncMedia(audio, Math.max(0, Math.min(local, selected.length)), selected.active, true);
};
audio.onerror = () => report(Error("The browser could not play this clip's FLAC audio."));

let urls = [];
function remember(blob) {
  const url = URL.createObjectURL(blob);
  urls.push(url);
  return url;
}

function readyStatus() {
  return tiles.length + " POVs ready · Select a player to hear their audio.";
}

async function loadRound({start = 0, resume = false, audioPov} = {}) {
  request?.abort();
  request = new AbortController();
  const {signal} = request;
  cancelAnimationFrame(animation);
  playing = false;
  round = selected = null;
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  for (const {video} of tiles) {
    video.onseeked = null;
    video.pause();
    video.removeAttribute("src");
    video.load();
  }
  for (const url of urls) URL.revokeObjectURL(url);
  urls = []; tiles = []; time = 0;
  el("mask-legend").hidden = true;
  for (const id of ["ct","t","timeline"]) el(id).replaceChildren();
  el("event").replaceChildren(new Option("Choose event", ""));
  el("error").hidden = true;
  el("play").disabled = true;
  el("play").textContent = "Play";
  el("status").textContent = "Opening round…";
  const index = Number(el("round").value);
  const info = await read("round/" + index, "json", signal);
  signal.throwIfAborted();
  round = info;
  const povs = new Map(info.clips.map(c => [c.player, c.pov]));
  round.hudEvents = info.hudEvents.map(e => ({...e, player_id:povs.get(e.player_id), attacker_id:povs.get(e.attacker_id)}));
  tickRate = info.clips[0].fps * info.clips[0].stride;
  duration = (info.stop - info.start) / tickRate;
  el("seek").max = duration;
  tiles = info.clips.map(makeTile);
  el("masks").disabled = !tiles.some(t => Object.keys(t.clip.colors).length);
  showLegend(info.clips);
  markEvents(el("timeline"), info.events);
  for (const event of info.events) {
    const t = (event.tick - info.start) / tickRate;
    el("event").add(new Option(formatTime(t) + " · " + eventName(event), t));
  }
  history.replaceState(null, "", "?" + new URLSearchParams({match:catalog[index].match, round:catalog[index].round}));
  let loaded = 0;
  const masked = el("masks").checked && !el("masks").disabled;
  el("status").textContent = masked ? "Preparing aligned mask previews…" : "Loading " + tiles.length + " POVs…";
  const videosReady = Promise.all(tiles.map(async tile => {
    await new Promise((resolve, reject) => {
      tile.video.onloadeddata = resolve;
      tile.video.onerror = () => reject(Error("The browser could not decode P" + tile.clip.pov + " video."));
      signal.addEventListener("abort", () => reject(signal.reason), {once:true});
      const kind = masked && Object.keys(tile.clip.colors).length ? "masked-rgb" : "rgb";
      tile.video.src = prefix + tile.path + kind;
    });
    signal.throwIfAborted();
    el("status").textContent = (++loaded) + " of " + tiles.length + " POVs ready";
  }));
  const roundTiles = tiles;
  Promise.all(roundTiles.map(tile => read(tile.path + "hud", "json", signal))).then(labels => {
    if (signal.aborted) return;
    roundTiles.forEach((tile, i) => { tile.hud = labels[i]; });
    refresh();
  }).catch(report);
  await videosReady;
  signal.throwIfAborted();
  el("play").disabled = false;
  el("status").textContent = readyStatus();
  seek(start);
  selectAudio(tiles.find(tile => tile.clip.pov === audioPov) ?? tiles[0]);
  if (resume) setPlaying(true);
  for (const tile of tiles) {
    read(tile.path + "wave", "json", signal, "low").then(wave => { if (!signal.aborted) drawWave(tile, wave); }).catch(report);
  }
}

function selectMatch(desiredRound) {
  el("round").replaceChildren();
  catalog.forEach((entry, index) => {
    if (entry.match !== el("match").value) return;
    const option = new Option(String(entry.round).padStart(3, "0"), index);
    el("round").add(option);
    if (String(entry.round) === desiredRound) option.selected = true;
  });
  loadRound().catch(report);
}
el("match").onchange = () => selectMatch(null);
el("round").onchange = () => loadRound().catch(report);
el("play").onclick = () => setPlaying(!playing);
el("back").onclick = () => seek(time - 5);
el("ahead").onclick = () => seek(time + 5);
function step(frames) {
  if (!round) return;
  setPlaying(false);
  const fps = round.clips[0].fps;
  seek((Math.floor(time * fps + 1e-7) + frames) / fps);
}
el("prev").onclick = () => step(-1);
el("next").onclick = () => step(1);
el("seek").oninput = () => seek(Number(el("seek").value));
el("event").onchange = () => { if (el("event").value !== "") seek(Number(el("event").value)); };
el("hud").onchange = () => refresh();
el("masks").onchange = () => loadRound({start:time, resume:playing, audioPov:selected?.clip.pov}).catch(report);
el("mute").onclick = () => {
  audio.muted = !audio.muted;
  el("mute").setAttribute("aria-pressed", String(audio.muted));
  el("mute").textContent = audio.muted ? "Unmute" : "Mute";
};
document.addEventListener("keydown", event => {
  if (event.target.matches("input,select") || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.code === "Space") setPlaying(!playing);
  else if (event.code === "ArrowLeft" || event.code === "ArrowRight") {
    const dir = event.code === "ArrowLeft" ? -1 : 1;
    if (event.shiftKey) seek(time + dir * 5); else step(dir);
  } else return;
  event.preventDefault();
});

async function openRelease() {
  const res = await fetch("/catalog");
  if (!res.ok) throw Error("Could not open the release catalog");
  ({rounds:catalog, prefix} = await res.json());
  for (const [match, map] of new Map(catalog.map(r => [r.match, r.map]))) {
    el("match").add(new Option(map + " · " + match, match));
  }
  if (catalog.some(r => r.match === params.get("match"))) el("match").value = params.get("match");
  selectMatch(params.get("round"));
}
openRelease().catch(report);
loadHudAssets().then(assets => { hudAssets = assets; refresh(); }).catch(report);
