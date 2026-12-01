import {drawVideoHUD, HUD_WIDTH, HUD_HEIGHT} from "./video-hud.js";

async function image(path) {
  const img = new Image();
  img.src = new URL("assets/" + path, import.meta.url);
  await img.decode();
  return img;
}

export async function loadHudAssets() {
  const response = await fetch(new URL("assets/weapon-icons.json", import.meta.url));
  if (!response.ok) throw Error("Could not load the HUD weapon index");
  const index = await response.json();
  const weapons = {}, icons = {};
  const [radar] = await Promise.all([
    image("de_dust2.png"), document.fonts.load("500 16px Rajdhani"), document.fonts.load("600 16px Rajdhani"),
    ...Object.entries(index).map(async ([id, item]) => {
      weapons[id] = item.name || item.source.split("/").pop().replace(/\.svg$/, "");
      icons[id] = await image(item.src);
    }),
  ]);
  return {radar, weapons, icons};
}

function record(columns, frame) {
  return Object.fromEntries(Object.entries(columns).map(([name, values]) => [name, values[frame]]));
}

function rosterAtTick(tiles, tick) {
  const players = [];
  for (const {clip, hud} of tiles) {
    const frame = Math.floor((tick - clip.start) / clip.stride);
    if (frame < 0 || !hud) continue;
    const i = Math.min(frame, clip.frames - 1), s = hud.states;
    // A dead player's clip can finish before the round. Keep their final roster entry.
    if (frame >= clip.frames && s.player_alive[i] !== 0) continue;
    players.push({pov:clip.pov, team:clip.team, health:s.health[i], alive:s.player_alive[i],
                 pos_x:s.pos_x[i], pos_y:s.pos_y[i], yaw:s.yaw[i]});
  }
  return players;
}

export function paintHUD(tile, frame, round, tiles, assets, show) {
  const {canvas, clip, hud} = tile;
  canvas.hidden = !show || !assets || !hud || !tile.active || tile.video.readyState < 2 || tile.video.seeking || frame < 0;
  if (canvas.hidden) {
    tile.hudFrame = -1;
    return;
  }
  frame = Math.min(frame, clip.frames - 1);
  const width = Math.max(1, Math.min(HUD_WIDTH, Math.round(canvas.clientWidth * devicePixelRatio)));
  const height = Math.max(1, Math.round(width * HUD_HEIGHT / HUD_WIDTH));
  if (canvas.width === width && canvas.height === height && tile.hudFrame === frame) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }

  const action = record(hud.actions, frame), state = record(hud.states, frame);
  // Keep a weapon selection visible for eight demo ticks, including after seeking backwards.
  let intent = 0;
  for (let i = frame; i >= 0 && state.tick - hud.states.tick[i] < 8; i--) {
    const id = hud.actions.weapon_select[i];
    if (id > 0 && id < 65535) { intent = id; break; }
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(canvas.width / HUD_WIDTH, 0, 0, canvas.height / HUD_HEIGHT, 0, 0);
  drawVideoHUD(ctx, action, state, {
    pov:clip.pov, team:clip.team, round:round.number, mapName:round.map, roundClock:round.clock,
    roster:rosterAtTick(tiles, state.tick), events:round.hudEvents, startTick:round.start, intent,
    weapons:assets.weapons, icons:assets.icons, radar:round.map === "de_dust2" ? assets.radar : null,
  });
  tile.hudFrame = frame;
}
