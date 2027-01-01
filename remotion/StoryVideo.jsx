import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Img,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';

/**
 * StoryVideo — multi-character cartoon story animation (the /story mode).
 *
 * A full illustrated background, up to ~6 characters composited over it,
 * per-scene camera punch-ins/cuts, and per-line pose/expression image swaps
 * timed to the spoken dialogue — the look of an edited vertical story reel.
 * Motion stays human: spring entrances/pose pops, breathing/sway/blink
 * idle micro-motion, and a stronger bob for whoever is speaking.
 *
 * Captions are OFF by default (captionMode: 'none'); the bot's Whisper
 * subtitle flow stays separate. Set captionMode 'word' for the reference
 * style single-word pop, or 'line' for a highlighted full line.
 *
 * Props (validated/clamped in remotion_video.py before they reach React):
 * {
 *   audioName, width, height, fps, durationSeconds,
 *   background,            // staged filename or null (global default)
 *   backgroundColor,       // gradient base when no bg image
 *   captionMode,           // 'none' | 'word' | 'line'
 *   scenes: [{
 *     start, end,          // seconds
 *     background,          // staged filename or null
 *     camera: {scale, x, y},
 *     transition,          // seconds to blend camera/pose change
 *     text,                // optional top card text
 *     characters: [{name, image, x, y, scale, flip}]  // image = staged file
 *   }],
 *   lines: [{speaker, text, start, end}]
 * }
 */

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const secToFrame = (s, fps) => Math.max(0, Math.round((s || 0) * fps));
const smooth = (p) => {
  const t = clamp01(p);
  return t * t * (3 - 2 * t);
};

function sceneIndexAt(scenes, t) {
  let idx = 0;
  (scenes || []).forEach((s, i) => {
    if (t >= (s.start || 0)) idx = i;
  });
  return idx;
}

function lerpCamera(a, b, p) {
  const ca = a || { scale: 1, x: 0, y: 0 };
  const cb = b || { scale: 1, x: 0, y: 0 };
  return {
    scale: ca.scale + (cb.scale - ca.scale) * p,
    x: ca.x + (cb.x - ca.x) * p,
    y: ca.y + (cb.y - ca.y) * p,
  };
}

function cameraAt(scenes, idx, t) {
  const cur = scenes[idx] || { camera: { scale: 1, x: 0, y: 0 }, start: 0 };
  const trans = cur.transition ?? 0.35;
  const local = t - (cur.start || 0);
  let cam;
  if (idx === 0 || local >= trans || trans <= 0) {
    cam = cur.camera || { scale: 1, x: 0, y: 0 };
  } else {
    cam = lerpCamera(scenes[idx - 1].camera, cur.camera, smooth(local / trans));
  }
  // Subtle slow push-in inside a long scene so a still image never feels frozen.
  const drift = 1 + 0.035 * clamp01(Math.max(0, local - trans) / 9);
  return { scale: cam.scale * drift, x: cam.x || 0, y: cam.y || 0 };
}

function blinkScale(frame, offset) {
  const cycle = (frame + offset) % 117;
  if (cycle < 3) return 1 - cycle * 0.005;
  if (cycle < 7) return 0.984 + (cycle - 3) * 0.004;
  return 1;
}

function CaptionWord({ lines, captionMode }) {
  const frame = useCurrentFrame();
  const { fps, width } = useVideoConfig();
  const t = frame / fps;
  if (captionMode === 'none' || !lines) return null;
  const line = lines.find((l) => t >= l.start && t <= l.end);
  if (!line || !line.text) return null;
  const words = line.text.split(/\s+/).filter(Boolean);
  if (!words.length) return null;
  const span = Math.max(0.05, line.end - line.start);
  const activeIdx = Math.min(words.length - 1, Math.floor(clamp01((t - line.start) / span) * words.length));

  if (captionMode === 'word') {
    // Reference style: one bold white word with a thick black outline.
    const pop = spring({ frame: Math.max(0, frame - secToFrame(line.start, fps) - activeIdx * 4), fps, config: { damping: 11, stiffness: 160, mass: 0.7 } });
    return (
      <div style={{
        position: 'absolute', left: 0, right: 0, bottom: '17%', textAlign: 'center',
        fontFamily: 'Arial Black, Arial, Helvetica, sans-serif', fontWeight: 900,
        fontSize: Math.round(width * 0.115), letterSpacing: 1,
        color: '#FFFFFF', WebkitTextStroke: `${Math.round(width * 0.012)}px #000000`,
        textShadow: '0 6px 0 rgba(0,0,0,0.9), 0 10px 24px rgba(0,0,0,0.55)',
        transform: `scale(${0.85 + pop * 0.15})`,
      }}>
        {words[activeIdx].toUpperCase()}
      </div>
    );
  }
  const fontSize = Math.round(Math.max(30, width * 0.04));
  return (
    <div style={{
      position: 'absolute', left: '6%', right: '6%', bottom: '7%', textAlign: 'center',
      fontFamily: 'Arial, Helvetica, sans-serif', fontSize, fontWeight: 800, lineHeight: 1.3,
      textShadow: '0 3px 14px rgba(0,0,0,0.9), 0 0 3px rgba(0,0,0,0.95)',
    }}>
      {words.map((w, i) => (
        <span key={i} style={{
          color: i === activeIdx ? '#FFD84D' : '#FFFFFF',
          display: 'inline-block', margin: '0 0.14em',
          transform: i === activeIdx ? 'scale(1.07)' : 'scale(1)',
        }}>{w}</span>
      ))}
    </div>
  );
}

function SceneCard({ text, scene, frame, fps }) {
  if (!text) return null;
  const local = frame - secToFrame(scene.start || 0, fps);
  const inP = spring({ frame: Math.max(0, local), fps, config: { damping: 13, stiffness: 110, mass: 0.8 } });
  const until = secToFrame(scene.end ?? Infinity, fps);
  const fadeOut = Number.isFinite(until)
    ? interpolate(frame, [until - 8, until], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' })
    : 1;
  return (
    <div style={{
      position: 'absolute', top: '6%', left: '50%', zIndex: 30,
      transform: `translateX(-50%) translateY(${(1 - inP) * -24}px) scale(${0.92 + inP * 0.08})`,
      opacity: inP * fadeOut, maxWidth: '84%', textAlign: 'center',
      background: 'rgba(10,12,20,0.62)', border: '1px solid rgba(255,255,255,0.16)',
      borderRadius: 22, padding: '16px 28px', backdropFilter: 'blur(6px)',
    }}>
      <div style={{ color: '#fff', fontFamily: 'Arial, Helvetica, sans-serif', fontSize: 38, fontWeight: 800, lineHeight: 1.2 }}>
        {text}
      </div>
    </div>
  );
}

export function StoryVideo(props) {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const t = frame / fps;
  const {
    audioName,
    background = null,
    backgroundColor = '#141824',
    captionMode = 'none',
    scenes = [],
    lines = [],
  } = props;

  if (!scenes.length) {
    return (
      <AbsoluteFill style={{ background: `linear-gradient(180deg, ${backgroundColor}, #05070c)` }}>
        {audioName ? <Audio src={staticFile(audioName)} /> : null}
      </AbsoluteFill>
    );
  }

  const idx = sceneIndexAt(scenes, t);
  const scene = scenes[idx];
  const prev = idx > 0 ? scenes[idx - 1] : null;
  const trans = scene.transition ?? 0.35;
  const local = t - (scene.start || 0);
  const blend = trans > 0 ? smooth(local / trans) : 1;
  const cam = cameraAt(scenes, idx, t);

  const placeOf = (sc, name) => (sc ? (sc.characters || []).find((c) => c.name === name) : null);
  const names = [];
  for (const c of scene.characters || []) if (!names.includes(c.name)) names.push(c.name);
  if (prev && local < trans) {
    for (const c of prev.characters || []) if (!names.includes(c.name)) names.push(c.name);
  }

  const bgFile = scene.background || background;

  return (
    <AbsoluteFill style={{ backgroundColor, overflow: 'hidden' }}>
      <AbsoluteFill style={{
        transform: `translate(${cam.x * width * 0.1}px, ${cam.y * height * 0.1}px) scale(${cam.scale})`,
        transformOrigin: '50% 50%',
      }}>
        {bgFile ? (
          <div style={{ position: 'absolute', left: '-6%', top: '-6%', width: '112%', height: '112%' }}>
            <Img src={staticFile(bgFile)} style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }} />
          </div>
        ) : (
          <AbsoluteFill style={{ background: `radial-gradient(120% 90% at 50% 28%, rgba(255,255,255,0.12), rgba(0,0,0,0) 55%), linear-gradient(180deg, ${backgroundColor} 30%, rgba(0,0,0,0.6) 100%)` }} />
        )}

        {names.map((name) => {
          const cur = placeOf(scene, name);
          const old = placeOf(prev, name);
          const fadingOut = !cur && old && local < trans;
          const placement = cur || old;
          if (!placement || !placement.image) return null;

          const continuous = Boolean(cur && old && cur.image === old.image);
          const enterP = continuous || fadingOut
            ? 1
            : spring({ frame: Math.max(0, frame - secToFrame(scene.start || 0, fps)), fps, config: { damping: 13, stiffness: 90, mass: 0.9 } });

          // Pose/expression swap pop when this scene changes the image.
          let popScale = 1;
          if (cur && old && cur.image !== old.image) {
            const pop = spring({ frame: Math.max(0, frame - secToFrame(scene.start || 0, fps)), fps, config: { damping: 10, stiffness: 150, mass: 0.7 } });
            popScale = 0.93 + pop * 0.07;
          }

          const speaking = (lines || []).some((l) => l.speaker === name && t >= l.start && t <= l.end);
          const phase = (name.length * 37) % 628;
          const bob = speaking
            ? Math.sin(frame * 0.34 + phase) * 5 + Math.sin(frame * 0.87 + phase) * 2
            : Math.sin(frame * 0.045 + phase) * 2;
          const sway = Math.sin(frame * 0.021 + phase) * 4;
          const breath = 1 + Math.sin(frame * 0.05 + phase) * 0.008;
          const blink = blinkScale(frame, phase * 3);

          const xFrom = fadingOut ? old.x || 0 : (old && cur ? old.x ?? cur.x : cur.x);
          const xNow = fadingOut
            ? (old.x || 0) * (1 - blend * 0.4)
            : (xFrom ?? 0) + (((cur && cur.x) ?? 0) - (xFrom ?? 0)) * blend;
          const scaleNow = (placement.scale || 1) * (fadingOut ? 1 - blend * 0.06 : 1) * popScale * breath * blink;

          const cx = width / 2 + xNow * width * 0.33 + sway + (1 - enterP) * -width * 0.1;
          const baseY = height * 0.9 + (placement.y || 0) * height * 0.16 + bob + (1 - enterP) * 36;
          const hPx = height * 0.62 * scaleNow * (0.86 + enterP * 0.14);
          const opacity = (fadingOut ? 1 - blend : 1) * enterP;
          const flip = placement.flip ? -1 : 1;

          return (
            <div
              key={name}
              style={{
                position: 'absolute', left: cx, top: baseY, zIndex: speaking ? 20 : 10,
                transform: `translate(-50%, -100%) scale(${flip}, 1)`,
                opacity, height: hPx,
                filter: speaking
                  ? 'drop-shadow(0 22px 30px rgba(0,0,0,0.5)) brightness(1.05)'
                  : 'drop-shadow(0 22px 30px rgba(0,0,0,0.5)) brightness(0.94)',
              }}
            >
              <Img src={staticFile(placement.image)} style={{ height: '100%', width: 'auto', display: 'block' }} />
            </div>
          );
        })}
      </AbsoluteFill>

      <SceneCard text={scene.text} scene={scene} frame={frame} fps={fps} />
      <CaptionWord lines={lines} captionMode={captionMode} />
      <AbsoluteFill style={{ background: 'radial-gradient(115% 100% at 50% 45%, rgba(0,0,0,0) 62%, rgba(0,0,0,0.28) 100%)', pointerEvents: 'none' }} />
      {audioName ? <Audio src={staticFile(audioName)} /> : null}
    </AbsoluteFill>
  );
}

export default StoryVideo;
