import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Easing,
  Img,
  Sequence,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';

/**
 * CharacterVideo — prompt-driven character sheet animation that is paced
 * by real Whisper cues, with human-feel micro-motion so it never looks
 * like a generic slide/zoom template:
 *  - spring entrance + overshoot settle (no linear robot motion)
 *  - breathing bob, subtle sway, blink-scale life (idle micro-motion)
 *  - speech bob synced to cue activity (character "talks" with the audio)
 *  - punch-in zooms on emphasis keywords from the LLM plan
 *  - word-by-word karaoke captions with the active word highlighted
 *  - soft vignette + gradient floor, layered text cards for plan beats
 *
 * Props (all optional except audioName when audio is supplied):
 * {
 *   imageName, audioName, width, height, fps,
 *   cues: [{start, end, text}],          // seconds
 *   beats: [{at, until, kind, text, x, y, scale}],  // seconds; kind:
 *        // enter|move|punch|emphasize|card|exit ; x/y in [-1,1] of frame
 *   title, background, captionStyle: 'karaoke'|'cue'|'none',
 *   safeArea: {top,bottom,left,right}    // px insets for character zone
 * }
 */

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const secToFrame = (s, fps) => Math.max(0, Math.round(s * fps));

function springIn(frame, fps, delayFrames = 0, damping = 14, stiffness = 90) {
  return spring({ frame: Math.max(0, frame - delayFrames), fps, config: { damping, stiffness, mass: 0.9 } });
}

function activeBeat(beats, t) {
  let current = null;
  for (const b of beats || []) {
    if (t >= (b.at || 0) && t < (b.until ?? Infinity)) current = b;
  }
  return current;
}

function beatPose(beats, t, frame, fps) {
  // Continuous pose: last move/punch/emphasize beat wins; spring-blended
  // over 12 frames so position changes ease like a person shifting weight.
  const relevant = (beats || []).filter((b) => ['move', 'punch', 'emphasize', 'enter', 'exit'].includes(b.kind));
  let x = -0.18, y = 0.08, scale = 1.0;
  for (const b of relevant) {
    if (t < (b.at || 0)) break;
    const blend = springIn(frame, fps, secToFrame(b.at || 0, fps), b.kind === 'punch' ? 12 : 16, b.kind === 'punch' ? 120 : 80);
    const targetX = typeof b.x === 'number' ? b.x : x;
    const targetY = typeof b.y === 'number' ? b.y : y;
    const targetScale = typeof b.scale === 'number' ? b.scale : scale;
    x = x + (targetX - x) * blend;
    y = y + (targetY - y) * blend;
    scale = scale + (targetScale - scale) * blend;
  }
  return { x, y, scale };
}

function SpeakingBob({ cues, fps }) {
  const frame = useCurrentFrame();
  const t = frame / fps;
  const speaking = (cues || []).some((c) => t >= c.start && t <= c.end);
  // Gentle, slightly irregular bob while speaking; near-still when silent.
  const bob = speaking
    ? Math.sin(frame * 0.32) * 4 + Math.sin(frame * 0.83 + 1.3) * 1.6
    : Math.sin(frame * 0.045) * 1.2;
  const sway = Math.sin(frame * 0.021 + 0.7) * 3;
  return { bob, sway, speaking };
}

function BlinkScale(frame) {
  // Blink every ~3.7s for 7 frames: quick squash (reads as a blink even on
  // a full-body sheet because the whole figure dips a fraction).
  const cycle = frame % 111;
  if (cycle < 3) return 1 - cycle * 0.006;
  if (cycle < 7) return 0.982 + (cycle - 3) * 0.0045;
  return 1;
}

function KaraokeCaptions({ cues, style: captionStyle }) {
  const frame = useCurrentFrame();
  const { fps, width } = useVideoConfig();
  const t = frame / fps;
  if (!cues || captionStyle === 'none') return null;
  const cue = cues.find((c) => t >= c.start && t <= c.end);
  if (!cue) return null;
  const words = cue.text.split(/\s+/).filter(Boolean);
  const span = Math.max(0.05, cue.end - cue.start);
  const elapsed = clamp01((t - cue.start) / span);
  const activeIdx = Math.min(words.length - 1, Math.floor(elapsed * words.length));
  const fontSize = Math.round(Math.max(30, width * 0.038));
  return (
    <div style={{
      position: 'absolute', left: '6%', right: '6%', bottom: '5.5%',
      textAlign: 'center', fontFamily: 'Arial, Helvetica, sans-serif',
      fontSize, fontWeight: 800, lineHeight: 1.25,
      textShadow: '0 3px 14px rgba(0,0,0,0.85), 0 0 2px rgba(0,0,0,0.9)',
    }}>
      {words.map((w, i) => (
        <span key={i} style={{
          color: i === activeIdx ? '#FFD84D' : i < activeIdx ? '#FFFFFF' : 'rgba(255,255,255,0.62)',
          transform: i === activeIdx ? 'scale(1.06)' : 'scale(1)',
          display: 'inline-block', margin: '0 0.14em',
          transition: 'none',
        }}>{w}</span>
      ))}
    </div>
  );
}

function BeatCard({ beat }) {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const local = frame - secToFrame(beat.at || 0, fps);
  const inP = spring({ frame: local, fps, config: { damping: 13, stiffness: 110, mass: 0.8 } });
  const until = beat.until ? secToFrame(beat.until, fps) : Infinity;
  const fadeOut = Number.isFinite(until)
    ? interpolate(frame, [until - 8, until], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' })
    : 1;
  if (!beat.text) return null;
  return (
    <div style={{
      position: 'absolute', top: '7%', left: '50%',
      transform: `translateX(-50%) translateY(${(1 - inP) * -26}px) scale(${0.92 + inP * 0.08})`,
      opacity: inP * fadeOut, maxWidth: '82%', textAlign: 'center',
      background: 'rgba(10,12,20,0.62)', border: '1px solid rgba(255,255,255,0.16)',
      borderRadius: 22, padding: '18px 30px', backdropFilter: 'blur(6px)',
    }}>
      <div style={{ color: '#fff', fontFamily: 'Arial, Helvetica, sans-serif', fontSize: 40, fontWeight: 800, lineHeight: 1.2 }}>
        {beat.text}
      </div>
    </div>
  );
}

export function CharacterVideo(props) {
  const frame = useCurrentFrame();
  const { fps, width, height, durationInFrames } = useVideoConfig();
  const t = frame / fps;
  const {
    imageName, audioName, cues = [], beats = [],
    background = '#10131c', captionStyle = 'karaoke',
    safeArea = { top: 0.08, bottom: 0.22, left: 0.06, right: 0.06 },
  } = props;

  const enter = springIn(frame, fps, 4, 13, 85);
  const exitBeat = (beats || []).find((b) => b.kind === 'exit');
  const exitP = exitBeat && t >= (exitBeat.at || 0)
    ? springIn(frame, fps, secToFrame(exitBeat.at || 0, fps), 16, 70)
    : 0;
  const pose = beatPose(beats, t, frame, fps);
  const { bob, sway } = SpeakingBob({ cues, fps });
  const blink = BlinkScale(frame);

  const zoneW = width * (1 - (safeArea.left || 0) - (safeArea.right || 0));
  const zoneH = height * (1 - (safeArea.top || 0) - (safeArea.bottom || 0));
  const centerX = width / 2 + pose.x * zoneW * 0.32 + sway + (1 - enter) * -width * 0.18;
  const baseY = height * ((safeArea.top || 0) + (safeArea.bottom || 0) ? ( (safeArea.top||0) + (1-(safeArea.bottom||0)) ) / 2 : 0.5);
  const centerY = baseY + pose.y * zoneH * 0.22 + bob - (1 - enter) * 30;

  const totalScale = (0.82 + enter * 0.18) * pose.scale * blink * (1 - exitP * 0.12);
  const opacity = interpolate(frame, [0, 10], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' }) * (1 - exitP * 0.85);
  const cardBeats = (beats || []).filter((b) => b.kind === 'card');

  return (
    <AbsoluteFill style={{ backgroundColor: background, overflow: 'hidden' }}>
      {/* layered backdrop: gradient + vignette floor for depth */}
      <AbsoluteFill style={{ background: `radial-gradient(120% 90% at 50% 30%, rgba(255,255,255,0.10), rgba(0,0,0,0) 55%), linear-gradient(180deg, rgba(0,0,0,0.05) 40%, rgba(0,0,0,0.55) 100%)` }} />
      {imageName ? (
        <div style={{
          position: 'absolute', left: centerX, top: centerY,
          transform: `translate(-50%, -50%) scale(${totalScale})`,
          opacity, height: zoneH * 0.92,
          filter: 'drop-shadow(0 24px 34px rgba(0,0,0,0.45))',
        }}>
          <Img src={staticFile(imageName)} style={{ height: '100%', width: 'auto', display: 'block' }} />
        </div>
      ) : null}
      {cardBeats.map((b, i) => <BeatCard key={i} beat={b} />)}
      <KaraokeCaptions cues={cues} style={captionStyle} />
      {/* soft bottom gradient so captions stay readable on any sheet */}
      <AbsoluteFill style={{ background: 'linear-gradient(180deg, rgba(0,0,0,0) 78%, rgba(0,0,0,0.38) 100%)', pointerEvents: 'none' }} />
      {audioName ? <Audio src={staticFile(audioName)} /> : null}
    </AbsoluteFill>
  );
}

export default CharacterVideo;
