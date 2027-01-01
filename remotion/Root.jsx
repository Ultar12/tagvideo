import React from 'react';
import {
  AbsoluteFill,
  Composition,
  Img,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import { CharacterVideo } from './CharacterVideo.jsx';
import { StoryVideo } from './StoryVideo.jsx';

function AnimatedImage({ imageName = 'sample.svg' }) {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  const progress = frame / Math.max(1, durationInFrames - 1);
  const scale = interpolate(progress, [0, 1], [1, 1.14]);
  const x = interpolate(progress, [0, 1], [0, -2.5]);
  const y = interpolate(progress, [0, 1], [0, -1.5]);
  const opacity = interpolate(frame, [0, 12, durationInFrames - 12, durationInFrames], [0, 1, 1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  return (
    <AbsoluteFill style={{ backgroundColor: '#111827', overflow: 'hidden' }}>
      <Img
        src={staticFile(imageName)}
        style={{
          height: '100%',
          objectFit: 'cover',
          opacity,
          transform: `translate(${x}%, ${y}%) scale(${scale})`,
          width: '100%',
        }}
      />
      <AbsoluteFill
        style={{
          background: 'linear-gradient(180deg, rgba(0,0,0,0.05) 45%, rgba(0,0,0,0.65) 100%)',
        justifyContent: 'flex-end',
          padding: 64,
        }}
      >
        <div style={{ color: 'white', fontFamily: 'Arial, sans-serif', fontSize: 42, fontWeight: 700 }}>
          TG TAG image animation
        </div>
        <div style={{ color: '#e5e7eb', fontFamily: 'Arial, sans-serif', fontSize: 24, marginTop: 12 }}>
          Remotion zoom and pan test
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
}

export function RemotionRoot() {
  return (
    <>
      <Composition
        id="TGTagImageAnimation"
        component={AnimatedImage}
        defaultProps={{ imageName: 'sample.svg' }}
        durationInFrames={150}
        fps={30}
        height={720}
        width={1280}
      />
      {/* Prompt+image+audio character video. Duration/size are set per-job
          via calculateMetadata from inputProps (see remotion_video.py). */}
      <Composition
        id="CharacterVideo"
        component={CharacterVideo}
        defaultProps={{
          imageName: 'character.png',
          audioName: 'audio.mp3',
          cues: [],
          beats: [],
          background: '#10131c',
          captionStyle: 'karaoke',
        }}
        durationInFrames={30 * 10}
        fps={30}
        height={1920}
        width={1080}
        calculateMetadata={({ props }) => {
          const fps = props.fps || 30;
          const secs = props.durationSeconds || 10;
          return {
            durationInFrames: Math.max(1, Math.round(secs * fps)),
            fps,
            width: props.width || 1080,
            height: props.height || 1920,
          };
        }}
      />
      {/* /story multi-character story mode: background + characters +
          per-line pose swaps. Captions OFF by default. */}
      <Composition
        id="StoryVideo"
        component={StoryVideo}
        defaultProps={{
          audioName: 'audio.mp3',
          background: null,
          backgroundColor: '#141824',
          captionMode: 'none',
          scenes: [],
          lines: [],
        }}
        durationInFrames={30 * 10}
        fps={30}
        height={1920}
        width={1080}
        calculateMetadata={({ props }) => {
          const fps = props.fps || 30;
          const secs = props.durationSeconds || 10;
          return {
            durationInFrames: Math.max(1, Math.round(secs * fps)),
            fps,
            width: props.width || 1080,
            height: props.height || 1920,
          };
        }}
      />
    </>
  );
}
