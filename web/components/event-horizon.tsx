"use client";

import { useEffect, useRef } from "react";
import { ArtParticles, ArtSurface } from "./art-surface";

const columns = 100;
const rows = 39;
const ramp = " .,:;+=ox%#@";
const frameInterval = 1000 / 30;

function glow(distance: number, width: number) {
  return Math.exp(-((distance / width) ** 2));
}

function noise(column: number, row: number) {
  const sample = Math.sin(column * 12.9898 + row * 78.233) * 43758.5453;
  return sample - Math.floor(sample);
}

const cells = Array.from({ length: rows }, (_, row) =>
  Array.from({ length: columns }, (_, column) => {
      const x = (column - 50) * .049;
      const y = (row - 19) * .083;
      const horizontal = x * .966 - y * .259;
      const vertical = x * .259 + y * .966;
      const radius = Math.hypot(horizontal, (vertical + .10) * 1.05);
      const disk = Math.hypot(horizontal * .85, (vertical - .07) / .31);
      const texture = noise(column, row);
      if (radius < .71 && vertical < .16) return null;
      const lens = glow(radius - .78, .070) * (vertical < .06 ? .94 : .63);
      const halo = glow(radius - .97, .23) * (vertical < .08 ? .32 : .16);
      const rim = glow(radius - .895, .033) * (vertical < .08 ? .23 : .06);
      const diskEdge = glow(disk - 1.20, .128) * .45;
      const diskBody = glow(disk - 1.44, .49) * .64;
      const outerDisk = glow(disk - 1.94, .18) * .18;
      const streak = glow(vertical - .05, .045) * glow(Math.abs(horizontal) - 1.62, .73) * .31;
      return {
        lens, mist: halo + rim + diskEdge + outerDisk + streak,
        diskBody, texture: .61 + texture * .39,
        diskPhase: disk * 27 + Math.atan2((vertical - .07) / .31, horizontal * .85) * 3,
        diskSpeed: 1.5 + 1.65 / (0.6 + disk),
        rimPhase: Math.atan2(vertical, horizontal) * 3,
        star: texture > .989 && radius > 1.08 ? .17 : 0,
      };
  }),
);

function renderHorizon(seconds: number) {
  return cells.map((row) => row.map((cell) => {
    if (!cell) return " ";
    const current = .41 + .17 * Math.cos(cell.diskPhase - seconds * cell.diskSpeed);
    const rim = .90 + .09 * Math.sin(cell.rimPhase - seconds * 1.35);
    const light = (cell.lens * rim + cell.mist + cell.diskBody * current) * cell.texture + cell.star;
    return ramp[Math.min(ramp.length - 1, Math.floor(light * ramp.length))];
  }).join("").trimEnd()).join("\n");
}

const horizon = renderHorizon(0);
const particles = [
  [12, 56], [18, 75], [22, 24], [31, 31], [35, 83], [44, 13], [51, 76],
  [58, 17], [65, 35], [71, 66], [78, 16], [84, 70], [90, 32], [94, 43],
] as const;

export function EventHorizon({ compact = false }: { compact?: boolean }) {
  const glyphs = useRef<HTMLPreElement>(null);

  useEffect(() => {
    const node = glyphs.current;
    if (!node) return;
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0;
    let visible = false;
    let previous = 0;
    let accumulated = 0;
    let elapsed = 0;

    const draw = (now: number) => {
      if (previous === 0) previous = now;
      const delta = Math.min(now - previous, 100);
      previous = now;
      elapsed += delta / 1000;
      accumulated += delta;
      if (accumulated >= frameInterval) {
        accumulated %= frameInterval;
        node.textContent = renderHorizon(elapsed);
      }
      frame = requestAnimationFrame(draw);
    };

    const syncAnimation = () => {
      cancelAnimationFrame(frame);
      previous = 0;
      accumulated = 0;
      if (motion.matches) node.textContent = horizon;
      else if (visible) frame = requestAnimationFrame(draw);
    };

    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      syncAnimation();
    });
    observer.observe(node);
    motion.addEventListener("change", syncAnimation);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      motion.removeEventListener("change", syncAnimation);
    };
  }, []);

  return (
    <ArtSurface className={`horizon-art${compact ? " horizon-compact" : ""}`}>
      <pre ref={glyphs}>{horizon}</pre>
      {!compact && <ArtParticles points={particles} />}
    </ArtSurface>
  );
}
