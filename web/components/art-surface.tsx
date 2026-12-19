"use client";

import type { CSSProperties, PointerEvent, ReactNode } from "react";

export function ArtSurface({ children, className }: { children: ReactNode; className: string }) {
  function trackPointer(event: PointerEvent<HTMLDivElement>) {
    if (event.pointerType === "touch") return;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width;
    const y = (event.clientY - bounds.top) / bounds.height;
    const { style } = event.currentTarget;
    style.setProperty("--pointer-x", `${x * 100}%`);
    style.setProperty("--pointer-y", `${y * 100}%`);
    style.setProperty("--tilt-x", `${(y - .5) * -7}deg`);
    style.setProperty("--tilt-y", `${(x - .5) * 9}deg`);
  }

  function resetPointer(event: PointerEvent<HTMLDivElement>) {
    for (const property of ["--pointer-x", "--pointer-y", "--tilt-x", "--tilt-y"]) {
      event.currentTarget.style.removeProperty(property);
    }
  }

  return (
    <div className={`art-surface ${className}`} onPointerMove={trackPointer} onPointerLeave={resetPointer} aria-hidden="true">
      <div className="art-plane">{children}</div>
    </div>
  );
}

export function ArtParticles({ points }: { points: readonly (readonly [number, number])[] }) {
  return points.map(([x, y], index) => (
    <i className="art-particle" key={index} style={{
      "--left": `${x}%`, "--top": `${y}%`,
      "--delay": `${-index * .59}s`, "--duration": `${4 + index % 5}s`,
    } as CSSProperties}>.</i>
  ));
}
