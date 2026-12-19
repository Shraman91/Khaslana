import { ArtParticles, ArtSurface } from "./art-surface";
import { creation } from "./creation-ascii";

const seam = 60;
const lines = creation.split("\n");
const leftHand = lines.map((line) => line.slice(0, seam)).join("\n");
const rightHand = lines.map((line) => " ".repeat(seam) + line.slice(seam)).join("\n");
const sparks = [[34, 26], [43, 72], [47, 37], [51, 59], [54, 31], [59, 53], [67, 74], [78, 23]] as const;

export function CreationArt() {
  return (
    <div className="creation-art">
      <ArtSurface className="creation-stage">
        <pre className="creation-hand creation-hand-left">{leftHand}</pre>
        <pre className="creation-hand creation-hand-right">{rightHand}</pre>
        <ArtParticles points={sparks} />
        <span className="creation-spark">+</span>
      </ArtSurface>
    </div>
  );
}
