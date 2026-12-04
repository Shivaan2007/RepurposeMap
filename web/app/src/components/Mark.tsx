/** The brand mark: a survey control point (a ring with a centre dot and tick marks), in the signal colour. */
export function Mark({ size = 28 }: { size?: number }) {
  return (
    <svg className="mark" width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <circle cx="16" cy="16" r="9" fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx="16" cy="16" r="2.6" fill="currentColor" />
      <path d="M16 1v6M16 25v6M1 16h6M25 16h6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

/** Faint contour lines behind the rail header. Decorative only: generated from a fixed formula, not from data. */
export function Contours() {
  const rings = 9;
  const paths: string[] = [];
  for (let ring = 1; ring <= rings; ring += 1) {
    const base = ring * 15;
    const points: string[] = [];
    const steps = 72;
    for (let step = 0; step <= steps; step += 1) {
      const angle = (step / steps) * Math.PI * 2;
      const wobble = 1 + 0.12 * Math.sin(angle * 3 + ring * 0.7) + 0.07 * Math.sin(angle * 5 - ring * 0.4);
      const radius = base * wobble;
      const x = 150 + radius * 1.35 * Math.cos(angle);
      const y = 70 + radius * 0.8 * Math.sin(angle);
      points.push(`${step === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`);
    }
    paths.push(points.join(" ") + " Z");
  }
  return (
    <svg className="contours" viewBox="0 0 300 140" preserveAspectRatio="xMidYMid slice" aria-hidden="true" focusable="false">
      {paths.map((d, index) => (
        <path key={index} d={d} fill="none" stroke="currentColor" strokeWidth="0.6" />
      ))}
    </svg>
  );
}
