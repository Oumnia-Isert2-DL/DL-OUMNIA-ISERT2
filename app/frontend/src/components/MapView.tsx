import { useRef, useState, type ReactNode } from "react";
import { Expand, Minus, Plus, Scan } from "lucide-react";

export function MapView({
  width,
  height,
  children,
  hover,
  select,
  label,
}: {
  width: number;
  height: number;
  children: ReactNode;
  label: string;
  hover?: (x: number, y: number) => void;
  select?: (x: number, y: number) => void;
}) {
  const root = useRef<HTMLDivElement>(null),
    layer = useRef<SVGGElement>(null);
  const [zoom, setZoom] = useState(1),
    [pos, pan] = useState([0, 0]);
  const drag = useRef<{
    x: number;
    y: number;
    px: number;
    py: number;
    distance: number;
  } | null>(null);
  function location(e: React.PointerEvent<SVGSVGElement>) {
    const matrix = layer.current?.getScreenCTM();
    return matrix
      ? new DOMPoint(e.clientX, e.clientY).matrixTransform(matrix.inverse())
      : new DOMPoint(-1, -1);
  }
  return (
    <div className="map-frame" ref={root}>
      <div className="map-tools">
        <button
          aria-label="Zoom out"
          onClick={() => setZoom(Math.max(0.5, zoom / 1.4))}
        >
          <Minus />
        </button>
        <span>{Math.round(zoom * 100)}%</span>
        <button
          aria-label="Zoom in"
          onClick={() => setZoom(Math.min(32, zoom * 1.4))}
        >
          <Plus />
        </button>
        <button
          aria-label="Fit to screen"
          onClick={() => {
            setZoom(1);
            pan([0, 0]);
          }}
        >
          <Scan />
        </button>
        <button
          aria-label="Fullscreen viewer"
          onClick={() =>
            document.fullscreenElement
              ? document.exitFullscreen()
              : root.current?.requestFullscreen()
          }
        >
          <Expand />
        </button>
      </div>
      <svg
        className="map-surface"
        role="img"
        aria-label={label}
        viewBox={`0 0 ${width} ${height}`}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = {
            x: e.clientX,
            y: e.clientY,
            px: pos[0],
            py: pos[1],
            distance: 0,
          };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (d) {
            const dx = e.clientX - d.x,
              dy = e.clientY - d.y;
            d.distance = Math.max(d.distance, Math.hypot(dx, dy));
            const s = e.currentTarget.getScreenCTM()?.a || 1;
            pan([d.px + dx / s, d.py + dy / s]);
          }
          const p = location(e);
          hover?.(p.x, p.y);
        }}
        onPointerLeave={() => hover?.(-1, -1)}
        onPointerCancel={() => (drag.current = null)}
        onPointerUp={(e) => {
          if (drag.current && drag.current.distance < 4) {
            const p = location(e);
            select?.(p.x, p.y);
          }
          drag.current = null;
        }}
      >
        <g
          ref={layer}
          transform={`translate(${pos[0] + (width * (1 - zoom)) / 2} ${pos[1] + (height * (1 - zoom)) / 2}) scale(${zoom})`}
        >
          {children}
        </g>
      </svg>
    </div>
  );
}
