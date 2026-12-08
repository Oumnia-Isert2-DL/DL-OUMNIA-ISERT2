import { useEffect, useRef, useState } from "react";
import { Maximize2, Minimize2, Minus, Plus, RotateCcw } from "lucide-react";
import { sceneURL, shortNames, type ImageInfo, type Science } from "../data";

type Mode = "Compare" | "Original" | "Mask" | "Overlay";
export function Inspector({
  image,
  data,
  opacity,
  setOpacity,
  visible,
  setVisible,
}: {
  image: ImageInfo;
  data: Science;
  opacity: number;
  setOpacity: (v: number) => void;
  visible: number;
  setVisible: (v: number) => void;
}) {
  const [mode, setMode] = useState<Mode>("Compare"),
    [full, setFull] = useState(false),
    [scale, zoom] = useState(1),
    [pos, pan] = useState({ x: 0, y: 0 });
  const [indices, setIndices] = useState<Uint8ClampedArray>(),
    [err, setErr] = useState("");
  const surfaces = useRef<(HTMLCanvasElement | null)[]>([]),
    drag = useRef<{ x: number; y: number; px: number; py: number } | null>(
      null,
    );
  const base = sceneURL(image.id),
    kinds = mode === "Compare" ? ["Original", "Overlay"] : [mode];
  const pane = useRef<HTMLDivElement>(null);
  const native = () => {
    if (pane.current) {
      const { width, height } = pane.current.getBoundingClientRect();
      zoom(
        1 / Math.min((width - 2) / image.width, (height - 2) / image.height),
      );
      pan({ x: 0, y: 0 });
    }
  };
  const reset = () => {
    zoom(1);
    pan({ x: 0, y: 0 });
  };
  useEffect(() => {
    let live = true;
    const im = new Image();
    im.onload = () => {
      if (!live) return;
      const c = document.createElement("canvas");
      c.width = image.width;
      c.height = image.height;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(im, 0, 0);
      const rgba = ctx.getImageData(0, 0, c.width, c.height).data;
      const ids = new Uint8ClampedArray(c.width * c.height);
      for (let i = 0; i < ids.length; i++) ids[i] = rgba[i * 4];
      setIndices(ids);
    };
    im.onerror = () => {
      if (live) setErr("The prediction layer could not be loaded.");
    };
    im.src = base + "/exports/raw?download=false";
    return () => {
      live = false;
    };
  }, [base, image.width, image.height]);
  useEffect(() => {
    if (!indices) return;
    const colors = data.contract.target_colors.map((hex) =>
      [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16)),
    );
    for (const canvas of surfaces.current) {
      if (!canvas) continue;
      const ctx = canvas.getContext("2d")!,
        buf = ctx.createImageData(image.width, image.height);
      for (let i = 0; i < indices.length; i++) {
        const k = indices[i],
          col = colors[k];
        buf.data[4 * i] = col[0];
        buf.data[4 * i + 1] = col[1];
        buf.data[4 * i + 2] = col[2];
        buf.data[4 * i + 3] = visible & (1 << k) ? 255 : 0;
      }
      ctx.putImageData(buf, 0, 0);
    }
  }, [indices, visible, mode, full, data, image.width, image.height]);
  useEffect(() => {
    if (!full) return;
    const fn = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFull(false);
    };
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, [full]);
  return (
    <section
      className={"card inspector " + (full ? "expanded" : "")}
      aria-label="Result inspector"
    >
      <div className="card-head">
        <div>
          <h2>Result inspector</h2>
          <p>Drag to pan both views together.</p>
        </div>
        <button
          className="icon-btn"
          aria-label={full ? "Exit full size" : "Full-size inspection"}
          onClick={() => setFull(!full)}
        >
          {full ? <Minimize2 /> : <Maximize2 />}
        </button>
      </div>
      <div className="inspect-tools">
        <div className="segmented">
          {(["Compare", "Original", "Mask", "Overlay"] as Mode[]).map((m) => (
            <button
              aria-pressed={mode === m}
              key={m}
              onClick={() => setMode(m)}
            >
              {m}
            </button>
          ))}
        </div>
        <div className="zoom">
          <button
            aria-label="Zoom out"
            onClick={() => zoom(Math.max(0.5, scale / 1.5))}
          >
            <Minus />
          </button>
          <span>{Math.round(scale * 100)}%</span>
          <button
            aria-label="Zoom in"
            onClick={() => zoom(Math.min(16, scale * 1.5))}
          >
            <Plus />
          </button>
          <button onClick={native} aria-label="Native pixel size">
            1:1
          </button>
          <button aria-label="Reset view" onClick={reset}>
            <RotateCcw />
          </button>
        </div>
      </div>
      {err && <p className="error">{err}</p>}
      <div
        className="view-grid"
        style={{
          gridTemplateColumns: "repeat(" + kinds.length + ",minmax(0,1fr))",
        }}
      >
        {kinds.map((kind, j) => (
          <div
            ref={j === 0 ? pane : undefined}
            className="viewport"
            key={kind}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              drag.current = {
                x: e.clientX,
                y: e.clientY,
                px: pos.x,
                py: pos.y,
              };
            }}
            onPointerMove={(e) => {
              const v = drag.current;
              if (v)
                pan({ x: v.px + e.clientX - v.x, y: v.py + e.clientY - v.y });
            }}
            onPointerUp={() => (drag.current = null)}
            onPointerCancel={() => (drag.current = null)}
          >
            <div
              className="view-layers"
              style={{
                transform:
                  "translate(" +
                  pos.x +
                  "px," +
                  pos.y +
                  "px) scale(" +
                  scale +
                  ")",
              }}
            >
              {kind !== "Mask" && (
                <img
                  draggable={false}
                  alt={kind + " raster"}
                  src={base + "/original"}
                />
              )}
              {kind !== "Original" && (
                <canvas
                  ref={(el) => {
                    surfaces.current[j] = el;
                  }}
                  width={image.width}
                  height={image.height}
                  style={{ opacity: kind === "Overlay" ? opacity : 1 }}
                  aria-label="Semantic prediction"
                />
              )}
            </div>
            <span className="view-label">{kind}</span>
          </div>
        ))}
      </div>
      <div className="layer-tools">
        <div className="class-toggles">
          {shortNames.map((k, i) => (
            <label key={k}>
              <input
                type="checkbox"
                checked={!!(visible & (1 << i))}
                onChange={() => setVisible(visible ^ (1 << i))}
              />
              <i style={{ background: data.contract.target_colors[i] }} />
              {k}
            </label>
          ))}
        </div>
        <label>
          Opacity{" "}
          <input
            aria-label="Overlay opacity"
            type="range"
            min="0"
            max="1"
            step=".05"
            value={opacity}
            onChange={(e) => setOpacity(+e.target.value)}
          />
          {Math.round(opacity * 100)}%
        </label>
      </div>
    </section>
  );
}
