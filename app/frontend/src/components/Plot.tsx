import { useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Expand, Download, ZoomIn } from "lucide-react";
export type Row = Record<string, number | string | null | undefined>;
export type Series = { key: string; name: string; color: string };
export const tones = [
  "var(--plot-0, #6599ff)",
  "var(--plot-1, #52cbb8)",
  "var(--plot-2, #c7a0ff)",
  "var(--plot-3, #ffb768)",
  "var(--plot-4, #e785a5)",
  "var(--plot-5, #b7d96a)",
];
export function saveBlob(name: string, blob: Blob) {
  const a = document.createElement("a"),
    u = URL.createObjectURL(blob);
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 1000);
}
export function csvDownload(name: string, rows: Row[], keys: string[]) {
  const quote = (v: unknown) =>
    '"' + String(v ?? "").replaceAll('"', '""') + '"';
  saveBlob(
    name + ".csv",
    new Blob(
      [
        [keys, ...rows.map((r) => keys.map((k) => r[k]))]
          .map((a) => a.map(quote).join(","))
          .join("\r\n"),
      ],
      { type: "text/csv;charset=utf-8" },
    ),
  );
}
export function Plot({
  title,
  note,
  rows,
  x,
  series,
  kind = "line",
  marker,
  lr = false,
  log = false,
  unit = "",
  sync,
  onPick,
}: {
  title: string;
  note?: string;
  rows: Row[];
  x: string;
  series: Series[];
  kind?: "line" | "bar";
  marker?: number;
  lr?: boolean;
  log?: boolean;
  unit?: string;
  sync?: string;
  onPick?: (s: string) => void;
}) {
  const el = useRef<HTMLElement>(null),
    [hidden, hide] = useState<string[]>([]),
    [zoom, setZoom] = useState(false);
  const shown = series.filter((s) => !hidden.includes(s.key)),
    filename = title.toLowerCase().replace(/[^a-z0-9]+/g, "-");
  function svgDownload() {
    const original = el.current?.querySelector("svg.recharts-surface");
    if (!original) return;
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    const plot = original.cloneNode(true) as SVGSVGElement;
    const bounds = original.getBoundingClientRect();
    const width = Math.max(320, Math.ceil(bounds.width)),
      height = Math.ceil(bounds.height);
    const columns = Math.max(1, Math.floor(width / 160));
    const totalHeight = height + 62 + Math.ceil(shown.length / columns) * 22;
    svg.setAttribute("viewBox", `0 0 ${width} ${totalHeight}`);
    svg.setAttribute("width", String(width));
    svg.setAttribute("height", String(totalHeight));
    svg.style.fontFamily = "Arial,sans-serif";
    svg.style.fontSize = "12px";
    const background = document.createElementNS(ns, "rect");
    background.setAttribute("width", "100%");
    background.setAttribute("height", "100%");
    background.setAttribute("fill", "#152132");
    svg.append(background);
    function label(text: string, x: number, y: number, color: string) {
      const node = document.createElementNS(ns, "text");
      node.textContent = text;
      node.setAttribute("fill", color);
      node.setAttribute("x", String(x));
      node.setAttribute("y", String(y));
      svg.append(node);
    }
    label(title, 12, 20, "#edf4ff");
    if (note) label(note, 12, 38, "#afc2d8");
    plot.setAttribute("y", "45");
    plot.setAttribute("width", String(width));
    plot.setAttribute("height", String(height));
    svg.append(plot);
    shown.forEach((line, i) =>
      label(
        line.name,
        12 + (i % columns) * 160,
        height + 62 + Math.floor(i / columns) * 22,
        line.color,
      ),
    );
    saveBlob(
      filename + ".svg",
      new Blob([new XMLSerializer().serializeToString(svg)], {
        type: "image/svg+xml",
      }),
    );
  }
  const chartProps = {
    data: rows,
    margin: { top: 22, right: 20, bottom: 4, left: 5 },
    syncId: sync,
    syncMethod: "value" as const,
    onClick: (s: { activeLabel?: string | number }) =>
      s.activeLabel != null && onPick?.(String(s.activeLabel)),
  };
  const axes = (
    <>
      <CartesianGrid
        stroke="var(--grid, #2a3b51)"
        strokeDasharray="3 5"
        vertical={false}
      />
      <XAxis
        dataKey={x}
        stroke="var(--axis, #a1b2c9)"
        tick={{ fontSize: 10 }}
        minTickGap={12}
      />
      <YAxis
        width={lr ? 68 : 49}
        stroke="var(--axis, #a1b2c9)"
        tick={{ fontSize: 10 }}
        scale={log ? "log" : "auto"}
        domain={
          log
            ? ["auto", "auto"]
            : kind === "bar"
              ? [0, "auto"]
              : ["auto", "auto"]
        }
        tickFormatter={(v) =>
          lr
            ? Number(v).toExponential(0)
            : Number(v).toLocaleString("en-US", { maximumFractionDigits: 2 }) +
              unit
        }
      />
      <Tooltip
        contentStyle={{
          background: "var(--surface, #101c2b)",
          border: "1px solid #39516e",
          borderRadius: 6,
          fontSize: 12,
        }}
        labelFormatter={(v, p) =>
          x === "epoch"
            ? "Epoch " + v + " · " + (p?.[0]?.payload.source || "Recorded")
            : String(v)
        }
        formatter={(v) =>
          typeof v === "number"
            ? lr
              ? v.toExponential(4)
              : v.toLocaleString("en-US", { maximumFractionDigits: 5 }) + unit
            : String(v)
        }
      />
    </>
  );
  return (
    <section className="card plot" ref={el}>
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          {note && <p>{note}</p>}
        </div>
        <div className="chart-actions">
          <button
            title="Zoom chart"
            aria-pressed={zoom}
            onClick={() => setZoom(!zoom)}
          >
            <ZoomIn />
          </button>
          <button
            title="Fullscreen chart"
            onClick={() =>
              document.fullscreenElement
                ? document.exitFullscreen()
                : el.current?.requestFullscreen()
            }
          >
            <Expand />
          </button>
          <button title="Export chart SVG" onClick={svgDownload}>
            <Download />
            SVG
          </button>
          <button
            title="Export filtered CSV"
            onClick={() =>
              csvDownload(filename, rows, [
                x,
                ...shown.map((s) => s.key),
                ...(rows.some((r) => r.source) ? ["source"] : []),
              ])
            }
          >
            CSV
          </button>
        </div>
      </div>
      <div className="plot-scroll">
        <div className={"plot-body" + (zoom ? " zoomed" : "")}>
          <ResponsiveContainer width="100%" height="100%">
            {kind === "bar" ? (
              <BarChart {...chartProps}>
                {axes}
                {shown.map((s) => (
                  <Bar
                    key={s.key}
                    dataKey={s.key}
                    name={s.name}
                    fill={s.color}
                    radius={[3, 3, 0, 0]}
                    maxBarSize={48}
                    isAnimationActive={false}
                  />
                ))}
              </BarChart>
            ) : (
              <LineChart {...chartProps}>
                {axes}
                {lr && rows.some((r) => Number(r.epoch) <= 3) && (
                  <ReferenceArea
                    x1={Number(rows[0]?.epoch)}
                    x2={Math.min(3, Number(rows.at(-1)?.epoch))}
                    fill="#8273d1"
                    fillOpacity={0.22}
                  />
                )}
                {lr && rows.some((r) => r.epoch === 35) && (
                  <ReferenceLine
                    x={35}
                    stroke="var(--axis, #a5a9c6)"
                    strokeDasharray="2 4"
                    label={{
                      value: "Scheduled",
                      fill: "var(--axis, #c3c8dc)",
                      position: "insideTopLeft",
                      fontSize: 10,
                    }}
                  />
                )}
                {marker && rows.some((r) => r.epoch === marker) && (
                  <ReferenceLine
                    x={marker}
                    stroke="var(--marker, #ffcf82)"
                    strokeDasharray="3 3"
                    label={{
                      value: "Selected " + marker,
                      fill: "var(--marker, #ffcf82)",
                      position: "insideTopRight",
                      fontSize: 10,
                    }}
                  />
                )}
                {shown.map((s) => (
                  <Line
                    key={s.key}
                    type="linear"
                    dataKey={s.key}
                    name={s.name}
                    stroke={s.color}
                    strokeWidth={2}
                    dot={{ r: 2, strokeWidth: 0, fill: s.color }}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            )}
          </ResponsiveContainer>
        </div>
      </div>
      <div className="series-keys">
        {series.map((s) => (
          <button
            key={s.key}
            aria-pressed={!hidden.includes(s.key)}
            onClick={() =>
              hide(
                hidden.includes(s.key)
                  ? hidden.filter((k) => k !== s.key)
                  : [...hidden, s.key],
              )
            }
          >
            <i style={{ background: s.color }} />
            {s.name}
          </button>
        ))}
      </div>
    </section>
  );
}
