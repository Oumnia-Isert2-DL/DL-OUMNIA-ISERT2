import { useEffect, useMemo, useState } from "react";
import { Grid2x2, ArrowRight, Download } from "lucide-react";
import { Card, PageTitle } from "../components/UI";
import { MapView } from "../components/MapView";
import { api, fmt, go, sceneURL, shortNames, type Status } from "../data";

const modes = [
  "weighted",
  "building",
  "vegetation",
  "paved",
  "combined",
] as const;
const labels = [
  "Weighted obstacle index",
  "Buildings",
  "Vegetation",
  "Paved surfaces",
  "Raw obstacle occupancy",
];
const categories = ["Low", "Moderate", "High", "Very high"];
const colors = ["#2776D2", "#28A65A", "#888F99"];
type Grid = {
  width: number;
  height: number;
  rows: number;
  cols: number;
  counts: number[][];
  totals: number[];
  histogram: number[];
  category_cells: number[];
  category_pixels: number[];
  highest: number;
  lowest: number;
  seconds: number;
  palette: number[][];
  settings: {
    wb: number;
    wv: number;
    wp: number;
    size: number;
    low: number;
    mid: number;
    high: number;
  };
};
const sum = (a: number[]) => a.reduce((x, y) => x + y, 0);
const percentage = (n: number, total: number) =>
  ((100 * n) / total).toFixed(2) + "%";
const fraction = (g: Grid, c: number[], mode: number) =>
  (mode === 0
    ? g.settings.wb * c[0] + g.settings.wv * c[1] + g.settings.wp * c[2]
    : mode === 4
      ? c[0] + c[1]
      : c[mode - 1]) / sum(c);
function id(i: number, g: Grid) {
  return "R" + (1 + Math.floor(i / g.cols)) + "C" + (1 + (i % g.cols));
}
function rgb(fr: number, stops: number[][]) {
  const p = Math.min(3, Math.max(0, fr * 3)),
    i = Math.min(2, Math.floor(p));
  return stops[i].map((v, k) =>
    Math.round(v + (stops[i + 1][k] - v) * (p - i)),
  );
}
function heat(g: Grid, mode: number) {
  const can = document.createElement("canvas");
  can.width = g.cols;
  can.height = g.rows;
  const ctx = can.getContext("2d")!,
    px = ctx.createImageData(can.width, can.height);
  g.counts.forEach((c, i) =>
    px.data.set([...rgb(fraction(g, c, mode), g.palette), 255], 4 * i),
  );
  ctx.putImageData(px, 0, 0);
  return can.toDataURL();
}
function category(g: Grid, c: number[]) {
  const f = 100 * fraction(g, c, 0);
  return [g.settings.low, g.settings.mid, g.settings.high].filter((t) => f >= t)
    .length;
}
function Distribution({ counts }: { counts: number[] }) {
  return (
    <div className="stackbar">
      {counts.map((v, i) => (
        <i
          title={shortNames[i] + " " + percentage(v, sum(counts))}
          key={i}
          style={{ width: percentage(v, sum(counts)), background: colors[i] }}
        />
      ))}
    </div>
  );
}

export function Density({ state }: { state: Status | null }) {
  if (!state?.result || state.stage !== "complete")
    return (
      <>
        <PageTitle
          title="Obstacle density"
          detail="Grid analysis of predicted two-dimensional occupancy"
        />
        <div className="density-empty">
          <Grid2x2 size={40} />
          <h2>Segment an image to inspect its zones</h2>
          <p>The grid uses your active full-resolution prediction.</p>
          <button className="primary" onClick={() => go("Segmentation")}>
            Open segmentation <ArrowRight size={16} />
          </button>
        </div>
      </>
    );
  return <ActiveDensity key={state.image.id} state={state} />;
}
function ActiveDensity({ state }: { state: Status }) {
  const [weights, setWeights] = useState([1, 0.4, 0]);
  const im = state.image,
    base = sceneURL(im.id),
    [size, changeSize] = useState(
      String(Math.min(64, Math.max(8, Math.min(im.width, im.height)))),
    ),
    [threshold, setThreshold] = useState(["25", "50", "75"]);
  const [g, setG] = useState<Grid | null>(null),
    [error, fail] = useState(""),
    [busy, wait] = useState(false),
    [mode, setMode] = useState(0),
    [layer, setLayer] = useState("Overlay"),
    [opacity, alpha] = useState(0.65),
    [lines, line] = useState(true),
    [lineOpacity, lineAlpha] = useState(0.35);
  const [selected, select] = useState(0),
    [hover, point] = useState(-1),
    [filter, setFilter] = useState("All"),
    [sort, setSort] = useState("Cell order"),
    [page, paginate] = useState(0);
  const valid =
    Number.isInteger(+size) &&
    +size >= 8 &&
    +size <= 1024 &&
    +threshold[0] > 0 &&
    +threshold[1] > +threshold[0] &&
    +threshold[2] > +threshold[1] &&
    +threshold[2] < 100;
  const query = new URLSearchParams({
    size,
    wb: String(weights[0]),
    wv: String(weights[1]),
    wp: String(weights[2]),
    low: threshold[0],
    mid: threshold[1],
    high: threshold[2],
  }).toString();
  useEffect(() => {
    let current = true;
    wait(valid);
    fail("");
    if (!valid) {
      setG(null);
      return;
    }
    const timer = setTimeout(
      () =>
        api<Grid>("scenes/" + im.id + "/density?" + query)
          .then((data) => {
            if (current) {
              setG(data);
              select(0);
              point(-1);
              paginate(0);
              wait(false);
            }
          })
          .catch((e) => {
            if (current) {
              fail(e.message);
              setG(null);
              wait(false);
            }
          }),
      140,
    );
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [query, valid, im.id]);
  const raster = useMemo(() => (g ? heat(g, mode) : ""), [g, mode]);
  const order = useMemo(() => {
    if (!g) return [];
    const arr = g.counts
      .map((_, i) => i)
      .filter(
        (i) =>
          filter === "All" || categories[category(g, g.counts[i])] === filter,
      );
    if (sort !== "Cell order")
      arr.sort(
        (a, b) =>
          (fraction(g, g.counts[a], mode) - fraction(g, g.counts[b], mode)) *
          (sort === "Highest first" ? -1 : 1),
      );
    return arr;
  }, [g, filter, sort, mode]);
  const pick = (x: number, y: number) =>
    g && x >= 0 && y >= 0 && x < g.width && y < g.height
      ? Math.floor(y / g.settings.size) * g.cols +
        Math.floor(x / g.settings.size)
      : -1;
  const c = g?.counts[selected],
    sz = g?.settings.size || 64,
    x = g ? (selected % g.cols) * sz : 0,
    y = g ? Math.floor(selected / g.cols) * sz : 0,
    w = Math.min(sz, im.width - x),
    h = Math.min(sz, im.height - y);
  const exports = base + "/density/",
    settings =
      "?" +
      query +
      "&mode=" +
      modes[mode] +
      "&opacity=" +
      opacity +
      "&lines=" +
      lines +
      "&line_opacity=" +
      lineOpacity;
  return (
    <>
      <PageTitle
        title="Obstacle density"
        detail={
          im.filename +
          " · " +
          im.width +
          " × " +
          im.height +
          " px · V2.1 prediction"
        }
      />
      <div className="controls">
        <label>
          Grid size (px)
          <input
            aria-label="Grid size"
            type="number"
            min="8"
            max="1024"
            list="sizes"
            value={size}
            onChange={(e) => changeSize(e.target.value)}
          />
          <datalist id="sizes">
            {[16, 32, 64, 128, 256].map((v) => (
              <option key={v}>{v}</option>
            ))}
          </datalist>
        </label>
        <label>
          Preset
          <select
            aria-label="Grid preset"
            value={[16, 32, 64, 128, 256].includes(+size) ? size : "custom"}
            onChange={(e) => {
              if (e.target.value !== "custom") changeSize(e.target.value);
            }}
          >
            <option value="custom">Custom</option>
            {[16, 32, 64, 128, 256].map((v) => (
              <option key={v} value={v}>
                {v} × {v}
              </option>
            ))}
          </select>
        </label>
        <label>
          Density metric
          <select value={mode} onChange={(e) => setMode(+e.target.value)}>
            {labels.map((s, i) => (
              <option key={s} value={i}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label>
          Map layer
          <select value={layer} onChange={(e) => setLayer(e.target.value)}>
            {["Overlay", "Heatmap", "Original RGB", "Semantic mask"].map(
              (s) => (
                <option key={s}>{s}</option>
              ),
            )}
          </select>
        </label>
        <div
          className="thresholds"
          title="Descriptive category boundaries in percent"
        >
          <small>Index thresholds (%)</small>
          <div>
            {threshold.map((v, i) => (
              <input
                key={i}
                type="number"
                aria-label={"Threshold " + (i + 1)}
                value={v}
                onChange={(e) =>
                  setThreshold(
                    threshold.map((t, j) => (j === i ? e.target.value : t)),
                  )
                }
              />
            ))}
          </div>
        </div>
      </div>
      <div className="controls weights">
        <strong>Heuristic coefficients</strong>
        {shortNames.map((name, i) => (
          <label key={name}>
            {name} · {weights[i].toFixed(2)}
            <input
              type="range"
              aria-label={name + " coefficient"}
              min={i === 2 ? 0 : weights[i + 1]}
              max={i === 0 ? 1 : weights[i - 1]}
              step=".05"
              value={weights[i]}
              onChange={(e) =>
                setWeights(
                  weights.map((v, j) => (i === j ? Number(e.target.value) : v)),
                )
              }
            />
          </label>
        ))}
        <button onClick={() => setWeights([1, 0.4, 0])}>
          Reset coefficients
        </button>
        <button onClick={() => go("Line of Sight")}>
          Analyze line of sight →
        </button>
      </div>
      {!valid && (
        <p role="alert">
          Use a grid size of 8–1024 px and three increasing thresholds between 0
          and 100%.
        </p>
      )}
      {error && <p role="alert">{error}</p>}
      {busy && <p role="status">Calculating grid…</p>}
      {g && c && !busy && valid && (
        <>
          <div className="kpi-strip">
            {[
              ["Grid cells", fmt(g.counts.length)],
              ...labels.map((s, i) => [
                s,
                percentage(fraction(g, g.totals, i), 1),
              ]),
              [
                "Highest",
                id(g.highest, g) +
                  " · " +
                  percentage(fraction(g, g.counts[g.highest], 0), 1),
              ],
              [
                "Lowest",
                id(g.lowest, g) +
                  " · " +
                  percentage(fraction(g, g.counts[g.lowest], 0), 1),
              ],
            ].map(([k, v]) => (
              <div key={k}>
                <small>{k}</small>
                <strong>{v}</strong>
              </div>
            ))}
          </div>
          <div className="geo-layout">
            <Card
              title="Density map"
              detail={
                hover < 0
                  ? "Click a cell to inspect its composition."
                  : id(hover, g) +
                    " · " +
                    labels[mode] +
                    " " +
                    percentage(fraction(g, g.counts[hover], mode), 1)
              }
            >
              <MapView
                width={im.width}
                height={im.height}
                label="Interactive density map"
                hover={(x, y) => point(pick(x, y))}
                select={(x, y) => {
                  const i = pick(x, y);
                  if (i >= 0) select(i);
                }}
              >
                <defs>
                  <clipPath id="map-edges">
                    <rect width={im.width} height={im.height} />
                  </clipPath>
                  <pattern
                    id="grid-lines"
                    width={sz}
                    height={sz}
                    patternUnits="userSpaceOnUse"
                  >
                    <path
                      d={`M0 ${sz} V0 H${sz}`}
                      fill="none"
                      stroke="white"
                      strokeWidth={1.5}
                    />
                  </pattern>
                </defs>
                <g clipPath="url(#map-edges)">
                  {(layer === "Original RGB" || layer === "Overlay") && (
                    <image
                      href={base + "/original"}
                      width={im.width}
                      height={im.height}
                    />
                  )}
                  {layer === "Semantic mask" && (
                    <image
                      className="pixel"
                      href={base + "/exports/color?download=false"}
                      width={im.width}
                      height={im.height}
                    />
                  )}
                  {(layer === "Heatmap" || layer === "Overlay") && (
                    <image
                      className="pixel"
                      href={raster}
                      width={g.cols * sz}
                      height={g.rows * sz}
                      preserveAspectRatio="none"
                      opacity={layer === "Overlay" ? opacity : 1}
                    />
                  )}
                  {lines && (
                    <rect
                      width={im.width}
                      height={im.height}
                      fill="url(#grid-lines)"
                      opacity={lineOpacity}
                    />
                  )}
                  {hover >= 0 && (
                    <rect
                      x={(hover % g.cols) * sz}
                      y={Math.floor(hover / g.cols) * sz}
                      width={sz}
                      height={sz}
                      fill="#fff"
                      opacity=".12"
                    >
                      <title>
                        {id(hover, g) +
                          " · " +
                          labels[mode] +
                          " " +
                          percentage(fraction(g, g.counts[hover], mode), 1)}
                      </title>
                    </rect>
                  )}
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill="none"
                    stroke="#fff"
                    strokeWidth="3"
                    vectorEffect="non-scaling-stroke"
                  />
                </g>
              </MapView>
              <div className="scale">
                <div />
                <span>0%</span>
                <span>25%</span>
                <span>50%</span>
                <span>75%</span>
                <span>100%</span>
              </div>
              <div className="controls small">
                <label>
                  Heatmap opacity
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step=".05"
                    value={opacity}
                    onChange={(e) => alpha(+e.target.value)}
                  />
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={lines}
                    onChange={(e) => line(e.target.checked)}
                  />{" "}
                  Grid lines
                </label>
                <label>
                  Line opacity
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step=".05"
                    value={lineOpacity}
                    onChange={(e) => lineAlpha(+e.target.value)}
                  />
                </label>
              </div>
            </Card>
            <Card
              title={"Selected zone · " + id(selected, g)}
              detail={`Row ${1 + Math.floor(selected / g.cols)} · Column ${1 + (selected % g.cols)}`}
            >
              <strong className="big">
                {percentage(fraction(g, c, 0), 1)}
              </strong>
              <p>Weighted index · {categories[category(g, c)]}</p>
              <Distribution counts={c} />
              <table>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Pixels</th>
                    <th>Share</th>
                  </tr>
                </thead>
                <tbody>
                  {c.map((n, i) => (
                    <tr key={i}>
                      <td>{shortNames[i]}</td>
                      <td>{fmt(n)}</td>
                      <td>{percentage(n, sum(c))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <dl className="details">
                <dt>Bounds [start, end)</dt>
                <dd>
                  x [{x}, {x + w}) · y [{y}, {y + h})
                </dd>
                <dt>Dimensions</dt>
                <dd>
                  {w} × {h} px
                </dd>
                <dt>Actual pixels</dt>
                <dd>{fmt(sum(c))}</dd>
              </dl>
            </Card>
          </div>
          <div className="columns">
            <Card
              title="Weighted index histogram"
              detail="Cell counts in ten percentage bands"
            >
              <div className="histogram">
                {g.histogram.map((n, i) => (
                  <div
                    key={i}
                    title={`${i * 10}–${(i + 1) * 10}% · ${n} cells`}
                  >
                    <small>{n}</small>
                    <i
                      style={{
                        height:
                          Math.max(1, (100 * n) / Math.max(...g.histogram)) +
                          "px",
                        background: "rgb(" + rgb(i / 9, g.palette) + ")",
                      }}
                    />
                    <small>{i * 10}%</small>
                  </div>
                ))}
              </div>
              <Distribution counts={g.totals} />
              <small>Image composition · buildings / vegetation / paved</small>
            </Card>
            <Card
              title="Density categories"
              detail="Cell counts and area-weighted pixel shares"
            >
              <table>
                <thead>
                  <tr>
                    <th>Category</th>
                    <th>Cells</th>
                    <th>Pixels</th>
                    <th>Share</th>
                  </tr>
                </thead>
                <tbody>
                  {categories.map((s, i) => (
                    <tr key={s}>
                      <td>{s}</td>
                      <td>{fmt(g.category_cells[i])}</td>
                      <td>{fmt(g.category_pixels[i])}</td>
                      <td>
                        {percentage(g.category_pixels[i], im.width * im.height)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          </div>
          <Card
            title="Grid-cell statistics"
            tools={
              <div className="links">
                <select
                  aria-label="Category filter"
                  value={filter}
                  onChange={(e) => {
                    setFilter(e.target.value);
                    paginate(0);
                  }}
                >
                  {["All", ...categories].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
                <select
                  aria-label="Sort cells"
                  value={sort}
                  onChange={(e) => {
                    setSort(e.target.value);
                    paginate(0);
                  }}
                >
                  {["Cell order", "Highest first", "Lowest first"].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </div>
            }
          >
            <table>
              <thead>
                <tr>
                  {[
                    "Cell",
                    "Pixels",
                    "Buildings",
                    "Vegetation",
                    "Paved",
                    "Raw occupancy",
                    "Weighted index",
                    "Category",
                  ].map((s) => (
                    <th key={s}>{s}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {order.slice(page * 10, page * 10 + 10).map((i) => (
                  <tr key={i}>
                    <td>
                      <button onClick={() => select(i)}>{id(i, g)}</button>
                    </td>
                    <td>{fmt(sum(g.counts[i]))}</td>
                    {[1, 2, 3, 4, 0].map((m) => (
                      <td key={m}>
                        {percentage(fraction(g, g.counts[i], m), 1)}
                      </td>
                    ))}
                    <td>{categories[category(g, g.counts[i])]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="links">
              <button disabled={!page} onClick={() => paginate(page - 1)}>
                Previous
              </button>
              <span>
                {fmt(order.length)} cells · Page {page + 1}
              </span>
              <button
                disabled={(page + 1) * 10 >= order.length}
                onClick={() => paginate(page + 1)}
              >
                Next
              </button>
            </div>
          </Card>
          <Card
            title="Export analysis"
            detail="Native-resolution rasters and reproducible grid statistics"
          >
            <div className="links exports">
              {[...modes, "overlay", "csv", "json", "zip"].map((k, i) => (
                <a key={k} href={exports + k + settings} download>
                  <Download size={13} />
                  {i < modes.length
                    ? labels[i] + " PNG"
                    : k === "overlay"
                      ? "Overlay PNG"
                      : k.toUpperCase()}
                </a>
              ))}
            </div>
          </Card>
          <p className="muted">
            The index uses heuristic coefficients. Vegetation merges grass and
            trees. Raw occupancy counts buildings and vegetation equally.
            Category thresholds are descriptive. Radio propagation and physical
            area require independent measurements.
          </p>
        </>
      )}
    </>
  );
}
