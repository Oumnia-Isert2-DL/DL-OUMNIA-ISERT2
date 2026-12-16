import { useState } from "react";
import { Card, PageTitle } from "../components/UI";
import {
  Plot,
  tones,
  type Row,
  type Series,
  csvDownload,
} from "../components/Plot";
import { pct, fmt, shortNames, type Science } from "../data";
const series = (keys: string[], names: string[]): Series[] =>
  keys.map((key, i) => ({ key, name: names[i], color: tones[i] }));
const rates = series(
  [
    "encoder_1_decay",
    "encoder_2_decay",
    "encoder_3_decay",
    "encoder_4_decay",
    "encoder_5_decay",
    "decoder_head_decay",
  ],
  [
    "Encoder E1",
    "Encoder E2",
    "Encoder E3",
    "Encoder E4",
    "Encoder E5",
    "Decoder + head",
  ],
);
export function Analytics({ data: d }: { data: Science }) {
  const [from, F] = useState(1),
    [to, T] = useState(40),
    [log, Y] = useState(true),
    [scene, S] = useState("All scenes"),
    [version, V] = useState("v2.1"),
    [unit, U] = useState("Row %"),
    [cell, C] = useState([0, 0]);
  const a = d.reports.v1,
    b = d.reports["v2.1"],
    r = d.reports[version];
  const population = (r: typeof a) =>
    scene === "All scenes" ? r : r.per_scene[scene];
  const mx = population(r).confusion_gt_rows_pred_cols;
  const range = (r: { epoch: number | string | null | undefined }) =>
    Number(r.epoch) >= from && Number(r.epoch) <= to;
  const history: Row[] = d.history
    .filter(range)
    .map(({ epoch, source, train_loss, val_loss, val_miou }) => ({
      epoch,
      source,
      train_loss,
      val_loss,
      miou: val_miou == null ? null : val_miou * 100,
    }));
  const comparison: Row[] = ["Mean IoU", "Accuracy", ...shortNames].map(
    (metric, i) => {
      const vals = (r: typeof a) => {
        const p = population(r);
        return [
          p.miou,
          p.pixel_accuracy,
          ...d.contract.target_classes.map((c) => p.iou[c]),
        ][i];
      };
      const x = vals(a),
        y = vals(b);
      return {
        metric,
        V1: x == null ? null : 100 * x,
        "V2.1": y == null ? null : 100 * y,
      };
    },
  );
  return (
    <>
      <PageTitle
        title="Analytics"
        detail="V2.1 training and held-out Potsdam evaluation"
      />
      <div className="kpi-strip">
        {[
          ["Test mIoU", pct(b.miou, 4)],
          ["Test pixel accuracy", pct(b.pixel_accuracy, 4)],
          ["Best Validation mIoU", pct(b.validation_miou, 4)],
          ["Selected epoch", b.epoch],
          ["Test gain over V1", ((b.miou - a.miou) * 100).toFixed(4) + " pp"],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <strong>{v}</strong>
          </div>
        ))}
      </div>
      <div className="controls">
        <label>
          First epoch
          <input
            type="number"
            min={1}
            max={to}
            value={from}
            onChange={(e) => F(Math.max(1, Math.min(to, +e.target.value)))}
          />
        </label>
        <label>
          Last epoch
          <input
            type="number"
            min={from}
            max={40}
            value={to}
            onChange={(e) => T(Math.min(40, Math.max(from, +e.target.value)))}
          />
        </label>
        <label>
          Learning-rate axis
          <select
            value={log ? "Logarithmic" : "Linear"}
            onChange={(e) => Y(e.target.value === "Logarithmic")}
          >
            <option>Logarithmic</option>
            <option>Linear</option>
          </select>
        </label>
      </div>
      <div className="plot-grid">
        <Plot
          title="Training and Validation loss"
          note="Equal-weight cross-entropy and soft Dice"
          rows={history}
          x="epoch"
          series={series(
            ["train_loss", "val_loss"],
            ["Training", "Validation"],
          )}
          marker={b.epoch}
          sync="training"
        />
        <Plot
          title="Validation mIoU"
          note="Epoch 35 unavailable · 36–40 recovered at display precision"
          rows={history}
          x="epoch"
          series={series(["miou"], ["Validation mIoU"])}
          unit="%"
          marker={b.epoch}
          sync="training"
        />
      </div>
      <Plot
        title="Layer-wise learning rates"
        note="Warmup 1–3 · cosine decay 4–40 · scheduled after epoch 34"
        rows={d.learning_rates.filter(
          (r) => Number(r.epoch) >= from && Number(r.epoch) <= to,
        )}
        x="epoch"
        series={rates}
        lr
        log={log}
        marker={b.epoch}
        sync="training"
      />
      <div className="controls">
        <label>
          Test scene
          <select value={scene} onChange={(e) => S(e.target.value)}>
            {["All scenes", ...Object.keys(b.per_scene)].map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        </label>
        <label>
          Matrix release
          <select value={version} onChange={(e) => V(e.target.value)}>
            <option value="v1">V1</option>
            <option value="v2.1">V2.1</option>
          </select>
        </label>
        <label>
          Confusion units
          <select value={unit} onChange={(e) => U(e.target.value)}>
            <option>Row %</option>
            <option>Raw count</option>
          </select>
        </label>
      </div>
      <div className="plot-grid">
        <Plot
          kind="bar"
          title="Test performance and class IoU"
          note={scene + " · V2 has no independent Test evaluation"}
          rows={comparison}
          x="metric"
          series={series(["V1", "V2.1"], ["V1", "V2.1"])}
          unit="%"
        />
        <Card
          title="Test confusion matrix"
          detail="Rows are true classes. Percentages use the true-class row total."
          tools={
            <button
              onClick={() =>
                csvDownload(
                  "confusion-" + version,
                  mx.map((row, i) =>
                    Object.fromEntries([
                      ["True class", shortNames[i]],
                      ...row.map((n, j) => [
                        shortNames[j],
                        unit === "Row %"
                          ? (100 * n) / (row.reduce((a, b) => a + b) || 1)
                          : n,
                      ]),
                    ]),
                  ),
                  ["True class", ...shortNames],
                )
              }
            >
              CSV
            </button>
          }
        >
          <table>
            <thead>
              <tr>
                <th>True / predicted</th>
                {shortNames.map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {mx.map((row, i) => (
                <tr key={i}>
                  <th>{shortNames[i]}</th>
                  {row.map((n, j) => {
                    const f = n / (row.reduce((s, v) => s + v) || 1);
                    return (
                      <td key={j}>
                        <button
                          className="matrix-cell"
                          style={{
                            background: `rgba(64,131,220,${0.15 + 0.65 * f})`,
                          }}
                          onClick={() => C([i, j])}
                        >
                          {unit === "Raw count" ? fmt(n) : pct(f)}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <small>
            {shortNames[cell[0]]} → {shortNames[cell[1]]} ·{" "}
            {fmt(mx[cell[0]][cell[1]])} pixels
          </small>
        </Card>
      </div>
    </>
  );
}
