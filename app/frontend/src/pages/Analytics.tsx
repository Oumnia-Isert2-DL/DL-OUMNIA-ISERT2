import { useState } from "react";
import { Card, PageTitle } from "../components/UI";
import {
  Plot,
  tones,
  csvDownload,
  type Row,
  type Series,
} from "../components/Plot";
import { fmt, pct, shortNames, type Science } from "../data";
const tabs = [
  "Performance Overview",
  "Training Dynamics",
  "Test Evaluation",
  "Training Configuration & Efficiency",
];
const versions = ["V1", "V2", "V2.1"];
const rateKeys = [
  "encoder_1_decay",
  "encoder_2_decay",
  "encoder_3_decay",
  "encoder_4_decay",
  "encoder_5_decay",
  "decoder_head_decay",
];
const rateNames = [
  "Encoder E1",
  "Encoder E2",
  "Encoder E3",
  "Encoder E4",
  "Encoder E5",
  "Decoder + head",
];
const series = (keys: string[], names: string[] = keys): Series[] =>
  keys.map((key, i) => ({
    key,
    name: names[i],
    color: tones[i % tones.length],
  }));
function Choice({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: string[];
  onChange: (v: string) => void;
}) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((v) => (
          <option key={v}>{v}</option>
        ))}
      </select>
    </label>
  );
}
function Kpis({ items }: { items: (string | number)[][] }) {
  return (
    <div className="kpi-strip">
      {items.map(([k, v]) => (
        <div key={k}>
          <small>{k}</small>
          <strong>{v}</strong>
        </div>
      ))}
    </div>
  );
}
const all = "All versions",
  allScenes = "All scenes",
  allClasses = "All classes";
export function Analytics({ data: d }: { data: Science }) {
  const [tab, setTab] = useState(tabs[0]),
    [model, M] = useState(all),
    [scene, S] = useState(allScenes),
    [cls, C] = useState(allClasses),
    [lo, L] = useState(1),
    [hi, H] = useState(40),
    [group, G] = useState("All groups"),
    [scale, Y] = useState("Logarithmic"),
    [norm, N] = useState("Row %"),
    [metric, Q] = useState("All metrics"),
    [matrixVersion, MV] = useState("V2.1"),
    [matrixCell, cell] = useState<[number, number]>([0, 0]),
    [generation, resetPlots] = useState(0);
  const reset = () => {
    M(all);
    S(allScenes);
    C(allClasses);
    L(1);
    H(40);
    G("All groups");
    Y("Logarithmic");
    N("Row %");
    Q("All metrics");
    MV("V2.1");
    cell([0, 0]);
    resetPlots(generation + 1);
  };
  const a = d.reports.v1,
    b = d.reports["v2.1"],
    versionsShown = versions.filter((k) => model === all || model === k),
    tested = versionsShown.filter((k) => k !== "V2");
  const clsIndices = shortNames
    .map((_, i) => i)
    .filter((i) => cls === allClasses || shortNames[i] === cls);
  const report = (v: string) => (v === "V1" ? a : b);
  const source = (v: string) =>
    scene === allScenes ? report(v) : report(v).per_scene[scene];
  const m = model === all ? "V2.1" : model,
    selected = m === "V1" ? a.epoch : m === "V2" ? d.v2.best_epoch : b.epoch;
  const completed = (v: string) =>
    v === "V1" ? d.baseline.config.epochs : v === "V2" ? 10 : d.epochs;
  const perf: Row[] = versionsShown.map((v) => ({
    version: v,
    validation:
      100 * (v === "V2" ? d.v2.validation_miou : report(v).validation_miou),
    test: v === "V2" ? null : 100 * report(v).miou,
    accuracy: v === "V2" ? null : 100 * report(v).pixel_accuracy,
  }));
  const selectData = (rows: Row[]) =>
    rows.filter((r) => Number(r.epoch) >= lo && Number(r.epoch) <= hi);
  function history(v: string): Row[] {
    if (v === "V2") return [];
    return v === "V1"
      ? d.baseline.history
      : d.history.map(({ rates, ...r }) => r);
  }
  const dyn = (v: string) => {
    const rows = selectData(history(v)),
      marker = report(v).epoch;
    const pctRows = rows.map((r) =>
      Object.fromEntries(
        Object.entries(r).map(([k, n]) => [
          k,
          k.includes("iou") && typeof n === "number" ? 100 * n : n,
        ]),
      ),
    );
    const classKeys = ["buildings_iou", "vegetation_iou", "paved_iou"];
    return (
      <div className="plot-grid" key={v}>
        <Plot
          title={v + " · Objective loss"}
          note={
            v === "V1"
              ? "Recorded cross-entropy"
              : "Equal-weight CE and soft Dice"
          }
          rows={rows}
          x="epoch"
          series={series(
            ["train_loss", "val_loss"],
            ["Training", "Validation"],
          )}
          marker={marker}
          sync={v}
        />
        <Plot
          title={v + " · Validation and training monitor"}
          rows={pctRows}
          x="epoch"
          series={series(
            v === "V1" ? ["val_miou"] : ["val_miou", "monitor_miou"],
            ["Validation mIoU", "Training monitor"],
          )}
          marker={marker}
          unit="%"
          sync={v}
        />
        <Plot
          title={v + " · Class IoU"}
          rows={pctRows}
          x="epoch"
          series={clsIndices.map((i) => ({
            key: classKeys[i],
            name: shortNames[i],
            color: d.contract.target_colors[i],
          }))}
          unit="%"
          marker={marker}
          sync={v}
        />
        <Plot
          title={v + " · Epoch duration"}
          rows={rows}
          x="epoch"
          series={series(["epoch_seconds"], ["Recorded seconds"])}
          marker={marker}
          sync={v}
        />
      </div>
    );
  };
  const matrixModel = tested.includes(matrixVersion)
      ? matrixVersion
      : tested[0],
    mx = matrixModel ? source(matrixModel).confusion_gt_rows_pred_cols : [],
    dist = clsIndices.map((i) => ({
      label: shortNames[i],
      ground: mx[i]?.reduce((s, n) => s + n, 0),
      predicted: mx.reduce((s, row) => s + row[i], 0),
    }));
  const metrics = (v: string) => {
    const r = source(v);
    return [
      r.miou,
      r.pixel_accuracy,
      ...d.contract.target_classes.map((n) => r.iou[n]),
    ];
  };
  const names = [
    "Mean IoU",
    "Pixel accuracy",
    ...shortNames.map((n) => n + " IoU"),
  ];
  const compare: Row[] = names.flatMap((name, i) => {
    if (
      (i > 1 && !clsIndices.includes(i - 2)) ||
      (metric !== "All metrics" && name !== metric)
    )
      return [];
    return [
      {
        metric: name,
        ...Object.fromEntries(
          tested.map((v) => [
            v,
            metrics(v)[i] == null ? null : 100 * metrics(v)[i]!,
          ]),
        ),
        gain:
          metrics("V1")[i] != null && metrics("V2.1")[i] != null
            ? 100 * (metrics("V2.1")[i]! - metrics("V1")[i]!)
            : null,
      },
    ];
  });
  const cfg = d.recipe,
    base = d.baseline.config,
    ft = d.v2_config;
  const configRows: (string | number)[][] = [
    ["Optimizer", "AdamW", "AdamW", "AdamW"],
    ["Batch size", base.batch_size, "Unrecovered", cfg.batch_size],
    [
      "Trainable parameters",
      fmt(d.parameters.trainable_decoder_head),
      fmt(d.parameters.total),
      fmt(d.parameters.total),
    ],
    ["Weight decay", base.weight_decay, ft.weight_decay, cfg.weight_decay],
    ["Objective", "Cross-entropy", "Cross-entropy", "0.5 CE + 0.5 soft Dice"],
    ["Decoder LR", base.learning_rate, ft.learning_rate, cfg.learning_rate],
    [
      "Encoder LR",
      "Frozen",
      ft.encoder_learning_rate,
      cfg.encoder_peak_rates.map((n) => n.toExponential(0)).join(" / "),
    ],
    ["Schedule", "Constant", ft.scheduler, "Linear warmup + cosine"],
    ["Warmup epochs", "—", "—", cfg.warmup_epochs],
    ["Gradient clipping", "—", ft.clip_grad_norm, cfg.clip_grad_norm],
    [
      "Mixed precision",
      "Off",
      ft.amp ? "Configured" : "Off",
      cfg.amp ? "Enabled" : "Off",
    ],
    [
      "Augmentation",
      "Paired geometry",
      "Paired geometry",
      "Paired geometry + RGB photometry",
    ],
    [
      "Encoder BatchNorm",
      "Frozen",
      "Updating statistics and affine",
      "Frozen statistics, trainable affine",
    ],
    ["Environment", "Colab", "Colab", "Colab → Kaggle"],
    [
      "GPU",
      base.benchmark[0].gpu,
      "Unrecovered",
      cfg.benchmark.gpu + " (Colab)",
    ],
    [
      "PyTorch",
      base.packages.torch,
      "Unrecovered",
      d.environment.torch + " / 2.11.0+cu130",
    ],
  ];
  return (
    <>
      <PageTitle
        title="Analytics"
        detail="Training evidence and held-out Potsdam performance"
      />
      <div className="tab-strip">
        {tabs.map((t) => (
          <button aria-pressed={tab === t} key={t} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </div>
      <div className="controls">
        <Choice
          label="Model version"
          options={[all, ...versions]}
          value={model}
          onChange={M}
        />
        {tab === tabs[2] && (
          <>
            <Choice
              label="Test scene"
              options={[allScenes, ...Object.keys(b.per_scene)]}
              value={scene}
              onChange={S}
            />
            <Choice
              label="Metric"
              options={["All metrics", ...names]}
              value={metric}
              onChange={Q}
            />
          </>
        )}
        {(tab === tabs[1] || tab === tabs[2]) && (
          <Choice
            label="Semantic class"
            options={[allClasses, ...shortNames]}
            value={cls}
            onChange={C}
          />
        )}
        {(tab === tabs[1] || tab === tabs[3]) && (
          <>
            <label>
              First epoch
              <input
                type="number"
                min={1}
                max={hi}
                value={lo}
                onChange={(e) => L(Math.max(1, Math.min(hi, +e.target.value)))}
              />
            </label>
            <label>
              Last epoch
              <input
                type="number"
                min={lo}
                max={40}
                value={hi}
                onChange={(e) => H(Math.max(lo, Math.min(40, +e.target.value)))}
              />
            </label>
          </>
        )}
        <button onClick={reset}>Reset filters</button>
      </div>
      <div key={generation}>
        {tab === tabs[0] && (
          <>
            <div className="section-line">
              <h2>{m} performance</h2>
              <small>
                {m === "V2"
                  ? "Fine-tuned candidate · V1 retained as fallback"
                  : "Selected checkpoint"}
              </small>
            </div>
            <Kpis
              items={[
                [
                  "Best Validation mIoU",
                  pct(
                    m === "V2"
                      ? d.v2.validation_miou
                      : report(m).validation_miou,
                    4,
                  ),
                ],
                [
                  "Test mIoU",
                  m === "V2" ? "Not evaluated" : pct(report(m).miou, 4),
                ],
                [
                  "Test accuracy",
                  m === "V2"
                    ? "Not evaluated"
                    : pct(report(m).pixel_accuracy, 4),
                ],
                ["Selected candidate", selected],
                ["Completed epochs", completed(m)],
                ["Model parameters", fmt(d.parameters.total)],
                [
                  "Test gain vs V1",
                  m === "V2"
                    ? "Unavailable"
                    : ((report(m).miou - a.miou) * 100).toFixed(4) + " pp",
                ],
              ]}
            />
            <Plot
              kind="bar"
              title="Model evolution"
              note="Click a version to filter. V2 has a Validation candidate and no independent Test evaluation."
              rows={perf}
              x="version"
              series={series(
                ["validation", "test", "accuracy"],
                ["Validation mIoU", "Test mIoU", "Test accuracy"],
              )}
              unit="%"
              onPick={(v) => versions.includes(v) && M(v)}
            />
            <Card title="Experiment selection">
              <table>
                <thead>
                  <tr>
                    {[
                      "Version",
                      "Training strategy",
                      "Completed",
                      "Candidate epoch",
                      "Validation mIoU",
                    ].map((n) => (
                      <th key={n}>{n}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {versionsShown.map((v) => (
                    <tr key={v}>
                      <td>{v}</td>
                      <td>
                        {v === "V1"
                          ? "Frozen encoder"
                          : v === "V2"
                            ? "Full fine-tuning · below V1 fallback"
                            : "Layer-wise full fine-tuning"}
                      </td>
                      <td>{completed(v)}</td>
                      <td>{v === "V2" ? d.v2.best_epoch : report(v).epoch}</td>
                      <td>
                        {pct(
                          v === "V2"
                            ? d.v2.validation_miou
                            : report(v).validation_miou,
                          4,
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          </>
        )}
        {tab === tabs[1] && (
          <>
            {versionsShown.includes("V2.1") && (
              <>
                <div className="controls small">
                  <Choice
                    label="Learning-rate groups"
                    value={group}
                    onChange={G}
                    options={["All groups", "Encoder only", "Decoder only"]}
                  />
                  <Choice
                    label="Y axis"
                    value={scale}
                    onChange={Y}
                    options={["Linear", "Logarithmic"]}
                  />
                </div>
                <Plot
                  title="V2.1 · Layer-wise learning rates"
                  note="Warmup 1–3 · cosine decay 4–40 · recorded through 34, scheduled thereafter"
                  rows={selectData(d.learning_rates)}
                  x="epoch"
                  lr
                  log={scale === "Logarithmic"}
                  marker={b.epoch}
                  sync="V2.1"
                  series={series(rateKeys, rateNames).filter(
                    (_, i) =>
                      group === "All groups" ||
                      (group === "Encoder only" ? i < 5 : i === 5),
                  )}
                />
              </>
            )}
            {versionsShown
              .filter((v) => v !== "V2")
              .reverse()
              .map(dyn)}
            <p className="notice">
              V1 selected-checkpoint history ends at 15. V2 epoch history is
              unavailable. V2.1 epochs 1–34 are from Colab. Epoch 35 has no
              measurements. Kaggle epochs 36–40 have display precision. The
              epoch-40 checkpoint was not recovered.
            </p>
          </>
        )}
        {tab === tabs[2] &&
          (tested.length === 0 ? (
            <p className="notice">V2 has no independent Test evaluation.</p>
          ) : (
            <>
              <div className="plot-grid">
                <Plot
                  kind="bar"
                  title="Test performance"
                  note={scene + " · scores on owned labelled pixels"}
                  x="metric"
                  rows={compare}
                  series={series(tested)}
                  unit="%"
                />
                {tested.length === 2 ? (
                  <Plot
                    kind="bar"
                    title="V2.1 improvement over V1"
                    note="Percentage-point difference on the selected population"
                    x="metric"
                    rows={compare}
                    series={series(["gain"], ["Change (pp)"])}
                  />
                ) : (
                  <Card title="Test cross-entropy">
                    <strong className="big">
                      {source(matrixModel).test_loss.toFixed(6)}
                    </strong>
                  </Card>
                )}
              </div>
              <div className="controls">
                <Choice
                  label="Matrix release"
                  value={matrixModel}
                  options={tested}
                  onChange={MV}
                />
                <Choice
                  label="Confusion units"
                  value={norm}
                  options={["Raw count", "Row %"]}
                  onChange={N}
                />
              </div>
              <div className="columns">
                <Card
                  title="Confusion matrix"
                  detail="Rows are ground truth. Row % divides by all pixels of that true class."
                >
                  <table>
                    <thead>
                      <tr>
                        <th>True ↓ / predicted →</th>
                        {shortNames.map((s) => (
                          <th key={s}>{s}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {clsIndices.map((i) => (
                        <tr key={i}>
                          <th>{shortNames[i]}</th>
                          {mx[i].map((v, j) => {
                            const f =
                              v / (mx[i].reduce((s, n) => s + n, 0) || 1);
                            return (
                              <td key={j}>
                                <button
                                  className="matrix-cell"
                                  style={{
                                    background: `rgba(64,131,220,${0.15 + 0.65 * f})`,
                                  }}
                                  onClick={() => cell([i, j])}
                                  title={fmt(v) + " pixels"}
                                >
                                  {norm === "Raw count" ? fmt(v) : pct(f)}
                                </button>
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <small>
                    {shortNames[matrixCell[0]]} → {shortNames[matrixCell[1]]} ·{" "}
                    {fmt(mx[matrixCell[0]][matrixCell[1]])} pixels
                  </small>
                </Card>
                <Plot
                  kind="bar"
                  title="Class distribution"
                  note={matrixModel + " · pixel counts"}
                  x="label"
                  rows={dist}
                  series={series(
                    ["ground", "predicted"],
                    ["Ground truth", "Prediction"],
                  )}
                />
              </div>
              <Card
                title="Per-scene Test scores"
                detail="Click a scene to filter the dashboard."
              >
                <table>
                  <thead>
                    <tr>
                      {[
                        "Release",
                        "Scene",
                        "mIoU",
                        ...clsIndices.map((i) => shortNames[i] + " IoU"),
                        "CE loss",
                      ].map((s) => (
                        <th key={s}>{s}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {tested.flatMap((v) =>
                      Object.entries(report(v).per_scene)
                        .filter(([s]) => scene === allScenes || scene === s)
                        .map(([s, r]) => (
                          <tr key={v + s}>
                            <td>{v}</td>
                            <td>
                              <button onClick={() => S(s)}>{s}</button>
                            </td>
                            <td>{pct(r.miou, 4)}</td>
                            {clsIndices.map((i) => (
                              <td key={i}>
                                {r.iou[d.contract.target_classes[i]] == null
                                  ? "—"
                                  : pct(
                                      r.iou[d.contract.target_classes[i]]!,
                                      4,
                                    )}
                              </td>
                            ))}
                            <td>{r.test_loss.toFixed(6)}</td>
                          </tr>
                        )),
                    )}
                  </tbody>
                </table>
              </Card>
              <Card title="Misclassification and cross-entropy">
                <table>
                  <thead>
                    <tr>
                      <th>Release</th>
                      <th>Test CE</th>
                      {clsIndices.map((i) => (
                        <th key={i}>{shortNames[i]} misclassified</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {tested.map((v) => (
                      <tr key={v}>
                        <td>{v}</td>
                        <td>{source(v).test_loss.toFixed(6)}</td>
                        {clsIndices.map((i) => {
                          const row = source(v).confusion_gt_rows_pred_cols[i];
                          return (
                            <td key={i}>
                              {pct(1 - row[i] / row.reduce((s, n) => s + n))}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Card>
            </>
          ))}
        {tab === tabs[3] && (
          <>
            <div className="kpi-strip">
              {versionsShown.map((v) => {
                const rows = selectData(history(v)),
                  seconds = rows.reduce(
                    (acc, r) => acc + Number(r.epoch_seconds || 0),
                    0,
                  );
                return (
                  <div key={v}>
                    <small>{v} · recorded duration</small>
                    <strong>
                      {rows.some((r) => r.epoch_seconds)
                        ? fmt(Math.round(seconds)) + " s"
                        : "Unavailable"}
                    </strong>
                    <small>
                      {rows.filter((r) => r.epoch_seconds).length} timed epochs
                      in range
                    </small>
                  </div>
                );
              })}
            </div>
            <Card
              title="Training configuration"
              detail="V1 checkpoint configuration, V2 recipe and executed V2.1 configuration"
              tools={
                <button
                  onClick={() =>
                    csvDownload(
                      "configuration",
                      configRows.map((r) =>
                        Object.fromEntries(
                          ["Setting", ...versions].map((k, i) => [k, r[i]]),
                        ),
                      ),
                      ["Setting", ...versionsShown],
                    )
                  }
                >
                  Export CSV
                </button>
              }
            >
              <table>
                <thead>
                  <tr>
                    <th>Setting</th>
                    {versionsShown.map((v) => (
                      <th key={v}>{v}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {configRows.map((r) => (
                    <tr key={r[0]}>
                      <th>{r[0]}</th>
                      {versionsShown.map((v) => (
                        <td key={v}>{r[versions.indexOf(v) + 1]}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
            {versionsShown
              .filter((v) => v !== "V2")
              .map((v) => (
                <Plot
                  key={v}
                  title={v + " · Training time"}
                  note="Seconds per recorded epoch"
                  rows={selectData(history(v))}
                  x="epoch"
                  series={series(["epoch_seconds"], ["Seconds"])}
                />
              ))}
          </>
        )}
      </div>
    </>
  );
}
