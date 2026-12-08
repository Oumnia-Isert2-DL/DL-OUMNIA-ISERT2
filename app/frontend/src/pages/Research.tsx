import { useState } from "react";
import {
  ArrowDown,
  Box,
  ChevronRight,
  Database as DbIcon,
  GitBranch,
  Layers3,
  Maximize2,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Card,
  Comparison,
  Gallery,
  Legend,
  Metric,
  Notice,
  PageTitle,
} from "../components/UI";
import {
  fmt,
  pct,
  shortNames,
  titles,
  type History,
  type Science,
} from "../data";

const partNames: Record<string, string> = {
  train: "Training",
  val: "Validation",
  test: "Test",
  excluded: "Spatial buffer",
};
const partNotes: Record<string, string> = {
  train: "Weight optimization",
  val: "Monitoring and checkpoint selection",
  test: "Held-out quantitative evaluation",
  excluded: "Excluded from model development",
};
const partColors = ["#528bf1", "#69c1c3", "#b09ae0", "#65768e"];
export function Dataset({ data: d }: { data: Science }) {
  const [part, choose] = useState("train");
  const groups = Object.entries(d.partitions),
    total = groups.reduce((s, [, v]) => s + v.original_pairs, 0);
  return (
    <>
      <PageTitle title={titles.Dataset[0]} detail={titles.Dataset[1]} />
      <div className="dataset-banner">
        <div>
          <span className="eyebrow">ISPRS POTSDAM</span>
          <h2>High-resolution aerial imagery</h2>
          <p>
            Paired RGB tiles and semantic annotations from Potsdam, Germany.
          </p>
        </div>
        <span className="geo">
          <DbIcon size={14} /> Dataset archive
        </span>
      </div>
      <div className="metrics">
        <Metric
          label="Image-mask pairs"
          value={fmt(total)}
          detail="Original mirror inventory"
          icon={<DbIcon />}
        />
        <Metric
          label="Source tile"
          value="512 × 512"
          detail="Pixels · three RGB channels"
          icon={<Maximize2 />}
        />
        <Metric
          label="Model patch"
          value="128 × 128"
          detail="Native resolution"
          icon={<Box />}
        />
        <Metric
          label="Scene groups"
          value={String(groups.reduce((s, [, v]) => s + v.scene_count, 0))}
          detail="Includes excluded buffer"
          icon={<GitBranch />}
        />
      </div>
      <div className="columns">
        <Card
          title="Scene-disjoint partition"
          detail="Paired images grouped by their original scene."
        >
          <div className="stackbar">
            {groups.map(([k, v], i) => (
              <i
                key={k}
                style={{
                  width: pct(v.original_pairs / total),
                  background: partColors[i],
                }}
              />
            ))}
          </div>
          <table>
            <thead>
              <tr>
                <th>Partition</th>
                <th>Scenes</th>
                <th>Pairs</th>
              </tr>
            </thead>
            <tbody>
              {groups.map(([k, v], i) => (
                <tr key={k}>
                  <td>
                    <span
                      className="swatch"
                      style={{ background: partColors[i] }}
                    />
                    {partNames[k]}
                    <small>{partNotes[k]}</small>
                  </td>
                  <td>{v.scene_count}</td>
                  <td>{fmt(v.original_pairs)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">
            Scene isolation and buffer groups reduce spatial leakage. Separation
            in physical metres is unverified.
          </p>
        </Card>
        <Card
          title="Label contract"
          detail="Original annotation IDs mapped to supervised targets."
        >
          <div className="class-list">
            {[0, 1, 2, 255].map((id) => (
              <div key={id}>
                <b
                  className="class-id"
                  style={{
                    borderColor: d.contract.target_colors[id] || "#65768e",
                  }}
                >
                  {id}
                </b>
                <div>
                  <strong>{d.contract.target_classes[id] || "Ignore"}</strong>
                  <small>
                    {Object.entries(d.contract.target_mapping)
                      .filter(([, v]) => v === id)
                      .map(
                        ([k]) =>
                          k +
                          " " +
                          d.contract.raw_classes[k].replaceAll("_", " "),
                      )
                      .join(" · ")}
                    {id === 255 ? " · raw 0 / 255" : ""}
                  </small>
                </div>
              </div>
            ))}
          </div>
          <p className="muted">
            Unowned overlap pixels also receive ignore ID 255 during evaluation.
          </p>
        </Card>
      </div>
      <Card
        title="Paired sample gallery"
        detail="Saved preparation previews with transparent ignored ground truth."
        tools={
          <select
            aria-label="Sample partition"
            value={part}
            onChange={(e) => choose(e.target.value)}
          >
            {["train", "val", "test"].map((k) => (
              <option key={k} value={k}>
                {partNames[k]}
              </option>
            ))}
          </select>
        }
      >
        <img
          className="dataset-sample"
          src={"/api/dataset/" + part}
          alt={partNames[part] + " RGB, ground truth and overlay"}
        />
        <Legend data={d} />
      </Card>
      <Card title="Preprocessing sequence">
        <div className="steps">
          {[
            [
              "Paired extraction",
              "Sample matching 128-pixel RGB and annotation windows.",
            ],
            [
              "Train augmentation",
              "Synchronize flips and quarter turns. Apply photometry only to RGB.",
            ],
            [
              "Normalization",
              "Scale RGB to [0,1], then apply ImageNet channel mean and standard deviation.",
            ],
            [
              "Evaluation ownership",
              "Use deterministic crops. Count each labelled scene pixel once in overlapping tiles.",
            ],
          ].map(([k, v]) => (
            <div key={k}>
              <ChevronRight size={16} />
              <h3>{k}</h3>
              <p>{v}</p>
            </div>
          ))}
        </div>
      </Card>
    </>
  );
}

const curveSets: Record<string, [string, string, string][]> = {
  Loss: [
    ["train_loss", "Train", "#568fff"],
    ["val_loss", "Validation", "#60c3b4"],
  ],
  "Mean IoU": [["val_miou", "Validation mean IoU", "#568fff"]],
  "Class IoU": [
    ["buildings_iou", "Buildings", "#2776D2"],
    ["vegetation_iou", "Vegetation", "#28A65A"],
    ["paved_iou", "Roads / paved", "#888F99"],
  ],
  "Learning rates": [
    ["encoder_1_decay", "Encoder 1", "#a98fd5"],
    ["encoder_2_decay", "Encoder 2", "#edac78"],
    ["encoder_3_decay", "Encoder 3", "#28A65A"],
    ["encoder_4_decay", "Encoder 4", "#888F99"],
    ["encoder_5_decay", "Encoder 5", "#56a5ef"],
    ["decoder_head_decay", "Decoder / head", "#f1d77b"],
  ],
};
export function Experiments({ data: d }: { data: Science }) {
  const [curve, setCurve] = useState("Mean IoU"),
    [rel, setRel] = useState("v2.1");
  const a = d.reports.v1,
    b = d.reports["v2.1"],
    r = d.reports[rel],
    cm = r.confusion_gt_rows_pred_cols;
  const chart = d.history.map((row: History) => ({ ...row, ...row.rates }));
  const values: [string, number, number][] = [
    ["Test mean IoU", a.miou, b.miou],
    ["Pixel accuracy", a.pixel_accuracy, b.pixel_accuracy],
    ...d.contract.target_classes.map(
      (k, i) =>
        [shortNames[i] + " IoU", a.iou[k]!, b.iou[k]!] as [
          string,
          number,
          number,
        ],
    ),
  ];
  return (
    <>
      <PageTitle title={titles.Experiments[0]} detail={titles.Experiments[1]} />
      <div className="evolution">
        {[
          [
            "V1",
            "Frozen encoder",
            a.epoch,
            a.validation_miou,
            "ImageNet encoder · trained decoder and head",
          ],
          [
            "V2",
            "Full fine-tuning",
            d.v2.best_epoch,
            d.v2.validation_miou,
            "Best tuned candidate below V1 fallback · no Test score",
          ],
          [
            "V2.1",
            "Optimized fine-tuning",
            b.epoch,
            b.validation_miou,
            "Selected release · all parameters trainable",
          ],
        ].map(([v, n, e, s, note]) => (
          <section
            className={"card " + (v === "V2.1" ? "highlight" : "")}
            key={v}
          >
            <span className="chip">{v}</span>
            <h2>{n}</h2>
            <strong className="big">{pct(Number(s), 4)}</strong>
            <p>Validation mIoU · epoch {e}</p>
            <small>{note}</small>
          </section>
        ))}
      </div>
      <Card
        title="Training history"
        detail="V2.1 · AdamW, CE + soft Dice, three warmup epochs and cosine decay."
        tools={
          <select
            aria-label="Training series"
            value={curve}
            onChange={(e) => setCurve(e.target.value)}
          >
            {Object.keys(curveSets).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        }
      >
        <div className="chart">
          <ResponsiveContainer width="100%" height={250}>
            <LineChart
              data={chart}
              margin={{ top: 15, right: 24, left: 5, bottom: 0 }}
            >
              <CartesianGrid
                stroke="#263449"
                strokeDasharray="3 5"
                vertical={false}
              />
              <XAxis
                dataKey="epoch"
                tick={{ fontSize: 11 }}
                stroke="#8392a8"
                interval={3}
              />
              <YAxis
                domain={["auto", "auto"]}
                width={64}
                stroke="#8392a8"
                tick={{ fontSize: 11 }}
                tickFormatter={(v) =>
                  curve.includes("IoU")
                    ? pct(v, 0)
                    : curve === "Loss"
                      ? Number(v).toFixed(2)
                      : Number(v).toExponential(0)
                }
              />
              <Tooltip
                contentStyle={{ background: "#131f30", borderColor: "#3b4e67" }}
                labelFormatter={(s) => "Epoch " + s}
              />
              <ReferenceLine
                x={b.epoch}
                stroke="#9eabc0"
                strokeDasharray="4 4"
                label={{
                  value: "Selected",
                  fill: "#b6c7dc",
                  position: "insideTopLeft",
                  fontSize: 11,
                }}
              />
              {curveSets[curve].map(([key, n, color]) => (
                <Line
                  key={key}
                  type="linear"
                  dataKey={key}
                  name={n}
                  stroke={color}
                  strokeWidth={2}
                  dot={{ r: 1.8 }}
                  connectNulls={false}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div className="legend">
          {curveSets[curve].map(([k, n, c]) => (
            <span key={k}>
              <i style={{ background: c }} />
              {n}
            </span>
          ))}
        </div>
        <div className="timeline">
          <div>
            <b>01–34 · Colab</b>
            <span>
              Original history and resume checkpoint · PyTorch 2.14.1+cu130
            </span>
          </div>
          <div>
            <b>35–40 · Kaggle</b>
            <span>
              Epoch 35 has no numeric row. Epochs 36–40 have display precision;
              final weights were lost. PyTorch 2.11.0+cu130.
            </span>
          </div>
        </div>
        <p className="muted">
          Learning rates are recorded through epoch 34. Historical CE-only loss
          and V2.1 combined loss have different definitions.
        </p>
      </Card>
      <div className="columns">
        <Card
          title="Held-out performance"
          detail="IoU measures overlap over union. Accuracy counts all correct labelled pixels."
        >
          <Comparison data={d} full />
        </Card>
        <Card
          title="Release comparison"
          detail="Changes computed from unrounded report values."
        >
          <table>
            <thead>
              <tr>
                <th>Metric</th>
                <th>V1</th>
                <th>V2.1</th>
                <th>Δ pp</th>
              </tr>
            </thead>
            <tbody>
              {values.map(([k, x, y]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td>{pct(x, 4)}</td>
                  <td>{pct(y, 4)}</td>
                  <td className="teal">{((y - x) * 100).toFixed(2)}</td>
                </tr>
              ))}
              <tr>
                <td>Test CE</td>
                <td>{a.test_loss.toFixed(6)}</td>
                <td>{b.test_loss.toFixed(6)}</td>
                <td>—</td>
              </tr>
            </tbody>
          </table>
        </Card>
      </div>
      <div className="section-line">
        <h2>Evaluation detail</h2>
        <select
          aria-label="Evaluation release"
          value={rel}
          onChange={(e) => setRel(e.target.value)}
        >
          <option value="v2.1">V2.1 selected</option>
          <option value="v1">V1 baseline</option>
        </select>
      </div>
      <div className="columns">
        <Card
          title="Confusion matrix"
          detail="Rows are ground truth. Columns are predicted classes."
        >
          <table>
            <thead>
              <tr>
                <th>GT ↓</th>
                {shortNames.map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {cm.map((row, i) => (
                <tr key={i}>
                  <td>{shortNames[i]}</td>
                  {row.map((v, j) => (
                    <td
                      style={{
                        background:
                          "rgba(52,117,210," +
                          (v / Math.max(...row)) * 0.35 +
                          ")",
                      }}
                      key={j}
                    >
                      {fmt(v)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <table>
            <thead>
              <tr>
                <th>GT class</th>
                <th>Label share</th>
                <th>Misclassified</th>
              </tr>
            </thead>
            <tbody>
              {cm.map((row, i) => {
                const total = row.reduce((x, y) => x + y);
                return (
                  <tr key={i}>
                    <td>{shortNames[i]}</td>
                    <td>{pct(total / r.valid_pixels)}</td>
                    <td>{pct(1 - row[i] / total)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Card>
        <Card
          title="Per-scene evaluation"
          detail={fmt(r.valid_pixels) + " owned labelled pixels in total."}
        >
          <table>
            <thead>
              <tr>
                <th>Scene</th>
                <th>Valid pixels</th>
                <th>Mean IoU</th>
                <th>Accuracy</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(r.per_scene).map(([k, v]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td>{fmt(v.valid_pixels)}</td>
                  <td>{pct(v.miou)}</td>
                  <td>{pct(v.pixel_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
      <Card
        title="Qualitative evaluation gallery"
        detail="Saved RGB, annotation, prediction and overlay for the same crop."
      >
        <Gallery data={d} release={rel} />
      </Card>
      <Notice>
        These scores require ground truth. External imagery from Casablanca or
        Mohammedia is qualitative without matching annotations.
      </Notice>
    </>
  );
}

const stages = [
  [
    "E1",
    128,
    64,
    "Two 3 × 3 convolutions extract local edges and textures. Batch normalization and ReLU follow each convolution.",
  ],
  [
    "E2",
    64,
    128,
    "Max pooling halves the spatial dimensions. Two convolutions learn higher-level features.",
  ],
  [
    "E3",
    32,
    256,
    "Three convolutions build a wider representation. A skip preserves features at this resolution.",
  ],
  [
    "E4",
    16,
    512,
    "Three convolutions capture larger spatial patterns before the fourth pooling operation.",
  ],
  [
    "E5",
    8,
    512,
    "The deepest encoder stage encodes context for reconstruction. Its input follows the fourth max pool.",
  ],
  [
    "D4",
    16,
    256,
    "A transposed convolution upsamples E5. Concatenation with E4 restores spatial detail, then two convolutions fuse the features.",
  ],
  [
    "D3",
    32,
    128,
    "Upsample, concatenate E3 and apply two convolution, BatchNorm and ReLU sequences.",
  ],
  ["D2", 64, 64, "Upsample, concatenate E2 and refine the class boundaries."],
  [
    "D1",
    128,
    32,
    "Upsample to full patch resolution and concatenate shallow E1 features.",
  ],
  [
    "Head",
    128,
    3,
    "A 1 × 1 convolution yields three logits per pixel. Argmax selects its semantic class.",
  ],
] as const;
export function Architecture({ data: d }: { data: Science }) {
  const [i, set] = useState(0),
    s = stages[i];
  return (
    <>
      <PageTitle
        title={titles.Architecture[0]}
        detail={titles.Architecture[1]}
      />
      <div className="metrics">
        <Metric
          label="Total parameters"
          value={fmt(d.parameters.total)}
          detail="VGG16-BN U-Net"
          icon={<Box />}
        />
        <Metric
          label="Encoder"
          value={fmt(d.parameters.trainable_encoder)}
          detail="Five feature stages"
          icon={<Layers3 />}
        />
        <Metric
          label="Decoder + head"
          value={fmt(d.parameters.trainable_decoder_head)}
          detail="Four decoder blocks"
          icon={<GitBranch />}
        />
        <Metric
          label="Output channels"
          value="3"
          detail="Pixel-wise logits"
          icon={<Maximize2 />}
        />
      </div>
      <Card
        title="Network topology"
        detail="Select a stage to inspect its output. Dimensions are height × width × channels."
      >
        <div className="arch-flow">
          <div className="arch-row">
            <div className="arch-terminal">
              <span>INPUT →</span>
              <b>RGB</b>
              <small>128 × 128 × 3</small>
            </div>
            {stages.slice(0, 5).map(([name, n, ch], j) => (
              <button
                className={i === j ? "chosen" : ""}
                onClick={() => set(j)}
                key={name}
              >
                <span>ENCODER</span>
                <b>{name}</b>
                <small>
                  {n} × {n} × {ch}
                </small>
              </button>
            ))}
          </div>
          <div className="arch-row skips">
            <span />
            {[1, 2, 3, 4, 5].map((j) => (
              <span key={j}>
                <ArrowDown size={16} />
                {j === 5 ? "Bottleneck" : "Skip " + j}
              </span>
            ))}
          </div>
          <div className="arch-row">
            {[9, 8, 7, 6, 5].map((j) => (
              <button
                className={i === j ? "chosen" : ""}
                onClick={() => set(j)}
                key={j}
              >
                <span>{j === 9 ? "OUTPUT" : "DECODER"}</span>
                <b>{stages[j][0]}</b>
                <small>
                  {stages[j][1]} × {stages[j][1]} × {stages[j][2]}
                </small>
              </button>
            ))}
            <div className="arch-terminal">
              <span>← UPSAMPLE</span>
              <small>E5 to D4</small>
            </div>
          </div>
        </div>
        <div className="stage-detail">
          <span className="chip">{s[0]}</span>
          <div>
            <h3>
              {s[1]} × {s[1]} × {s[2]}
            </h3>
            <p>{s[3]}</p>
          </div>
        </div>
      </Card>
      <div className="columns">
        <Card title="Feature extraction" detail="128 × 128 × 3 RGB input">
          <p>
            ImageNet classification pretraining initialized the VGG16-BN
            encoder. Four max pools progressively reduce spatial resolution
            while channel depth increases.
          </p>
          <p>
            V1 kept encoder weights fixed. V2 and V2.1 trained all stages; V2.1
            kept encoder BatchNorm running statistics fixed while learning its
            affine parameters.
          </p>
        </Card>
        <Card
          title="Semantic reconstruction"
          detail="Four aligned skip connections"
        >
          <p>
            The decoder learned segmentation from Potsdam supervision.
            Upsampling doubles height and width at each stage, and
            matched-resolution skips carry encoder detail into the decoder.
          </p>
          <Legend data={d} />
        </Card>
      </div>
    </>
  );
}
