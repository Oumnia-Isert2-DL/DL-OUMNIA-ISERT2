import { useState } from "react";
import {
  Box,
  ChevronRight,
  Database as DbIcon,
  GitBranch,
  Maximize2,
} from "lucide-react";
import { Card, Legend, Metric, PageTitle } from "../components/UI";
import { fmt, pct, titles, type Science } from "../data";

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
