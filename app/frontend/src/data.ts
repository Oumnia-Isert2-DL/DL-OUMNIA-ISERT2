export type Page =
  | "Home"
  | "Segmentation"
  | "Obstacle Density"
  | "Building Height Estimation"
  | "Line of Sight"
  | "Antenna Placement"
  | "Dataset"
  | "Analytics"
  | "Architecture";
export const pages: Page[] = [
  "Home",
  "Segmentation",
  "Obstacle Density",
  "Building Height Estimation",
  "Line of Sight",
  "Antenna Placement",
  "Dataset",
  "Analytics",
  "Architecture",
];
export const titles: Record<Page, [string, string]> = {
  "Antenna Placement": [
    "Antenna placement",
    "Geometric rooftop recommendation",
  ],
  "Building Height Estimation": ["Building heights", "Relative shadow lengths"],
  "Line of Sight": ["Line of sight", "Geometric visibility"],
  Home: ["Project overview", "Aerial segmentation for 5G network planning"],
  Segmentation: [
    "Segmentation workspace",
    "Inspect land cover at the original image resolution.",
  ],
  Dataset: [
    "Dataset explorer",
    "Explore the imagery, labels and scene partitions behind the model.",
  ],
  "Obstacle Density": ["Obstacle density", "Native-resolution grid occupancy"],
  Analytics: [
    "Analytics",
    "Compare released checkpoints and inspect the evidence behind their selection.",
  ],
  Architecture: [
    "Model architecture",
    "Trace a patch through the VGG16-BN encoder and U-Net decoder.",
  ],
};
export type Health = {
  available: boolean;
  device: string;
  model: string;
  app_version: string;
  error: string | null;
};
export type Scores = {
  test_loss: number;
  confusion_gt_rows_pred_cols: number[][];
  iou: Record<string, number | null>;
  miou: number;
  pixel_accuracy: number;
  valid_pixels: number;
};
type Example = Scores & {
  scene: string;
  xy: number[];
  index: number;
  image: string;
};
export type Report = Scores & {
  epoch: number;
  validation_miou: number;
  crops: number;
  pairs: number;
  scenes: string[];
  test_loss: number;
  examples: Record<string, Example>;
  per_scene: Record<string, Scores>;
  confusion_gt_rows_pred_cols: number[][];
};
export type History = {
  epoch: number;
  source: string;
  epoch_seconds?: number;
  monitor_miou?: number | null;
  train_loss?: number;
  val_loss?: number;
  val_miou?: number;
  buildings_iou?: number;
  vegetation_iou?: number;
  paved_iou?: number;
  rates?: Record<string, number>;
};
export type Science = {
  reports: Record<string, Report>;
  epochs: number;
  history: History[];
  parameters: Record<string, number>;
  partitions: Record<
    string,
    { scenes: string[]; original_pairs: number; scene_count: number }
  >;
  release: { epoch: number; sha256: string; validation_miou: number };
  contract: {
    target_classes: string[];
    target_colors: string[];
    raw_classes: Record<string, string>;
    target_mapping: Record<string, number>;
    dataset_repository: string;
  };
  v2: { best_epoch: number; validation_miou: number; source: string };
  learning_rates: import("./components/Plot").Row[];
  baseline: {
    history: import("./components/Plot").Row[];
    config: {
      epochs: number;
      batch_size: number;
      weight_decay: number;
      learning_rate: number;
      benchmark: { gpu: string }[];
      packages: { torch: string };
    };
  };
  v2_config: {
    weight_decay: number;
    learning_rate: number;
    encoder_learning_rate: number;
    scheduler: string;
    clip_grad_norm: number;
    amp: boolean;
  };
  environment: { torch: string };
  recipe: {
    warmup_epochs: number;
    weight_decay: number;
    amp: boolean;
    clip_grad_norm: number;
    benchmark: { gpu: string };
    encoder_peak_rates: number[];
    learning_rate: number;
    batch_size: number;
  };
  demo: { image: string; scene: string };
};
export type ImageInfo = {
  id: string;
  filename: string;
  width: number;
  height: number;
  bytes: number;
  potsdam_demo?: boolean;
  reference_available?: boolean;
};
export type Stat = {
  id: number;
  name: string;
  pixels: number;
  percent: number;
};
export type Result = {
  image: ImageInfo;
  seconds: number;
  pixels: number;
  classes: Stat[];
  device: string;
  model: string;
  checkpoint_sha256: string;
};
export type Status = {
  image: ImageInfo;
  stage:
    "ready" | "queued" | "predicting" | "summarizing" | "complete" | "error";
  tiles_done: number;
  tiles_total: number;
  result: Result | null;
  error: string | null;
};
export const fmt = (n: number) => n.toLocaleString("en-US");
export const pct = (n: number, digits = 2) => (n * 100).toFixed(digits) + "%";
export const shortNames = ["Buildings", "Vegetation", "Roads / paved"];
export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const r = await fetch("/api/" + path, options);
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw Error(
      typeof body.detail === "string"
        ? body.detail
        : "The request failed (" + r.status + ").",
    );
  }
  return r.status === 204 ? (undefined as T) : r.json();
}
export function go(page: Page) {
  location.hash = page.toLowerCase().replaceAll(" ", "-");
}
export function fromHash() {
  return (
    pages.find(
      (p) => p.toLowerCase().replaceAll(" ", "-") === location.hash.slice(1),
    ) || "Home"
  );
}
export function sceneURL(id: string) {
  return "/api/scenes/" + id;
}
