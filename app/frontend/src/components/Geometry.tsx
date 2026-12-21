import { createContext, useContext, useState, type ReactNode } from "react";

const defaults = { mount: "10", receiver: "1.5", building_height: "10" };
type Settings = typeof defaults;
type Mode = "auto" | "2d" | "assumed";
const GeometryContext = createContext<{
  settings: Settings;
  setSettings: (s: Settings) => void;
  mode: Mode;
  setMode: (mode: Mode) => void;
  reference: boolean;
} | null>(null);

export function GeometryProvider({
  children,
  reference,
}: {
  children: ReactNode;
  reference: boolean;
}) {
  const [settings, setSettings] = useState(defaults);
  const [mode, setMode] = useState<Mode>("auto");
  return (
    <GeometryContext.Provider
      value={{ settings, setSettings, mode, setMode, reference }}
    >
      {children}
    </GeometryContext.Provider>
  );
}

function isHeight(value: string) {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 && n <= 1000;
}

export function useGeometry() {
  const context = useContext(GeometryContext)!;
  const { settings, mode, reference } = context;
  const assumed = mode !== "2d" && !reference;
  const measured = mode === "auto" && reference;
  const params = new URLSearchParams({ mode });
  if (measured || assumed) {
    params.set("mount", settings.mount);
    params.set("receiver", settings.receiver);
  }
  if (assumed) params.set("building_height", settings.building_height);
  const valid =
    (!measured && !assumed) ||
    (isHeight(settings.mount) &&
      isHeight(settings.receiver) &&
      (!assumed || isHeight(settings.building_height)));
  return {
    ...context,
    assumed,
    measured,
    valid,
    query: valid ? params.toString() : "",
  };
}

export function GeometryControls() {
  const {
    settings,
    setSettings,
    valid,
    reference,
    mode,
    setMode,
    assumed,
    measured,
  } = useGeometry();
  function field(k: keyof Settings, label: string) {
    return (
      <label>
        {label}
        <input
          type="number"
          required
          min="0"
          max="1000"
          step="any"
          aria-invalid={!isHeight(settings[k])}
          placeholder={k === "building_height" ? "Enter height" : undefined}
          value={settings[k]}
          onChange={(e) => setSettings({ ...settings, [k]: e.target.value })}
        />
      </label>
    );
  }
  return (
    <div className="geometry-summary">
      {!valid ? (
        <p className="error" role="alert">
          Enter each height above 0 and up to 1,000 m.
        </p>
      ) : (
        <p className="height-note">
          {assumed
            ? `Assumed heights · Buildings ${settings.building_height} m`
            : measured
              ? "Verified elevations"
              : "2D · Building footprints"}
          {mode !== "2d" &&
            ` · Mount ${settings.mount} m · Receiver ${settings.receiver} m`}
        </p>
      )}
      <details className="advanced">
        <summary>Advanced Settings</summary>
        <div className="controls vertical-settings">
          <label>
            Analysis mode
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as Mode)}
            >
              <option value="auto">Automatic</option>
              {!reference && <option value="assumed">Assumed heights</option>}
              <option value="2d">2D</option>
            </select>
          </label>
          {assumed && field("building_height", "Assumed building height (m)")}
          {(assumed || measured) && (
            <>
              {field("mount", "Mount above base (m)")}
              {field("receiver", "Receiver height above ground (m)")}
            </>
          )}
        </div>
      </details>
    </div>
  );
}

export function elevationLabel(mode: string) {
  return mode === "assumed"
    ? "Assumed heights"
    : mode === "height"
      ? "Verified elevations"
      : "2D";
}
