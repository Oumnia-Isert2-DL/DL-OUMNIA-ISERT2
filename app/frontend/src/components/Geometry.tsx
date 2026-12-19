import { createContext, useContext, useState, type ReactNode } from "react";
const defaults = { mount: "10", receiver: "1.5" };
type Settings = typeof defaults;
const GeometryContext = createContext<{
  settings: Settings;
  setSettings: (s: Settings) => void;
} | null>(null);
export function GeometryProvider({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState(defaults);
  return (
    <GeometryContext.Provider value={{ settings, setSettings }}>
      {children}
    </GeometryContext.Provider>
  );
}
export function useGeometry() {
  const context = useContext(GeometryContext)!;
  const valid = Object.values(context.settings).every(
    (v) => +v > 0 && +v <= 1000,
  );
  return {
    ...context,
    valid,
    query: new URLSearchParams({
      mode: "auto",
      ...context.settings,
    }).toString(),
  };
}
export function GeometryControls({ reference }: { reference?: boolean }) {
  const { settings, setSettings, valid } = useGeometry();
  if (!reference)
    return (
      <p
        className="height-note"
        title="Metric elevations unavailable. Only building footprints can block rays."
      >
        2D fallback · Building footprints
      </p>
    );
  return (
    <>
      <div className="geometry-summary">
        <p className="height-note" title="Verified ISPRS Potsdam DSM and nDSM">
          Height-aware · Mount {settings.mount} m · Receiver {settings.receiver}{" "}
          m
        </p>
        <details className="advanced">
          <summary>Advanced Settings</summary>
          <div className="controls vertical-settings">
            {(
              [
                ["mount", "Mount above base (m)"],
                ["receiver", "Receiver (m)"],
              ] as const
            ).map(([k, label]) => (
              <label key={k}>
                {label}
                <input
                  type="number"
                  min="0.01"
                  max="1000"
                  step="any"
                  value={settings[k]}
                  onChange={(e) =>
                    setSettings({ ...settings, [k]: e.target.value })
                  }
                />
              </label>
            ))}
          </div>
        </details>
      </div>
      {!valid && <p role="alert">Use positive heights up to 1,000 m.</p>}
    </>
  );
}
