import { createContext, useContext, useState, type ReactNode } from "react";

const defaults = { building_height: "15", mount: "10", receiver: "1.5" };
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

function isHeight(value: string) {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 && n <= 1000;
}

export function useGeometry() {
  const context = useContext(GeometryContext)!;
  const valid = Object.values(context.settings).every(isHeight);
  return {
    ...context,
    query: valid ? new URLSearchParams(context.settings).toString() : "",
  };
}

export function GeometryControls() {
  const { settings, setSettings } = useGeometry();
  return (
    <>
      {(
        [
          ["building_height", "Building height (m)"],
          ["mount", "Mount above base — Tx (m)"],
          ["receiver", "Receiver height — Rx (m)"],
        ] as const
      ).map(([key, label]) => (
        <label key={key}>
          {label}
          <input
            type="number"
            required
            min="0"
            max="1000"
            step="any"
            aria-invalid={!isHeight(settings[key])}
            value={settings[key]}
            onChange={(e) =>
              setSettings({ ...settings, [key]: e.target.value })
            }
          />
        </label>
      ))}
    </>
  );
}
