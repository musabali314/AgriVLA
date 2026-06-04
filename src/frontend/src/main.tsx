import React from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

type ActionSummary = {
  num_crop_components: number;
  num_weed_components: number;
  num_safe_actions: number;
  num_caution_actions: number;
  num_blocked_actions: number;
  num_total_actions: number;
};

type ApiOutputs = {
  input_url?: string;
  mask_overlay_url?: string;
  action_overlay_url?: string;
  action_plan_url?: string;
};

type ActionPoint = {
  weed_component_id: number;
  action_type: string;
  target_type: string;
  action_point_xy: [number, number];
  weed_bbox_xyxy: [number, number, number, number];
  weed_area_px: number;
  tool_radius_px: number;
  nearest_crop_component_id: number | null;
  nearest_crop_distance_px: number | null;
  risk: string;
  safe: boolean;
  reason: string;
};

type ActionPlan = {
  project: string;
  mode: string;
  model_mode: string;
  task: string;
  instruction: string;
  image_id: string;
  summary: ActionSummary;
  parameters: Record<string, unknown>;
  safe_actions: ActionPoint[];
  caution_actions: ActionPoint[];
  blocked_actions: ActionPoint[];
};

type PredictResponse = {
  ok: boolean;
  image_id: string;
  summary: ActionSummary;
  outputs: ApiOutputs;
  action_plan: ActionPlan;
};

type HealthResponse = {
  ok: boolean;
  model_loaded: boolean;
  device: string | null;
  vegetation_model_dir: string;
  cropweed_model_dir: string;
  vegetation_prob_threshold: number;
  component_cleanup: boolean;
};

function fullUrl(path?: string) {
  if (!path) return "";
  if (path.startsWith("http")) return path;
  return `${API_BASE_URL}${path}`;
}

function StatCard(props: { label: string; value: number | string; tone?: "safe" | "caution" | "blocked" }) {
  return (
    <div className={`stat-card ${props.tone ?? ""}`}>
      <div className="stat-value">{props.value}</div>
      <div className="stat-label">{props.label}</div>
    </div>
  );
}

function App() {
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [selectedFile, setSelectedFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string>("");
  const [result, setResult] = React.useState<PredictResponse | null>(null);
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState("");
  const [activeImage, setActiveImage] = React.useState<"input" | "mask" | "action">("action");

  React.useEffect(() => {
    fetch(`${API_BASE_URL}/health`)
      .then((response) => response.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth(null));
  }, []);

  function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null;
    setSelectedFile(file);
    setResult(null);
    setError("");
    setActiveImage("action");

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    if (file) {
      setPreviewUrl(URL.createObjectURL(file));
    } else {
      setPreviewUrl("");
    }
  }

  async function submitImage() {
    if (!selectedFile) {
      setError("Choose an image first.");
      return;
    }

    setBusy(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_BASE_URL}/predict/image`, {
        method: "POST",
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail ?? "Prediction failed.");
      }

      setResult(data);
      setActiveImage("action");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  const selectedImageUrl =
    activeImage === "input"
      ? (result ? fullUrl(result.outputs.input_url) : previewUrl)
      : activeImage === "mask"
      ? fullUrl(result?.outputs.mask_overlay_url)
      : fullUrl(result?.outputs.action_overlay_url);

  return (
    <main className="page-shell">
      <section className="hero">
        <div>
          <p className="eyebrow">AgriVLA</p>
          <h1>Crop-safe precision weeding from field images.</h1>
          <p className="hero-copy">
            Upload a field image, run the two-stage SegFormer pipeline, and get a visual action plan:
            crop zones, weed targets, safe actions, caution actions, and blocked actions.
          </p>
        </div>

        <div className="health-card">
          <div className="health-row">
            <span>Status</span>
            <strong>{health?.ok ? "Backend online" : "Checking..."}</strong>
          </div>
          <div className="health-row">
            <span>Model</span>
            <strong>{health?.model_loaded ? "Loaded" : "Not loaded"}</strong>
          </div>
          <div className="health-row">
            <span>Device</span>
            <strong>{health?.device ?? "unknown"}</strong>
          </div>
          <div className="health-row">
            <span>Gate</span>
            <strong>{health ? health.vegetation_prob_threshold : "-"}</strong>
          </div>
        </div>
      </section>

      <section className="workspace">
        <aside className="panel upload-panel">
          <h2>Upload image</h2>
          <p>
            Use one CropAndWeed-style image first. The frontend sends the image to FastAPI and displays
            the returned overlays.
          </p>

          <label className="drop-zone">
            <input type="file" accept="image/*" onChange={handleFileChange} />
            <span>{selectedFile ? selectedFile.name : "Choose JPG / PNG / WebP"}</span>
          </label>

          <button className="primary-button" onClick={submitImage} disabled={busy || !selectedFile}>
            {busy ? "Running model..." : "Run AgriVLA"}
          </button>

          {error && <div className="error-box">{error}</div>}

          {result && (
            <div className="download-links">
              <a href={fullUrl(result.outputs.action_plan_url)} target="_blank" rel="noreferrer">
                Open action JSON
              </a>
              <a href={fullUrl(result.outputs.action_overlay_url)} target="_blank" rel="noreferrer">
                Open action overlay
              </a>
              <a href={fullUrl(result.outputs.mask_overlay_url)} target="_blank" rel="noreferrer">
                Open mask overlay
              </a>
            </div>
          )}
        </aside>

        <section className="viewer">
          <div className="viewer-header">
            <div>
              <h2>Visual output</h2>
              <p>{result ? "Prediction returned by FastAPI." : "Upload an image to see results."}</p>
            </div>

            <div className="tabs">
              <button className={activeImage === "input" ? "active" : ""} onClick={() => setActiveImage("input")}>
                Input
              </button>
              <button className={activeImage === "mask" ? "active" : ""} onClick={() => setActiveImage("mask")} disabled={!result}>
                Mask
              </button>
              <button className={activeImage === "action" ? "active" : ""} onClick={() => setActiveImage("action")} disabled={!result}>
                Action
              </button>
            </div>
          </div>

          <div className="image-stage">
            {selectedImageUrl ? (
              <img src={selectedImageUrl} alt="AgriVLA output" />
            ) : (
              <div className="empty-state">No image selected yet.</div>
            )}
          </div>
        </section>
      </section>

      {result && (
        <section className="results-grid">
          <StatCard label="Crop components" value={result.summary.num_crop_components} />
          <StatCard label="Weed components" value={result.summary.num_weed_components} />
          <StatCard label="Safe actions" value={result.summary.num_safe_actions} tone="safe" />
          <StatCard label="Caution actions" value={result.summary.num_caution_actions} tone="caution" />
          <StatCard label="Blocked actions" value={result.summary.num_blocked_actions} tone="blocked" />
          <StatCard label="Total actions" value={result.summary.num_total_actions} />
        </section>
      )}

      {result && (
        <section className="action-table">
          <div className="table-header">
            <h2>Action plan preview</h2>
            <p>First 12 safe/caution/blocked actions returned by the backend.</p>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Type</th>
                  <th>Point</th>
                  <th>Risk</th>
                  <th>Safe</th>
                  <th>Nearest crop px</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {[...result.action_plan.blocked_actions, ...result.action_plan.caution_actions, ...result.action_plan.safe_actions]
                  .slice(0, 12)
                  .map((action, index) => (
                    <tr key={`${action.weed_component_id}-${index}`}>
                      <td>{action.action_type}</td>
                      <td>{action.action_point_xy.join(", ")}</td>
                      <td>{action.risk}</td>
                      <td>{action.safe ? "yes" : "no"}</td>
                      <td>{action.nearest_crop_distance_px?.toFixed(1) ?? "-"}</td>
                      <td>{action.reason}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
