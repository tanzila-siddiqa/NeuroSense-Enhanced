
import type { StrokePoint } from "@/lib/drawing";

const ML_API_URL =
  import.meta.env["VITE_ML_API_URL"] || "http://127.0.0.1:8000";

const VOICE_API_URL = "https://neurosense-voice.onrender.com";

export interface MLPrediction {
  modality: "drawing" | "voice";
  task?: string;
  probability: number;
  confidence?: number;
  screening_score?: number;
  screening_band?: {
    key: "lower" | "intermediate" | "higher" | string;
    label: string;
  };
  p_static?: number;
  p_kinematic?: number;
  selected_kinematic_weight?: number;
  selected_static_weight?: number;
  kinematic_confidence?: number;
  static_confidence?: number;
  model_disagreement?: number;
  inconclusive?: boolean;
  high_disagreement?: boolean;
  status?: string;
  weight_comparison?: Array<{
    kinematic_weight: number | string;
    static_weight: number | string;
    fused_probability: number;
  }>;
  fusion_method?: string;
  label: string;
  is_demo: boolean;
  disclaimer: string;
}

function toPercentage(value: unknown): number | undefined {
  const number = Number(value);

  if (!Number.isFinite(number)) return undefined;

  return number >= 0 && number <= 1
    ? number * 100
    : number;
}

function toBoolean(value: unknown): boolean {
  return (
    value === true ||
    value === 1 ||
    value === "true"
  );
}

async function fetchWithRetry(
  url: string,
  options: RequestInit,
  timeoutMs = 90_000,
  retries = 2,
): Promise<Response> {
  let lastError: unknown;

  for (let attempt = 0; attempt <= retries; attempt++) {
    const controller = new AbortController();

    const timeout = window.setTimeout(() => {
      controller.abort();
    }, timeoutMs);

    try {
      const response = await fetch(url, {
        ...options,
        signal: controller.signal,
      });

      window.clearTimeout(timeout);

      if (
        (
          response.status === 502 ||
          response.status === 503 ||
          response.status === 504 ||
          response.status === 429
        ) &&
        attempt < retries
      ) {
        await new Promise((resolve) =>
          window.setTimeout(
            resolve,
            1000 * (attempt + 1),
          ),
        );
        continue;
      }

      return response;
    } catch (error) {
      window.clearTimeout(timeout);
      lastError = error;

      if (attempt < retries) {
        await new Promise((resolve) =>
          window.setTimeout(
            resolve,
            1000 * (attempt + 1),
          ),
        );
        continue;
      }
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error(
        "Unable to connect to the NeuroSense ML service.",
      );
}

async function parseResponse(res: Response) {
  const text = await res.text();

  console.log("[ML DEBUG] status:", res.status);
  console.log("[ML DEBUG] response body:", text);

  if (!res.ok) {
    let data: any = {};

    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      // Ignore JSON parse failure.
    }

    throw new Error(
      data?.detail ||
      text ||
      `ML API error (${res.status})`,
    );
  }

  if (!text.trim()) {
    throw new Error(
      "ML API returned HTTP 200 but the response body is empty.",
    );
  }

  try {
    return JSON.parse(text);
  } catch {
    throw new Error(
      `ML API returned invalid JSON: ${text.slice(0, 500)}`,
    );
  }
}

export function warmUpML() {
  if (!ML_API_URL) return;

  void fetch(`${ML_API_URL}/health`, {
    method: "GET",
    cache: "no-store",
  }).catch(() => {
    // Warm-up failure should never block the app.
  });
}

export async function predictDrawing(
  blob: Blob,
  task: "spiral" | "circle" | "meander",
  strokes: StrokePoint[][],
): Promise<MLPrediction> {
  const form = new FormData();

  form.append("file", blob, `${task}.png`);

  if (!strokes || strokes.length === 0) {
    throw new Error(
      `${task} trajectory data is missing. Please redraw the task.`,
    );
  }

  form.append("strokes", JSON.stringify(strokes));

  const res = await fetchWithRetry(
    `${ML_API_URL}/predict/drawing?task=${encodeURIComponent(task)}`,
    {
      method: "POST",
      body: form,
    },
  );

  const data = await parseResponse(res);

  console.log(
    "[DRAWING API] Full backend response:",
    data,
  );

  const probability = toPercentage(data.probability);
  const confidence = toPercentage(data.confidence);

  if (probability === undefined) {
    throw new Error(
      "Drawing ML returned an invalid probability.",
    );
  }

  const staticProbability = toPercentage(
    data.p_static ?? data.static_probability,
  );

  const kinematicProbability = toPercentage(
    data.p_kinematic ?? data.kinematic_probability,
  );

  // Respect the backend's inconclusive decision.
  // High model disagreement is retained separately as a warning.
  const statusIsInconclusive =
    String(data.status ?? "").toLowerCase() ===
    "inconclusive";

  const labelFromBackend = String(
    data.label ?? data.prediction ?? "unknown",
  ).toLowerCase();

  const inconclusive =
    toBoolean(data.inconclusive) ||
    statusIsInconclusive ||
    labelFromBackend === "inconclusive";

  const modelDisagreement = toPercentage(
    data.model_disagreement,
  );

  const label = inconclusive
    ? "inconclusive"
    : String(data.label ?? data.prediction ?? "unknown");

  return {
    ...data,

    modality: "drawing",
    task,

    probability,
    confidence,

    p_static: staticProbability,
    p_kinematic: kinematicProbability,

    selected_kinematic_weight: toPercentage(
      data.selected_kinematic_weight,
    ),

    selected_static_weight: toPercentage(
      data.selected_static_weight,
    ),

    kinematic_confidence: toPercentage(
      data.kinematic_confidence,
    ),

    static_confidence: toPercentage(
      data.static_confidence,
    ),

    model_disagreement: modelDisagreement,

    inconclusive,
    high_disagreement: toBoolean(data.high_disagreement),

    status: inconclusive
      ? "inconclusive"
      : String(data.status ?? "available"),

    label,

    is_demo: Boolean(data.is_demo),

    disclaimer:
      data.disclaimer ??
      "AI screening estimate only — not a medical diagnosis.",
  };
}

export async function predictVoice(
  blob: Blob,
): Promise<MLPrediction> {
  if (!blob || blob.size === 0) {
    throw new Error("Voice recording is empty.");
  }

  const form = new FormData();

  const extension = blob.type.includes("mp4")
    ? "m4a"
    : blob.type.includes("ogg")
      ? "ogg"
      : "webm";

  form.append("file", blob, `voice.${extension}`);

  const res = await fetchWithRetry(
    `${VOICE_API_URL}/predict/voice`,
    {
      method: "POST",
      body: form,
    },
    300000,
    0,
  );

  const data = await parseResponse(res);

  if (!data || typeof data !== "object") {
    throw new Error(
      "Voice ML service returned an empty prediction.",
    );
  }

  const rawProbability = Number(data.probability);

  if (!Number.isFinite(rawProbability)) {
    throw new Error(
      "Voice ML returned an invalid probability.",
    );
  }

  const probability = rawProbability * 100;

  const rawScreeningScore = Number(
    data.screening_score ?? rawProbability,
  );

  const screeningScore = Number.isFinite(rawScreeningScore)
    ? rawScreeningScore * 100
    : probability;

  const rawConfidence = Number(data.confidence);

  const screeningBand =
    data.screening_band ??
    (screeningScore < 70
      ? {
          key: "lower",
          label: "Lower screening score",
        }
      : screeningScore < 90
        ? {
            key: "intermediate",
            label: "Intermediate screening score",
          }
        : {
            key: "higher",
            label: "Higher screening score",
          });

  return {
    ...data,

    modality: "voice",

    label: String(
      data.label ?? data.prediction ?? "unknown",
    ),

    probability,

    confidence: Number.isFinite(rawConfidence)
      ? rawConfidence * 100
      : Math.max(
          rawProbability,
          1 - rawProbability,
        ) * 100,

    screening_score: screeningScore,
    screening_band: screeningBand,

    is_demo: Boolean(data.is_demo),

    disclaimer:
      data.disclaimer ??
      "AI screening estimate only — not a medical diagnosis.",
  };
}
