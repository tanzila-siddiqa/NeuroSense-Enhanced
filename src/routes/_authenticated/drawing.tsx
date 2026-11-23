
import {
  createFileRoute,
  Link,
  useNavigate,
} from "@tanstack/react-router";
import { useEffect, useState } from "react";
import {
  ArrowRight,
  Loader2,
  Sparkles,
} from "lucide-react";
import { toast } from "sonner";

import { PageHeader } from "@/components/neuro/PageHeader";
import { Disclaimer } from "@/components/neuro/Disclaimer";
import { DrawingCanvas } from "@/components/neuro/DrawingCanvas";
import { AssessmentSteps } from "@/components/neuro/AssessmentSteps";
import { Button } from "@/components/ui/button";

import { useAuth } from "@/hooks/useAuth";
import { supabase } from "@/integrations/supabase/client";

import {
  validateAssessmentSearch,
} from "@/lib/assessment";

import { predictDrawing } from "@/lib/ml";

import {
  DRAWING_TASKS,
  riskCategory,
  type DrawingMetrics,
  type StrokePoint,
} from "@/lib/drawing";

export const Route = createFileRoute(
  "/_authenticated/drawing"
)({
  validateSearch: validateAssessmentSearch,

  head: () => ({
    meta: [
      {
        title: "Drawing Check-In — NeuroSense",
      },
      {
        name: "description",
        content:
          "Complete three short tracing activities — spiral, circle and meander — with movement analysis and AI screening estimates.",
      },
      {
        property: "og:title",
        content: "Drawing Check-In — NeuroSense",
      },
      {
        property: "og:description",
        content:
          "Three tracing activities with movement analysis. AI screening estimates only — never a diagnosis.",
      },
      {
        property: "og:type",
        content: "website",
      },
      {
        name: "twitter:card",
        content: "summary_large_image",
      },
    ],
  }),

  component: DrawingFlow,
});

interface TaskResult {
  task: string;
  label: string;
  metrics: DrawingMetrics;
  probability: number;
  confidence: number;

  pStatic?: number;
  pKinematic?: number;

  selectedKinematicWeight?: number;
  selectedStaticWeight?: number;

  kinematicConfidence?: number;
  staticConfidence?: number;

  fusionMethod?: string;

  inconclusive: boolean;
  status?: string;
  modelDisagreement?: number;
}

type Stage =
  | "draw"
  | "processing"
  | "result"
  | "summary";

// Return the static image model used for each drawing task.
function getStaticModelName(task: string): string {
  switch (task) {
    case "spiral":
      return "ConvNeXt-Tiny CNN";

    case "circle":
      return "MobileNetV2 CNN";

    case "meander":
      return "VGG16 CNN";

    default:
      return "Static image model";
  }
}

// Return the kinematic model used for each drawing task.
function getKinematicModelName(task: string): string {
  switch (task) {
    case "spiral":
      return "1D-CNN";

    case "circle":
      return "CNN-LSTM";

    case "meander":
      return "1D-CNN";

    default:
      return "Kinematic model";
  }
}

function DrawingFlow() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const search = Route.useSearch();

  const inAssessment =
    search.flow === "assessment";

  const [index, setIndex] = useState(0);

  const [stage, setStage] =
    useState<Stage>("draw");

  const [results, setResults] =
    useState<TaskResult[]>([]);

  const [sessionId, setSessionId] =
    useState<string | null>(
      search.session ?? null
    );

  const current = DRAWING_TASKS[index]!;

  const latest = results[results.length - 1];

  // --------------------------------------------------
  // CREATE / GET SCREENING SESSION
  // --------------------------------------------------

  const ensureScreeningSession = async () => {
    if (sessionId) {
      return sessionId;
    }

    if (!user) {
      return null;
    }

    const { data, error } = await supabase
      .from("screening_sessions")
      .insert({
        user_id: user.id,
        session_type: inAssessment
          ? "combined"
          : "drawing",
        status: "in_progress",
      })
      .select("id")
      .single();

    if (error || !data) {
      console.error(
        "Unable to create screening session:",
        error
      );

      return null;
    }

    setSessionId(data.id);

    return data.id;
  };

  // --------------------------------------------------
  // FINISH DRAWING
  // --------------------------------------------------

  const handleFinish = async (
    metrics: DrawingMetrics,
    blob: Blob,
    strokes: StrokePoint[][]
  ) => {
    if (!user) {
      return;
    }

    setStage("processing");

    let score: {
      probability: number;
      confidence: number;

      pStatic?: number;
      pKinematic?: number;

      selectedKinematicWeight?: number;
      selectedStaticWeight?: number;

      kinematicConfidence?: number;
      staticConfidence?: number;

      fusionMethod?: string;

      inconclusive: boolean;
      status?: string;
      modelDisagreement?: number;
    };

    // ------------------------------------------------
    // REAL DRAWING ML PREDICTION
    // ------------------------------------------------

    try {
      const prediction = await predictDrawing(
        blob,
        current.task,
        strokes
      );

      console.log(
        `[${current.task.toUpperCase()}] prediction:`,
        prediction
      );

      const predictionData =
        prediction as unknown as Record<string, unknown>;

      const probability =
        Number(predictionData["probability"]);

      const rawConfidence =
        Number(predictionData["confidence"]);

      if (
        !Number.isFinite(probability) ||
        probability < 0 ||
        probability > 100
      ) {
        throw new Error(
          "The ML service returned an invalid probability."
        );
      }

      const confidence =
        Number.isFinite(rawConfidence)
          ? rawConfidence
          : Math.max(
              probability,
              100 - probability
            );

      // ----------------------------------------------
      // INCONCLUSIVE STATUS
      // ----------------------------------------------

      const status =
        typeof predictionData["status"] === "string"
          ? predictionData["status"]
          : undefined;

      const inconclusive =
        predictionData["inconclusive"] === true ||
        status === "inconclusive" ||
        predictionData["label"] === "inconclusive" ||
        predictionData["prediction"] === "inconclusive";

      // ----------------------------------------------
      // MODEL DISAGREEMENT
      // Values are already percentages from ml.ts.
      // ----------------------------------------------

      const modelDisagreement =
        typeof predictionData["model_disagreement"] === "number"
          ? predictionData["model_disagreement"]
          : undefined;

      // ----------------------------------------------
      // MODEL PROBABILITIES
      // Values are already percentages from ml.ts.
      // ----------------------------------------------

      const pStatic =
        typeof predictionData["p_static"] === "number"
          ? predictionData["p_static"]
          : undefined;

      const pKinematic =
        typeof predictionData["p_kinematic"] === "number"
          ? predictionData["p_kinematic"]
          : undefined;

      // ----------------------------------------------
      // DYNAMIC FUSION WEIGHTS
      // Values are already percentages from ml.ts.
      // ----------------------------------------------

      const selectedKinematicWeight =
        typeof predictionData["selected_kinematic_weight"] === "number"
          ? predictionData["selected_kinematic_weight"]
          : undefined;

      const selectedStaticWeight =
        typeof predictionData["selected_static_weight"] === "number"
          ? predictionData["selected_static_weight"]
          : undefined;

      const kinematicConfidence =
        typeof predictionData["kinematic_confidence"] === "number"
          ? predictionData["kinematic_confidence"]
          : undefined;

      const staticConfidence =
        typeof predictionData["static_confidence"] === "number"
          ? predictionData["static_confidence"]
          : undefined;

      const fusionMethod =
        typeof predictionData["fusion_method"] === "string"
          ? predictionData["fusion_method"]
          : undefined;

      // ----------------------------------------------
      // STORE PREDICTION
      // ----------------------------------------------

      score = {
        probability:
          Math.round(probability * 10) / 10,

        confidence:
          Math.round(confidence * 10) / 10,

        ...(pStatic !== undefined && {
          pStatic,
        }),

        ...(pKinematic !== undefined && {
          pKinematic,
        }),

        ...(selectedKinematicWeight !== undefined && {
          selectedKinematicWeight,
        }),

        ...(selectedStaticWeight !== undefined && {
          selectedStaticWeight,
        }),

        ...(kinematicConfidence !== undefined && {
          kinematicConfidence,
        }),

        ...(staticConfidence !== undefined && {
          staticConfidence,
        }),

        ...(fusionMethod !== undefined && {
          fusionMethod,
        }),

        inconclusive,

        ...(status !== undefined && {
          status,
        }),

        ...(modelDisagreement !== undefined && {
          modelDisagreement,
        }),
      };

      console.log(
        `[${current.task.toUpperCase()}] score:`,
        score
      );

      console.log(
        `[${current.task.toUpperCase()}] Static model probability:`,
        pStatic
      );

      console.log(
        `[${current.task.toUpperCase()}] Kinematic model probability:`,
        pKinematic
      );

      console.log(
        `[${current.task.toUpperCase()}] Model disagreement:`,
        modelDisagreement
      );

      console.log(
        `[${current.task.toUpperCase()}] Inconclusive:`,
        inconclusive
      );

      console.log(
        `[${current.task.toUpperCase()}] Selected kinematic weight:`,
        selectedKinematicWeight
      );

      console.log(
        `[${current.task.toUpperCase()}] Selected static weight:`,
        selectedStaticWeight
      );

      console.log(
        `[${current.task.toUpperCase()}] Kinematic confidence:`,
        kinematicConfidence
      );

      console.log(
        `[${current.task.toUpperCase()}] Static confidence:`,
        staticConfidence
      );
    } catch (error) {
      console.error(
        "Drawing ML prediction failed:",
        error
      );

      toast.error(
        "Unable to analyze the drawing.",
        {
          description:
            "Please make sure the NeuroSense ML service is running and try again.",
        }
      );

      setStage("draw");

      return;
    }

    // ------------------------------------------------
    // SAVE DRAWING + MOVEMENT DATA
    // ------------------------------------------------

    try {
      const screeningId =
        await ensureScreeningSession();

      if (!screeningId) {
        throw new Error(
          "Screening session was not created."
        );
      }

      const path =
        `${user.id}/${Date.now()}-${current.task}.png`;

      // SAVE DRAWING IMAGE

      const { error: uploadError } =
        await supabase.storage
          .from("drawings")
          .upload(path, blob, {
            contentType: "image/png",
            upsert: false,
          });

      if (uploadError) {
        throw uploadError;
      }

      // SAVE DRAWING SESSION

      const {
        data: drawingSession,
        error: sessionError,
      } = await supabase
        .from("drawing_sessions")
        .insert({
          user_id: user.id,

          screening_session_id: screeningId,

          task: current.task,

          image_path: path,

          duration_ms: Math.round(
            metrics.durationMs
          ),

          point_count: metrics.pointCount,

          stroke_count: metrics.strokeCount,

          avg_speed: metrics.avgSpeed,
        })
        .select("id")
        .single();

      if (
        sessionError ||
        !drawingSession
      ) {
        throw (
          sessionError ??
          new Error(
            "Drawing session was not created."
          )
        );
      }

      // SAVE REAL ML RESULT

      const { error: resultError } =
        await supabase
          .from("drawing_results")
          .insert({
            user_id: user.id,

            drawing_session_id:
              drawingSession.id,

            probability: score.probability,

            confidence: score.confidence,

            is_demo: false,
          });

      if (resultError) {
        throw resultError;
      }

      console.log(
        `[${current.task.toUpperCase()}] result saved successfully`
      );
    } catch (error) {
      console.error(
        "Saving drawing result failed:",
        error
      );

      const details =
        error instanceof Error
          ? error.message
          : JSON.stringify(error);

      toast.error(
        "Drawing analyzed, but saving the result failed.",
        {
          description: details,
        }
      );
    }

    // ------------------------------------------------
    // SHOW RESULT
    // ------------------------------------------------

    window.setTimeout(() => {
      setResults((previous) => [
        ...previous,
        {
          task: current.task,
          label: current.label,
          metrics,
          ...score,
        },
      ]);

      setStage("result");
    }, 1600);
  };

  // --------------------------------------------------
  // GO TO VOICE
  // --------------------------------------------------

  const goToVoice = () => {
    void navigate({
      to: "/voice",

      search: {
        flow: "assessment",

        ...(sessionId
          ? {
              session: sessionId,
            }
          : {}),
      },
    });
  };

  // --------------------------------------------------
  // NEXT DRAWING
  // --------------------------------------------------

  const next = async () => {
    if (
      index <
      DRAWING_TASKS.length - 1
    ) {
      setIndex(
        (previous) => previous + 1
      );

      setStage("draw");

      return;
    }

    if (
      sessionId &&
      !inAssessment
    ) {
      await supabase
        .from("screening_sessions")
        .update({
          status: "completed",

          completed_at:
            new Date().toISOString(),
        })
        .eq("id", sessionId);
    }

    setStage("summary");
  };

  // --------------------------------------------------
  // AUTOMATIC VOICE TRANSITION
  // --------------------------------------------------

  useEffect(() => {
    if (
      stage !== "summary" ||
      !inAssessment
    ) {
      return;
    }

    const timer = window.setTimeout(
      goToVoice,
      2600
    );

    return () =>
      window.clearTimeout(timer);

    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    stage,
    inAssessment,
    sessionId,
  ]);

  // ==================================================
  // SUMMARY
  // ==================================================

  if (stage === "summary") {
    const hasInconclusiveResult =
      results.some(
        (result) => result.inconclusive
      );

    const averageProbability =
      results.reduce(
        (sum, result) =>
          sum + result.probability,
        0
      ) / Math.max(results.length, 1);

    return (
      <main className="pb-8">
        <PageHeader
          eyebrow="Drawing summary"
          title="All three tracings done 🎉"
          subtitle={
            inAssessment
              ? "Next up: a short voice check. We'll combine both before showing your result."
              : "Here's what today's drawing check-in produced."
          }
        />

        {inAssessment && (
          <AssessmentSteps current={1} />
        )}

        <section className="mx-auto w-full max-w-2xl space-y-3 px-5 pt-4">

          {/* OVERALL DRAWING RESULT */}

          <div className="surface-card p-5">
            <p className="text-sm text-muted-foreground">
              Overall drawing analysis
            </p>

            {hasInconclusiveResult ? (
              <>
                <p className="mt-2 font-display text-2xl font-semibold">
                  Inconclusive
                </p>

                <p className="mt-2 text-sm text-muted-foreground">
                  At least one drawing produced strongly disagreeing
                  model estimates. An overall drawing classification
                  cannot be reliably provided.
                </p>
              </>
            ) : (
              <>
                <p className="mt-2 font-display text-4xl font-semibold tabular-nums">
                  {averageProbability.toFixed(1)}%
                </p>

                <p className="mt-1 text-sm font-medium text-primary">
                  {riskCategory(averageProbability)} range
                </p>
              </>
            )}
          </div>

          {/* EACH DRAWING */}

          {results.map((result) => (
            <article
              key={result.task}
              className="surface-card p-4"
            >
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="font-display text-sm font-semibold">
                    {result.label}
                  </p>

                  <p className="text-xs text-muted-foreground">
                    {(
                      result.metrics.durationMs / 1000
                    ).toFixed(1)}
                    s · {result.metrics.strokeCount} strokes ·{" "}
                    {result.metrics.avgSpeed.toFixed(1)} px/s
                  </p>
                </div>

                <p className="font-display text-lg font-semibold tabular-nums text-right">
                  {result.inconclusive
                    ? "Inconclusive"
                    : `${result.probability.toFixed(1)}%`}
                </p>
              </div>

              {result.inconclusive && (
                <div className="mt-3 rounded-lg border border-amber-500/30 bg-amber-500/5 p-3">
                  <p className="text-sm font-medium">
                    Models disagree substantially
                  </p>

                  <p className="mt-1 text-xs text-muted-foreground">
                    A reliable drawing classification cannot be provided
                    for this task.
                  </p>

                  {result.modelDisagreement !== undefined && (
                    <p className="mt-2 text-xs text-muted-foreground">
                      Model disagreement:{" "}
                      {result.modelDisagreement.toFixed(1)}%
                    </p>
                  )}
                </div>
              )}

              {/* MODEL BREAKDOWN FOR ALL TASKS */}

              {(result.pStatic !== undefined ||
                result.pKinematic !== undefined) && (
                <div className="mt-4 rounded-xl border p-3">
                  <p className="font-semibold text-sm">
                    {result.label} model breakdown
                  </p>

                  <div className="mt-3 grid grid-cols-2 gap-3">
                    <div className="rounded-lg bg-muted/60 p-3">
                      <p className="text-xs text-muted-foreground">
                        {getStaticModelName(result.task)}
                      </p>

                      <p className="mt-1 text-xl font-semibold tabular-nums">
                        {result.pStatic !== undefined
                          ? `${result.pStatic.toFixed(1)}%`
                          : "Unavailable"}
                      </p>
                    </div>

                    <div className="rounded-lg bg-muted/60 p-3">
                      <p className="text-xs text-muted-foreground">
                        {getKinematicModelName(result.task)}
                      </p>

                      <p className="mt-1 text-xl font-semibold tabular-nums">
                        {result.pKinematic !== undefined
                          ? `${result.pKinematic.toFixed(1)}%`
                          : "Unavailable"}
                      </p>
                    </div>
                  </div>

                  {/* SELECTED DYNAMIC WEIGHTS */}

                  <div className="mt-3 rounded-lg border border-primary/20 p-3">
                    <p className="text-sm font-semibold">
                      Selected dynamic fusion weights
                    </p>

                    <div className="mt-2 grid grid-cols-2 gap-3">
                      <div>
                        <p className="text-xs text-muted-foreground">
                          Kinematic weight
                        </p>

                        <p className="text-lg font-semibold">
                          {result.selectedKinematicWeight !== undefined
                            ? `${result.selectedKinematicWeight.toFixed(0)}%`
                            : "Unavailable"}
                        </p>
                      </div>

                      <div>
                        <p className="text-xs text-muted-foreground">
                          Static weight
                        </p>

                        <p className="text-lg font-semibold">
                          {result.selectedStaticWeight !== undefined
                            ? `${result.selectedStaticWeight.toFixed(0)}%`
                            : "Unavailable"}
                        </p>
                      </div>
                    </div>

                    <div className="mt-3 grid grid-cols-2 gap-3">
                      <div>
                        <p className="text-xs text-muted-foreground">
                          Kinematic confidence
                        </p>

                        <p className="text-sm font-semibold">
                          {result.kinematicConfidence !== undefined
                            ? `${result.kinematicConfidence.toFixed(1)}%`
                            : "Unavailable"}
                        </p>
                      </div>

                      <div>
                        <p className="text-xs text-muted-foreground">
                          Static confidence
                        </p>

                        <p className="text-sm font-semibold">
                          {result.staticConfidence !== undefined
                            ? `${result.staticConfidence.toFixed(1)}%`
                            : "Unavailable"}
                        </p>
                      </div>
                    </div>

                    {result.fusionMethod && (
                      <p className="mt-3 text-xs text-muted-foreground">
                        Method: {result.fusionMethod}
                      </p>
                    )}
                  </div>
                </div>
              )}

              {/* MOVEMENT FEATURES */}

              <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
                <div className="rounded-lg bg-muted/60 p-2 text-center">
                  <p className="text-[10px] text-muted-foreground">
                    Speed variation
                  </p>

                  <p className="text-sm font-semibold tabular-nums">
                    {result.metrics.speedVariability.toFixed(2)}
                  </p>
                </div>

                <div className="rounded-lg bg-muted/60 p-2 text-center">
                  <p className="text-[10px] text-muted-foreground">
                    Acceleration
                  </p>

                  <p className="text-sm font-semibold tabular-nums">
                    {result.metrics.avgAcceleration.toFixed(1)}
                  </p>
                </div>

                <div className="rounded-lg bg-muted/60 p-2 text-center">
                  <p className="text-[10px] text-muted-foreground">
                    Jerk
                  </p>

                  <p className="text-sm font-semibold tabular-nums">
                    {result.metrics.avgJerk.toFixed(1)}
                  </p>
                </div>

                <div className="rounded-lg bg-muted/60 p-2 text-center">
                  <p className="text-[10px] text-muted-foreground">
                    Pauses
                  </p>

                  <p className="text-sm font-semibold tabular-nums">
                    {result.metrics.pauseCount}
                  </p>
                </div>
              </div>

              <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
                <div className="rounded-lg bg-muted/60 p-2 text-center">
                  <p className="text-[10px] text-muted-foreground">
                    Jerk variation
                  </p>

                  <p className="text-sm font-semibold tabular-nums">
                    {result.metrics.jerkVariability.toFixed(2)}
                  </p>
                </div>

                <div className="rounded-lg bg-muted/60 p-2 text-center">
                  <p className="text-[10px] text-muted-foreground">
                    Max jerk
                  </p>

                  <p className="text-sm font-semibold tabular-nums">
                    {result.metrics.maxJerk.toFixed(1)}
                  </p>
                </div>

                <div className="rounded-lg bg-muted/60 p-2 text-center">
                  <p className="text-[10px] text-muted-foreground">
                    Pause time
                  </p>

                  <p className="text-sm font-semibold tabular-nums">
                    {(
                      result.metrics.pauseDurationMs / 1000
                    ).toFixed(1)}
                    s
                  </p>
                </div>

                <div className="rounded-lg bg-muted/60 p-2 text-center">
                  <p className="text-[10px] text-muted-foreground">
                    Irregularity
                  </p>

                  <p className="text-sm font-semibold tabular-nums">
                    {result.metrics.movementIrregularity.toFixed(1)}
                  </p>
                </div>
              </div>
            </article>
          ))}

          <Disclaimer text="AI screening estimates only — not a medical diagnosis. Movement features are experimental measurements and are not individually diagnostic." />

          {inAssessment ? (
            <Button
              className="h-12 w-full rounded-xl"
              onClick={goToVoice}
            >
              Continue to voice check

              <ArrowRight
                aria-hidden="true"
                className="size-4"
              />
            </Button>
          ) : (
            <div className="grid gap-2 sm:grid-cols-2">
              <Button
                asChild
                variant="outline"
                className="h-11 rounded-xl"
              >
                <Link to="/progress">
                  View progress
                </Link>
              </Button>

              <Button
                className="h-11 rounded-xl"
                onClick={() =>
                  void navigate({
                    to: "/checkin",
                  })
                }
              >
                Back to check-in
              </Button>
            </div>
          )}
        </section>
      </main>
    );
  }

  // ==================================================
  // DRAW / PROCESSING / RESULT
  // ==================================================

  return (
    <main className="pb-8">
      <PageHeader
        eyebrow={`Drawing ${index + 1} of ${DRAWING_TASKS.length}`}
        title={`${current.emoji} ${current.label}`}
        subtitle="Draw naturally. Don't worry about perfection."
      />

      {inAssessment && (
        <AssessmentSteps current={0} />
      )}

      <section className="mx-auto w-full max-w-2xl space-y-4 px-5 pt-4">

        {/* DRAWING */}

        {stage === "draw" && (
          <>
            <p className="text-sm text-muted-foreground">
              {current.instruction}
            </p>

            <DrawingCanvas
              key={current.task}
              task={current.task}
              onFinish={handleFinish}
            />

            <Disclaimer text="Movement is analyzed from the drawing trajectory. AI screening estimates only — not a medical diagnosis." />
          </>
        )}

        {/* PROCESSING */}

        {stage === "processing" && (
          <div className="surface-card flex flex-col items-center gap-3 p-10 text-center">
            <Loader2
              aria-hidden="true"
              className="size-8 animate-spin text-primary motion-reduce:animate-none"
            />

            <p className="font-display text-base font-semibold">
              Analyzing your movement pattern…
            </p>

            <p className="text-sm text-muted-foreground">
              This only takes a moment.
            </p>
          </div>
        )}

        {/* RESULT */}

        {stage === "result" && latest && (
          <>
            <div className="surface-card p-6">
              <div className="flex items-center justify-end gap-3">
                <Sparkles
                  aria-hidden="true"
                  className="size-5 text-lavender"
                />
              </div>

              {/* INCONCLUSIVE OR AVAILABLE RESULT */}

              {latest.inconclusive ? (
                <>
                  <p className="mt-4 text-sm text-muted-foreground">
                    Drawing analysis status
                  </p>

                  <p className="mt-2 font-display text-3xl font-semibold">
                    Inconclusive
                  </p>

                  <p className="mt-2 text-sm text-muted-foreground">
                    The static image and kinematic models disagree
                    substantially. A reliable drawing classification
                    cannot be provided for this task.
                  </p>

                  {latest.modelDisagreement !== undefined && (
                    <p className="mt-2 text-sm text-muted-foreground">
                      Model disagreement:{" "}
                      {latest.modelDisagreement.toFixed(1)}%
                    </p>
                  )}
                </>
              ) : (
                <>
                  <p className="mt-4 text-sm text-muted-foreground">
                    {latest.label} — estimated probability
                  </p>

                  <p className="font-display text-5xl font-semibold tabular-nums">
                    {latest.probability.toFixed(1)}%
                  </p>

                  <p className="mt-1 text-sm text-muted-foreground">
                    Confidence {latest.confidence.toFixed(1)}% ·{" "}
                    {riskCategory(latest.probability)} range
                  </p>
                </>
              )}

              {/* IMAGE + KINEMATIC FUSION */}

              {(latest.pStatic !== undefined ||
                latest.pKinematic !== undefined) && (
                <div className="mt-6 space-y-4 rounded-xl border p-4">
                  <div>
                    <p className="font-display text-base font-semibold">
                      {latest.label} model analysis
                    </p>

                    <p className="mt-1 text-xs text-muted-foreground">
                      Separate experimental model estimates and their
                      combined drawing estimate.
                    </p>
                  </div>

                  {/* STATIC IMAGE MODEL */}

                  <div className="rounded-xl bg-muted/50 p-3">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <p className="text-sm font-semibold">
                          1. Static image model
                        </p>

                        <p className="text-xs text-muted-foreground">
                          {getStaticModelName(latest.task)}
                        </p>
                      </div>

                      <p className="font-display text-xl font-semibold tabular-nums">
                        {latest.pStatic !== undefined
                          ? `${latest.pStatic.toFixed(1)}%`
                          : "N/A"}
                      </p>
                    </div>

                    {latest.pStatic !== undefined && (
                      <div
                        className="mt-3 h-2 overflow-hidden rounded-full bg-background"
                        role="progressbar"
                        aria-label="Static image model probability"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={latest.pStatic}
                      >
                        <div
                          className="h-full rounded-full bg-blue-500"
                          style={{
                            width: `${Math.min(
                              100,
                              Math.max(0, latest.pStatic)
                            )}%`,
                          }}
                        />
                      </div>
                    )}

                    <p className="mt-2 text-xs text-muted-foreground">
                      Analyzes the visual shape and structure of the {latest.task}.
                    </p>
                  </div>

                  {/* KINEMATIC MODEL */}

                  <div className="rounded-xl bg-muted/50 p-3">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <p className="text-sm font-semibold">
                          2. Kinematic trajectory model
                        </p>

                        <p className="text-xs text-muted-foreground">
                          {getKinematicModelName(latest.task)}
                        </p>
                      </div>

                      <p className="font-display text-xl font-semibold tabular-nums">
                        {latest.pKinematic !== undefined
                          ? `${latest.pKinematic.toFixed(1)}%`
                          : "N/A"}
                      </p>
                    </div>

                    {latest.pKinematic !== undefined && (
                      <div
                        className="mt-3 h-2 overflow-hidden rounded-full bg-background"
                        role="progressbar"
                        aria-label="Kinematic model probability"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={latest.pKinematic}
                      >
                        <div
                          className="h-full rounded-full bg-emerald-500"
                          style={{
                            width: `${Math.min(
                              100,
                              Math.max(0, latest.pKinematic)
                            )}%`,
                          }}
                        />
                      </div>
                    )}

                    <p className="mt-2 text-xs text-muted-foreground">
                      Analyzes drawing movement, including position, velocity,
                      acceleration and jerk over time.
                    </p>
                  </div>

                  {/* DYNAMIC FUSION WEIGHTS */}

                  <div className="rounded-xl border border-primary/30 p-3">
                    <p className="text-sm font-semibold">
                      Dynamically selected fusion weights
                    </p>

                    <p className="mt-1 text-xs text-muted-foreground">
                      The weights are selected separately for this drawing
                      using the confidence heuristic of the two models.
                    </p>

                    <div className="mt-3 grid grid-cols-2 gap-3">
                      <div className="rounded-lg bg-muted/60 p-3">
                        <p className="text-xs text-muted-foreground">
                          Kinematic weight
                        </p>

                        <p className="mt-1 font-display text-2xl font-bold tabular-nums">
                          {latest.selectedKinematicWeight !== undefined
                            ? `${latest.selectedKinematicWeight.toFixed(0)}%`
                            : "N/A"}
                        </p>
                      </div>

                      <div className="rounded-lg bg-muted/60 p-3">
                        <p className="text-xs text-muted-foreground">
                          Static weight
                        </p>

                        <p className="mt-1 font-display text-2xl font-bold tabular-nums">
                          {latest.selectedStaticWeight !== undefined
                            ? `${latest.selectedStaticWeight.toFixed(0)}%`
                            : "N/A"}
                        </p>
                      </div>
                    </div>

                    {/* WEIGHT BAR */}

                    {latest.selectedKinematicWeight !== undefined &&
                      latest.selectedStaticWeight !== undefined && (
                        <div
                          className="mt-3 flex h-3 overflow-hidden rounded-full bg-background"
                          aria-label="Selected fusion weights"
                        >
                          <div
                            className="h-full bg-emerald-500"
                            style={{
                              width: `${latest.selectedKinematicWeight}%`,
                            }}
                          />

                          <div
                            className="h-full bg-blue-500"
                            style={{
                              width: `${latest.selectedStaticWeight}%`,
                            }}
                          />
                        </div>
                      )}

                    <div className="mt-3 grid grid-cols-2 gap-3">
                      <div>
                        <p className="text-xs text-muted-foreground">
                          Kinematic confidence
                        </p>

                        <p className="mt-1 text-base font-semibold tabular-nums">
                          {latest.kinematicConfidence !== undefined
                            ? `${latest.kinematicConfidence.toFixed(1)}%`
                            : "N/A"}
                        </p>
                      </div>

                      <div>
                        <p className="text-xs text-muted-foreground">
                          Static confidence
                        </p>

                        <p className="mt-1 text-base font-semibold tabular-nums">
                          {latest.staticConfidence !== undefined
                            ? `${latest.staticConfidence.toFixed(1)}%`
                            : "N/A"}
                        </p>
                      </div>
                    </div>
                  </div>

                  {/* FUSED MODEL */}

                  <div className="rounded-xl border border-primary/30 p-3">
                    <p className="text-sm font-semibold">
                      3. Experimental fused drawing estimate
                    </p>

                    <p className="mt-1 font-display text-3xl font-bold tabular-nums text-primary">
                      {latest.probability.toFixed(1)}%
                    </p>

                    <p className="mt-1 text-xs text-muted-foreground">
                      This is the numerical output of the fusion calculation.
                      It is not a confirmed classification. When the models
                      disagree substantially, the result is marked inconclusive.
                    </p>

                    {latest.fusionMethod && (
                      <p className="mt-2 text-xs text-muted-foreground">
                        Method: {latest.fusionMethod}
                      </p>
                    )}
                  </div>

                  <p className="text-[11px] text-muted-foreground">
                    Confidence-based weighting is heuristic and has not been
                    empirically validated as an optimal weighting method.
                  </p>
                </div>
              )}

              {/* BASIC METRICS */}

              <dl className="mt-4 grid grid-cols-3 gap-3 text-center">
                <div className="rounded-xl bg-muted/60 px-2 py-2">
                  <dt className="text-[11px] text-muted-foreground">
                    Duration
                  </dt>

                  <dd className="font-display text-base font-semibold tabular-nums">
                    {(latest.metrics.durationMs / 1000).toFixed(1)}s
                  </dd>
                </div>

                <div className="rounded-xl bg-muted/60 px-2 py-2">
                  <dt className="text-[11px] text-muted-foreground">
                    Strokes
                  </dt>

                  <dd className="font-display text-base font-semibold tabular-nums">
                    {latest.metrics.strokeCount}
                  </dd>
                </div>

                <div className="rounded-xl bg-muted/60 px-2 py-2">
                  <dt className="text-[11px] text-muted-foreground">
                    Speed
                  </dt>

                  <dd className="font-display text-base font-semibold tabular-nums">
                    {latest.metrics.avgSpeed.toFixed(1)}
                    <span className="text-xs"> px/s</span>
                  </dd>
                </div>
              </dl>

              {/* MOVEMENT FEATURES */}

              <div className="mt-4 grid grid-cols-2 gap-2">
                <div className="rounded-xl bg-muted/60 p-3">
                  <p className="text-xs text-muted-foreground">
                    Speed variability
                  </p>

                  <p className="mt-1 font-display text-lg font-semibold tabular-nums">
                    {latest.metrics.speedVariability.toFixed(2)}
                  </p>
                </div>

                <div className="rounded-xl bg-muted/60 p-3">
                  <p className="text-xs text-muted-foreground">
                    Acceleration
                  </p>

                  <p className="mt-1 font-display text-lg font-semibold tabular-nums">
                    {latest.metrics.avgAcceleration.toFixed(1)}
                  </p>
                </div>

                <div className="rounded-xl bg-muted/60 p-3">
                  <p className="text-xs text-muted-foreground">
                    Average jerk
                  </p>

                  <p className="mt-1 font-display text-lg font-semibold tabular-nums">
                    {latest.metrics.avgJerk.toFixed(1)}
                  </p>
                </div>

                <div className="rounded-xl bg-muted/60 p-3">
                  <p className="text-xs text-muted-foreground">
                    Maximum jerk
                  </p>

                  <p className="mt-1 font-display text-lg font-semibold tabular-nums">
                    {latest.metrics.maxJerk.toFixed(1)}
                  </p>
                </div>

                <div className="rounded-xl bg-muted/60 p-3">
                  <p className="text-xs text-muted-foreground">
                    Jerk variability
                  </p>

                  <p className="mt-1 font-display text-lg font-semibold tabular-nums">
                    {latest.metrics.jerkVariability.toFixed(2)}
                  </p>
                </div>

                <div className="rounded-xl bg-muted/60 p-3">
                  <p className="text-xs text-muted-foreground">
                    Pauses
                  </p>

                  <p className="mt-1 font-display text-lg font-semibold tabular-nums">
                    {latest.metrics.pauseCount}
                  </p>
                </div>
              </div>
            </div>

            <Disclaimer text="AI screening estimate only — not a medical diagnosis. Movement features shown here are experimental measurements and are not individually diagnostic." />

            <Button
              className="h-12 w-full rounded-xl"
              onClick={() => void next()}
            >
              {index < DRAWING_TASKS.length - 1
                ? "Next drawing"
                : "See summary"}

              <ArrowRight
                aria-hidden="true"
                className="size-4"
              />
            </Button>
          </>
        )}
      </section>
    </main>
  );
}
