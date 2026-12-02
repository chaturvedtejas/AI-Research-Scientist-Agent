import { Check, AlertTriangle, Loader2 } from "lucide-react";
import type { StageLogEntry } from "../types/research";

const STAGES = [
  { id: "planning", label: "Research Planner" },
  { id: "paper_search", label: "Paper Search" },
  { id: "paper_processing", label: "PDF Extraction" },
  { id: "paper_analysis", label: "Paper Analysis" },
  { id: "paper_comparison", label: "Comparison" },
  { id: "gap_analysis", label: "Gap Analysis" },
  { id: "experiment_design", label: "Exp. Design" },
  { id: "experiment_execution", label: "Exp. Execution" },
  { id: "report_generation", label: "Report Synthesis" },
];

interface Props {
  currentStage: string;
  status: string;
  progressPct: number;
  runExperiment: boolean;
  logs: StageLogEntry[];
}

export function PipelineProgress({ currentStage, status, progressPct, runExperiment, logs }: Props) {
  const activeStages = runExperiment
    ? STAGES
    : STAGES.filter((s) => s.id !== "experiment_design" && s.id !== "experiment_execution");

  const currentIdx = activeStages.findIndex((s) => s.id === currentStage);
  const isCompleted = status === "completed";
  const isFailed = status === "failed";
  const latestLog = logs.length > 0 ? logs[logs.length - 1] : null;

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Autonomous Research Pipeline</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {latestLog ? latestLog.message : "Waiting to start research workflow."}
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono tabular-nums">
          <span
            className={
              isCompleted
                ? "text-emerald-700 font-medium"
                : isFailed
                  ? "text-rose-700 font-medium"
                  : "text-blue-700 font-medium"
            }
          >
            {isCompleted ? "Completed" : isFailed ? "Failed" : "Running"}
          </span>
          <span className="text-slate-300">/</span>
          <span className="text-slate-700 font-semibold">{progressPct}%</span>
        </div>
      </div>

      <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden mb-5">
        <div
          className={`h-full transition-all duration-300 ${
            isFailed ? "bg-rose-600" : isCompleted ? "bg-emerald-600" : "bg-blue-600"
          }`}
          style={{ width: `${Math.max(4, progressPct)}%` }}
        />
      </div>

      <div className="grid grid-cols-3 sm:grid-cols-5 lg:grid-cols-9 gap-2">
        {activeStages.map((stage, idx) => {
          const done = isCompleted || (currentIdx > idx && !isFailed);
          const active = !isCompleted && !isFailed && stage.id === currentStage;
          const errored = isFailed && stage.id === currentStage;

          return (
            <div
              key={stage.id}
              className={`border rounded-lg px-2.5 py-2 transition-colors ${
                done
                  ? "border-emerald-200 bg-emerald-50/50 text-emerald-900"
                  : active
                    ? "border-blue-300 bg-blue-50/60 text-blue-900"
                    : errored
                      ? "border-rose-300 bg-rose-50/60 text-rose-900"
                      : "border-slate-200 bg-slate-50/50 text-slate-500"
              }`}
            >
              <div className="flex items-center justify-between gap-1 mb-1">
                <span className="text-[11px] font-mono tabular-nums text-slate-400">
                  {String(idx + 1).padStart(2, "0")}
                </span>
                {done && <Check className="w-3.5 h-3.5 text-emerald-600 shrink-0" />}
                {active && <Loader2 className="w-3.5 h-3.5 text-blue-600 animate-spin shrink-0" />}
                {errored && <AlertTriangle className="w-3.5 h-3.5 text-rose-600 shrink-0" />}
              </div>
              <p className="text-xs font-medium leading-tight truncate" title={stage.label}>
                {stage.label}
              </p>
            </div>
          );
        })}
      </div>
    </section>
  );
}
