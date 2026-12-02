import type { ExperimentExecutionResult } from "../types/research";

interface Props {
  result: ExperimentExecutionResult;
}

export function ExperimentChart({ result }: Props) {
  const metricKeys = Object.keys(result.baseline_metrics || {});
  if (metricKeys.length === 0) {
    return (
      <div className="border border-slate-200 rounded-lg p-4 text-xs text-slate-500 bg-slate-50">
        No numeric experiment metrics were recorded.
      </div>
    );
  }

  const isErrorMetric = (name: string) => name.toLowerCase().includes("rmse") || name.toLowerCase().includes("mae");
  const maxValue = Math.max(
    1,
    ...metricKeys.flatMap((k) => [result.baseline_metrics[k] ?? 0, result.proposed_metrics[k] ?? 0])
  );

  return (
    <div className="border border-slate-200 rounded-xl bg-white p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <h4 className="text-sm font-semibold text-slate-900">Baseline vs. Proposed Empirical Metrics</h4>
          <p className="text-xs text-slate-500 mt-0.5">
            {result.dataset_name} · {result.dataset_shape} · Seed {result.random_seed}
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-slate-400 inline-block" />
            Baseline
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-blue-600 inline-block" />
            Proposed
          </span>
        </div>
      </div>

      <div className="space-y-4">
        {metricKeys.map((key) => {
          const baseVal = result.baseline_metrics[key] ?? 0;
          const propVal = result.proposed_metrics[key] ?? 0;
          const delta = result.metric_deltas[key] ?? Number((propVal - baseVal).toFixed(4));
          const scaleMax = maxValue <= 1.05 ? 1.0 : maxValue * 1.1;
          const basePct = Math.min(100, Math.max(2, (baseVal / scaleMax) * 100));
          const propPct = Math.min(100, Math.max(2, (propVal / scaleMax) * 100));
          const improved = isErrorMetric(key) ? delta < 0 : delta > 0;

          return (
            <div key={key} className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono font-medium text-slate-700 uppercase">{key.replace(/_/g, " ")}</span>
                <div className="flex items-center gap-3 font-mono tabular-nums">
                  <span className="text-slate-500">Base: {baseVal.toFixed(4)}</span>
                  <span className="text-slate-900 font-semibold">Prop: {propVal.toFixed(4)}</span>
                  <span className={improved ? "text-emerald-700 font-medium" : delta === 0 ? "text-slate-500" : "text-rose-700 font-medium"}>
                    {delta >= 0 ? `+${delta.toFixed(4)}` : delta.toFixed(4)}
                  </span>
                </div>
              </div>
              <div className="space-y-1">
                <div className="h-2.5 w-full bg-slate-100 rounded-sm overflow-hidden">
                  <div className="h-full bg-slate-400 rounded-sm transition-all duration-300" style={{ width: `${basePct}%` }} />
                </div>
                <div className="h-2.5 w-full bg-slate-100 rounded-sm overflow-hidden">
                  <div className="h-full bg-blue-600 rounded-sm transition-all duration-300" style={{ width: `${propPct}%` }} />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
