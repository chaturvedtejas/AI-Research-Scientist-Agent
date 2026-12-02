import { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import {
  AlertCircle,
  BookOpen,
  ChevronRight,
  Download,
  ExternalLink,
  FileText,
  FlaskConical,
  GitCompare,
  History,
  Lightbulb,
  Menu,
  Play,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { ExperimentChart } from "./components/ExperimentChart";
import { PipelineProgress } from "./components/PipelineProgress";
import type { ChunkHit, ResearchSessionDetail, RunSummary } from "./types/research";

type WorkspaceTab = "overview" | "papers" | "comparison" | "gaps_experiment" | "report";

const DEFAULT_DOMAINS = [
  "Machine Learning",
  "Natural Language Processing",
  "Computer Vision",
  "Tabular & Imbalanced Learning",
  "Graph Neural Networks",
  "Reinforcement Learning",
  "Healthcare & Biomedical AI",
  "Efficient & Systems ML",
];

const EXAMPLE_QUESTIONS = [
  "How do class-weighted neural networks and regularized linear baselines compare for imbalanced tabular classification?",
  "What are the trade-offs between parameter-efficient fine-tuning (LoRA) and full fine-tuning for domain-specific NLP tasks?",
  "How effective are gradient boosted trees compared to shallow MLPs on small tabular clinical datasets?",
];

export default function App() {
  const [domains, setDomains] = useState<string[]>(DEFAULT_DOMAINS);
  const [geminiConfigured, setGeminiConfigured] = useState<boolean>(true);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [session, setSession] = useState<ResearchSessionDetail | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("overview");
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(false);

  // Query form state
  const [question, setQuestion] = useState<string>(EXAMPLE_QUESTIONS[0]);
  const [domain, setDomain] = useState<string>("Machine Learning");
  const [maxPapers, setMaxPapers] = useState<number>(5);
  const [runExperiment, setRunExperiment] = useState<boolean>(true);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Paper & chunk inspection state
  const [selectedPaperId, setSelectedPaperId] = useState<string | null>(null);
  const [chunkQuery, setChunkQuery] = useState<string>("");
  const [chunkHits, setChunkHits] = useState<ChunkHit[]>([]);
  const [searchingChunks, setSearchingChunks] = useState<boolean>(false);

  const loadRuns = async () => {
    try {
      const resp = await fetch("/api/runs");
      if (!resp.ok) return;
      const data = (await resp.json()) as { runs: RunSummary[] };
      setRuns(data.runs || []);
    } catch {
      // ignore transient poll errors
    }
  };

  const loadSession = async (runId: string) => {
    try {
      const resp = await fetch(`/api/runs/${runId}`);
      if (!resp.ok) return;
      const data = (await resp.json()) as ResearchSessionDetail;
      setSession(data);
      if (data.papers.length > 0 && !selectedPaperId) {
        setSelectedPaperId(data.papers[0].paper_id);
      }
    } catch {
      // ignore transient error
    }
  };

  useEffect(() => {
    void (async () => {
      try {
        const resp = await fetch("/api/health");
        if (resp.ok) {
          const data = (await resp.json()) as { gemini_configured?: boolean; domains?: string[] };
          if (typeof data.gemini_configured === "boolean") setGeminiConfigured(data.gemini_configured);
          if (Array.isArray(data.domains) && data.domains.length > 0) setDomains(data.domains);
        }
      } catch {
        // ignore
      }
      await loadRuns();
    })();
  }, []);

  // Poll & stream updates while a run is active
  useEffect(() => {
    if (!activeRunId) return;
    void loadSession(activeRunId);

    const es = new EventSource(`/api/runs/${activeRunId}/stream`);
    es.onmessage = () => {
      void loadSession(activeRunId);
      void loadRuns();
    };
    es.onerror = () => {
      es.close();
    };

    const interval = setInterval(() => {
      void loadSession(activeRunId);
      void loadRuns();
    }, 3500);

    return () => {
      es.close();
      clearInterval(interval);
    };
  }, [activeRunId]);

  const handleStartRun = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorBanner(null);
    if (question.trim().length < 10) {
      setErrorBanner("Enter a research question of at least 10 characters.");
      return;
    }

    setSubmitting(true);
    try {
      const resp = await fetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: question.trim(),
          domain,
          max_papers: maxPapers,
          run_experiment: runExperiment,
        }),
      });
      const payload = (await resp.json()) as { run_id?: string; detail?: string };
      if (!resp.ok || !payload.run_id) {
        setErrorBanner(payload.detail || "Unable to start research task.");
        return;
      }
      setSelectedPaperId(null);
      setChunkHits([]);
      setActiveRunId(payload.run_id);
      setActiveTab("overview");
      await loadRuns();
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Network error starting research task.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDeleteRun = async (runId: string) => {
    try {
      await fetch(`/api/runs/${runId}`, { method: "DELETE" });
      if (activeRunId === runId) {
        setActiveRunId(null);
        setSession(null);
      }
      await loadRuns();
    } catch {
      // ignore
    }
  };

  const handleChunkSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!session || chunkQuery.trim().length < 2) return;
    setSearchingChunks(true);
    try {
      const resp = await fetch(
        `/api/runs/${session.run_id}/chunks/search?q=${encodeURIComponent(chunkQuery.trim())}`
      );
      if (resp.ok) {
        const data = (await resp.json()) as { chunks: ChunkHit[] };
        setChunkHits(data.chunks || []);
      }
    } finally {
      setSearchingChunks(false);
    }
  };

  const processedMap = useMemo(() => {
    const map = new Map<string, ResearchSessionDetail["processed_papers"][number]>();
    for (const p of session?.processed_papers || []) map.set(p.paper_id, p);
    return map;
  }, [session]);

  const analysisMap = useMemo(() => {
    const map = new Map<string, ResearchSessionDetail["analyses"][number]>();
    for (const a of session?.analyses || []) map.set(a.paper_id, a);
    return map;
  }, [session]);

  const selectedPaper = useMemo(() => {
    if (!session || session.papers.length === 0) return null;
    return session.papers.find((p) => p.paper_id === selectedPaperId) || session.papers[0];
  }, [session, selectedPaperId]);

  const isRunning = session?.status === "queued" || session?.status === "running";

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Bar: 3-zone contract */}
      <header className="sticky top-0 z-30 bg-white border-b border-slate-200 px-4 lg:px-6 h-14 flex items-center justify-between gap-8">
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => setSidebarOpen((v) => !v)}
            className="lg:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100"
            aria-label="Toggle research history"
          >
            <Menu className="w-5 h-5" />
          </button>
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveRunId(null);
              setSession(null);
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            ResearchMind AI
          </a>
        </div>

        <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
          {(
            [
              ["overview", "Overview"],
              ["papers", "Papers"],
              ["comparison", "Comparison"],
              ["gaps_experiment", "Gaps & Experiment"],
              ["report", "Report"],
            ] as Array<[WorkspaceTab, string]>
          ).map(([tabId, label]) => (
            <button
              key={tabId}
              type="button"
              onClick={() => setActiveTab(tabId)}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                activeTab === tabId
                  ? "text-blue-700 border-blue-600"
                  : "text-slate-600 border-transparent hover:text-slate-900"
              }`}
            >
              {label}
            </button>
          ))}
        </nav>

        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => {
              setActiveRunId(null);
              setSession(null);
              setErrorBanner(null);
            }}
            className="px-4 py-2 text-xs font-semibold text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0"
          >
            New Investigation
          </button>
        </div>
      </header>

      <div className="flex-1 flex relative">
        {/* Sidebar: Research History */}
        <aside
          className={`${
            sidebarOpen ? "fixed inset-y-14 left-0 z-40 block" : "hidden"
          } lg:block w-72 shrink-0 bg-white border-r border-slate-200 overflow-y-auto`}
        >
          <div className="p-4 border-b border-slate-200 flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-700">
              <History className="w-4 h-4 text-slate-500" />
              <span>Research History</span>
            </div>
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              className="lg:hidden p-1 text-slate-400 hover:text-slate-700"
              aria-label="Close sidebar"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="p-3 space-y-1.5">
            {runs.length === 0 ? (
              <p className="text-xs text-slate-500 px-2 py-6 text-center">
                No investigations recorded yet. Submit a research question to begin.
              </p>
            ) : (
              runs.map((run) => {
                const selected = activeRunId === run.run_id;
                return (
                  <div
                    key={run.run_id}
                    className={`group rounded-lg border p-2.5 transition-colors ${
                      selected
                        ? "border-blue-200 bg-blue-50/60"
                        : "border-transparent hover:border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedPaperId(null);
                          setActiveRunId(run.run_id);
                          setSidebarOpen(false);
                        }}
                        className="text-left flex-1 min-w-0"
                      >
                        <p className="text-xs font-medium text-slate-900 line-clamp-2 leading-snug">
                          {run.question}
                        </p>
                        <div className="flex items-center gap-1.5 mt-1.5 text-[11px] text-slate-500 font-mono tabular-nums">
                          <span
                            className={
                              run.status === "completed"
                                ? "text-emerald-700"
                                : run.status === "failed"
                                  ? "text-rose-700"
                                  : "text-blue-700"
                            }
                          >
                            {run.status}
                          </span>
                          <span>·</span>
                          <span>{run.max_papers}p</span>
                          <span>·</span>
                          <span>{run.progress_pct}%</span>
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDeleteRun(run.run_id)}
                        className="opacity-0 group-hover:opacity-100 p-1 text-slate-400 hover:text-rose-600 transition-opacity"
                        title="Delete session"
                        aria-label="Delete session"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </aside>

        {/* Main Workspace */}
        <main className="flex-1 min-w-0 p-4 lg:p-8 max-w-6xl mx-auto w-full space-y-6">
          {!geminiConfigured && (
            <div className="border border-amber-200 bg-amber-50 text-amber-900 rounded-xl p-4 text-sm flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold">Gemini API Key Not Detected</p>
                <p className="text-xs text-amber-800 mt-0.5">
                  Configure <code className="font-mono">GEMINI_API_KEY</code> in AI Studio Secrets or your local <code className="font-mono">.env</code> file to execute live LLM analysis.
                </p>
              </div>
            </div>
          )}

          {errorBanner && (
            <div className="border border-rose-200 bg-rose-50 text-rose-900 rounded-xl p-4 text-sm flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
                <span>{errorBanner}</span>
              </div>
              <button type="button" onClick={() => setErrorBanner(null)} className="text-xs font-medium underline">
                Dismiss
              </button>
            </div>
          )}

          {/* Research Query Console */}
          <section className="bg-white border border-slate-200 rounded-xl p-6">
            <div className="flex flex-wrap items-baseline justify-between gap-4 mb-4">
              <div>
                <h1 className="text-xl font-bold text-slate-900">Autonomous ML Research Workbench</h1>
                <p className="text-sm text-slate-600 mt-0.5">
                  Retrieve verified papers from OpenAlex, arXiv, and Semantic Scholar, extract equations and limitations, detect gaps, and run controlled experiments.
                </p>
              </div>
            </div>

            <form onSubmit={(e) => void handleStartRun(e)} className="space-y-4">
              <div>
                <label htmlFor="research-question" className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Research Question
                </label>
                <textarea
                  id="research-question"
                  rows={3}
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Enter an empirical machine learning research question..."
                  className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
                />
                <div className="flex flex-wrap items-center gap-2 mt-2 text-xs text-slate-500">
                  <span>Presets:</span>
                  {EXAMPLE_QUESTIONS.map((q, idx) => (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => setQuestion(q)}
                      className="text-blue-700 hover:underline text-left"
                    >
                      Example {idx + 1}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 items-end">
                <div>
                  <label htmlFor="domain-select" className="block text-xs font-semibold text-slate-700 mb-1.5">
                    Research Domain
                  </label>
                  <select
                    id="domain-select"
                    value={domain}
                    onChange={(e) => setDomain(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
                  >
                    {domains.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label htmlFor="paper-count" className="block text-xs font-semibold text-slate-700 mb-1.5">
                    Papers to Analyze ({maxPapers})
                  </label>
                  <input
                    id="paper-count"
                    type="range"
                    min={3}
                    max={12}
                    value={maxPapers}
                    onChange={(e) => setMaxPapers(Number(e.target.value))}
                    className="w-full accent-blue-700"
                  />
                </div>

                <div className="flex items-center justify-between gap-4">
                  <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={runExperiment}
                      onChange={(e) => setRunExperiment(e.target.checked)}
                      className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                    />
                    <span>Run Controlled Experiment</span>
                  </label>

                  <button
                    type="submit"
                    disabled={submitting || isRunning}
                    className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-blue-700 rounded-lg hover:bg-blue-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Play className="w-4 h-4" />
                    <span>{submitting ? "Starting..." : "Start Research"}</span>
                  </button>
                </div>
              </div>
            </form>
          </section>

          {/* Active Session Workspace */}
          {session && (
            <>
              <PipelineProgress
                currentStage={session.current_stage}
                status={session.status}
                progressPct={session.progress_pct}
                runExperiment={session.run_experiment}
                logs={session.stage_logs}
              />

              {session.error_message && (
                <div className="border border-rose-200 bg-rose-50 text-rose-900 rounded-xl p-4 text-sm">
                  <p className="font-semibold">Workflow Halted</p>
                  <p className="text-xs mt-1 font-mono">{session.error_message}</p>
                </div>
              )}

              {/* Mobile / Inline Workspace Tab Bar */}
              <div className="flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg overflow-x-auto">
                {(
                  [
                    ["overview", "Overview", FileText],
                    ["papers", `Papers (${session.papers.length})`, BookOpen],
                    ["comparison", "Comparison Matrix", GitCompare],
                    ["gaps_experiment", "Gaps & Experiment", FlaskConical],
                    ["report", "Final Report", Download],
                  ] as const
                ).map(([id, label, Icon]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setActiveTab(id)}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      activeTab === id
                        ? "bg-white text-slate-900 shadow-sm"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span>{label}</span>
                  </button>
                ))}
              </div>

              {/* TAB 1: OVERVIEW */}
              {activeTab === "overview" && (
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  <div className="lg:col-span-2 space-y-6">
                    <div className="bg-white border border-slate-200 rounded-xl p-5">
                      <h3 className="text-sm font-semibold text-slate-900 mb-3">Research Plan & Sub-Questions</h3>
                      {session.plan ? (
                        <div className="space-y-4">
                          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                            <span>Domain: {session.domain}</span>
                            <span>·</span>
                            <span>Task Type: {session.plan.task_type}</span>
                            <span>·</span>
                            <span>Metrics: {session.plan.target_metrics.join(", ")}</span>
                          </div>
                          <ul className="space-y-2 text-sm text-slate-700 list-disc pl-5">
                            {session.plan.sub_questions.map((sq, i) => (
                              <li key={i}>{sq}</li>
                            ))}
                          </ul>
                          <div className="pt-3 border-t border-slate-100">
                            <p className="text-xs font-semibold text-slate-600 mb-1.5">Academic Search Queries</p>
                            <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs font-mono text-slate-600">
                              {session.plan.search_queries.map((q, i) => (
                                <span key={i}>"{q}"</span>
                              ))}
                            </div>
                          </div>
                        </div>
                      ) : (
                        <p className="text-xs text-slate-500">Generating research plan...</p>
                      )}
                    </div>

                    {/* Grounded Paper Chunk Search */}
                    <div className="bg-white border border-slate-200 rounded-xl p-5">
                      <h3 className="text-sm font-semibold text-slate-900 mb-2">Search Indexed Paper Sections</h3>
                      <form onSubmit={(e) => void handleChunkSearch(e)} className="flex gap-2 mb-4">
                        <input
                          type="text"
                          value={chunkQuery}
                          onChange={(e) => setChunkQuery(e.target.value)}
                          placeholder="Search extracted methodology, limitations, or metrics..."
                          className="flex-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-blue-600"
                        />
                        <button
                          type="submit"
                          disabled={searchingChunks}
                          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 whitespace-nowrap shrink-0"
                        >
                          <Search className="w-3.5 h-3.5" />
                          <span>{searchingChunks ? "Searching..." : "Search"}</span>
                        </button>
                      </form>
                      {chunkHits.length > 0 ? (
                        <div className="space-y-3">
                          {chunkHits.map((hit) => {
                            const p = session.papers.find((item) => item.paper_id === hit.paper_id);
                            return (
                              <div key={hit.chunk_id} className="border border-slate-200 rounded-lg p-3 bg-slate-50/50">
                                <div className="flex items-center justify-between text-xs text-slate-500 mb-1 font-mono">
                                  <span>
                                    [{p?.citation_key || "?"}] {hit.section_name} · p.{hit.page_number ?? "?"}
                                  </span>
                                  <span>score {hit.score.toFixed(2)}</span>
                                </div>
                                <p className="text-xs text-slate-700 leading-relaxed">{hit.content}</p>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="text-xs text-slate-500">
                          Query extracted PDF and abstract chunks stored for this investigation.
                        </p>
                      )}
                    </div>
                  </div>

                  {/* Right Summary Column */}
                  <div className="space-y-6">
                    <div className="bg-white border border-slate-200 rounded-xl p-5">
                      <h3 className="text-sm font-semibold text-slate-900 mb-3">Execution Summary</h3>
                      <dl className="space-y-2.5 text-xs">
                        <div className="flex justify-between py-1 border-b border-slate-100">
                          <dt className="text-slate-500">Retrieved Papers</dt>
                          <dd className="font-mono tabular-nums font-semibold text-slate-900">{session.papers.length}</dd>
                        </div>
                        <div className="flex justify-between py-1 border-b border-slate-100">
                          <dt className="text-slate-500">Full PDFs Parsed</dt>
                          <dd className="font-mono tabular-nums font-semibold text-slate-900">
                            {session.processed_papers.filter((p) => p.extraction_source === "full_pdf").length}
                          </dd>
                        </div>
                        <div className="flex justify-between py-1 border-b border-slate-100">
                          <dt className="text-slate-500">Evidence-Backed Gaps</dt>
                          <dd className="font-mono tabular-nums font-semibold text-slate-900">
                            {session.gaps?.evidence_supported_gaps.length ?? 0}
                          </dd>
                        </div>
                        <div className="flex justify-between py-1 border-b border-slate-100">
                          <dt className="text-slate-500">Experiment Verdict</dt>
                          <dd className="font-mono font-semibold text-slate-900">
                            {session.experiment_result?.verdict ?? (session.run_experiment ? "pending" : "skipped")}
                          </dd>
                        </div>
                        <div className="flex justify-between py-1">
                          <dt className="text-slate-500">Citation Audit</dt>
                          <dd className="font-mono font-semibold text-slate-900">
                            {session.report
                              ? session.report.citation_audit_passed
                                ? "Passed"
                                : "Flagged"
                              : "Pending"}
                          </dd>
                        </div>
                      </dl>
                    </div>

                    <div className="bg-white border border-slate-200 rounded-xl p-5">
                      <h3 className="text-sm font-semibold text-slate-900 mb-3">Pipeline Execution Log</h3>
                      <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
                        {session.stage_logs.map((entry, idx) => (
                          <div key={idx} className="text-xs border-b border-slate-100 pb-2 last:border-b-0">
                            <div className="flex items-center justify-between text-[11px] font-mono text-slate-500">
                              <span>{entry.stage}</span>
                              <span>{entry.status}</span>
                            </div>
                            <p className="text-slate-700 mt-0.5">{entry.message}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 2: PAPERS & EXTRACTION */}
              {activeTab === "papers" && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-5 space-y-3">
                    {session.papers.length === 0 ? (
                      <div className="bg-white border border-slate-200 rounded-xl p-6 text-sm text-slate-500">
                        Waiting for academic API retrieval...
                      </div>
                    ) : (
                      session.papers.map((paper) => {
                        const proc = processedMap.get(paper.paper_id);
                        const isSelected = selectedPaper?.paper_id === paper.paper_id;
                        return (
                          <button
                            key={paper.paper_id}
                            type="button"
                            onClick={() => setSelectedPaperId(paper.paper_id)}
                            className={`w-full text-left border rounded-xl p-4 transition-colors ${
                              isSelected
                                ? "border-blue-500 bg-white ring-1 ring-blue-500"
                                : "border-slate-200 bg-white hover:border-slate-300"
                            }`}
                          >
                            <div className="flex items-center justify-between text-xs text-slate-500 mb-1.5 font-mono">
                              <span className="font-semibold text-blue-700">[{paper.citation_key}]</span>
                              <span>
                                {paper.year || "n.d."} · {paper.source_provider} · rel {paper.relevance_score.toFixed(2)}
                              </span>
                            </div>
                            <h4 className="text-sm font-semibold text-slate-900 leading-snug">{paper.title}</h4>
                            <p className="text-xs text-slate-500 mt-1.5 truncate">
                              {paper.authors.slice(0, 3).join(", ")}
                              {paper.authors.length > 3 ? " et al." : ""}
                            </p>
                            <div className="flex items-center justify-between mt-2.5 text-[11px] text-slate-500 font-mono">
                              <span>
                                {proc
                                  ? proc.extraction_source === "full_pdf"
                                    ? `Full PDF (${proc.page_count}p)`
                                    : "Abstract fallback"
                                  : "Pending extraction"}
                              </span>
                              <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
                            </div>
                          </button>
                        );
                      })
                    )}
                  </div>

                  <div className="lg:col-span-7">
                    {selectedPaper ? (
                      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
                        <div>
                          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono mb-2">
                            <span className="font-semibold text-blue-700">[{selectedPaper.citation_key}]</span>
                            <span>·</span>
                            <span>{selectedPaper.venue || "Preprint"}</span>
                            <span>·</span>
                            <span>Citations: {selectedPaper.citation_count}</span>
                            {selectedPaper.doi && (
                              <>
                                <span>·</span>
                                <span>DOI: {selectedPaper.doi}</span>
                              </>
                            )}
                          </div>
                          <h3 className="text-lg font-bold text-slate-900 leading-snug">{selectedPaper.title}</h3>
                          <p className="text-xs text-slate-600 mt-1">{selectedPaper.authors.join(", ")}</p>

                          <div className="flex flex-wrap items-center gap-4 mt-3 text-xs">
                            <a
                              href={selectedPaper.source_url}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-1 text-blue-700 hover:underline font-medium"
                            >
                              <span>Source Record</span>
                              <ExternalLink className="w-3.5 h-3.5" />
                            </a>
                            {selectedPaper.pdf_url && (
                              <a
                                href={selectedPaper.pdf_url}
                                target="_blank"
                                rel="noreferrer"
                                className="inline-flex items-center gap-1 text-blue-700 hover:underline font-medium"
                              >
                                <span>Open-Access PDF</span>
                                <ExternalLink className="w-3.5 h-3.5" />
                              </a>
                            )}
                          </div>
                        </div>

                        {(() => {
                          const analysis = analysisMap.get(selectedPaper.paper_id);
                          const proc = processedMap.get(selectedPaper.paper_id);
                          return (
                            <>
                              {analysis ? (
                                <div className="space-y-4 border-t border-slate-200 pt-4 text-sm">
                                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                    <div>
                                      <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Research Problem</h4>
                                      <p className="text-slate-800 mt-1 text-xs leading-relaxed">{analysis.research_problem}</p>
                                    </div>
                                    <div>
                                      <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Proposed Solution</h4>
                                      <p className="text-slate-800 mt-1 text-xs leading-relaxed">{analysis.proposed_solution}</p>
                                    </div>
                                    <div>
                                      <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Model Architecture</h4>
                                      <p className="text-slate-800 mt-1 text-xs leading-relaxed">{analysis.model_architecture}</p>
                                    </div>
                                    <div>
                                      <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Reported Results (Authors)</h4>
                                      <p className="text-slate-800 mt-1 text-xs leading-relaxed">{analysis.reported_results}</p>
                                    </div>
                                  </div>

                                  <div>
                                    <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Experimental Methodology</h4>
                                    <p className="text-slate-800 mt-1 text-xs leading-relaxed">{analysis.experimental_methodology}</p>
                                  </div>

                                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                    <div>
                                      <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Datasets & Metrics</h4>
                                      <p className="text-xs text-slate-700 mt-1">
                                        Datasets: {analysis.datasets.join(", ") || "Not specified"}
                                      </p>
                                      <p className="text-xs text-slate-700 mt-1">
                                        Metrics: {analysis.evaluation_metrics.join(", ") || "Not specified"}
                                      </p>
                                    </div>
                                    <div>
                                      <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Limitations</h4>
                                      <ul className="list-disc pl-4 text-xs text-slate-700 mt-1 space-y-1">
                                        {analysis.limitations.map((lim, i) => (
                                          <li key={i}>{lim}</li>
                                        ))}
                                      </ul>
                                    </div>
                                  </div>

                                  {analysis.equation_explanations.length > 0 && (
                                    <div>
                                      <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-2">Extracted Equations</h4>
                                      <div className="space-y-2">
                                        {analysis.equation_explanations.map((eq, i) => (
                                          <div key={i} className="border border-slate-200 rounded-lg p-2.5 bg-slate-50 text-xs">
                                            <code className="font-mono text-slate-900 block mb-1">{eq.latex_or_raw}</code>
                                            <p className="text-slate-600">
                                              {eq.meaning} {eq.page_number ? `(p. ${eq.page_number})` : ""}
                                            </p>
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                </div>
                              ) : (
                                <p className="text-xs text-slate-500 border-t border-slate-200 pt-4">
                                  Structured Gemini analysis pending...
                                </p>
                              )}

                              {proc && proc.sections.length > 0 && (
                                <div className="border-t border-slate-200 pt-4">
                                  <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-2">
                                    Extracted Paper Sections ({proc.extraction_source})
                                  </h4>
                                  <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                                    {proc.sections.map((sec, i) => (
                                      <details key={i} className="border border-slate-200 rounded-lg px-3 py-2 text-xs">
                                        <summary className="cursor-pointer font-medium text-slate-800 flex justify-between">
                                          <span className="capitalize">{sec.section_name.replace(/_/g, " ")}</span>
                                          <span className="font-mono text-slate-400">
                                            pp. {sec.page_start ?? "?"}-{sec.page_end ?? "?"}
                                          </span>
                                        </summary>
                                        <p className="mt-2 text-slate-600 leading-relaxed whitespace-pre-wrap">
                                          {sec.content.slice(0, 1800)}
                                        </p>
                                      </details>
                                    ))}
                                  </div>
                                </div>
                              )}
                            </>
                          );
                        })()}
                      </div>
                    ) : (
                      <div className="bg-white border border-slate-200 rounded-xl p-6 text-sm text-slate-500">
                        Select a paper to inspect extracted sections and AI analysis.
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* TAB 3: COMPARISON MATRIX */}
              {activeTab === "comparison" && (
                <div className="space-y-6">
                  {session.comparison ? (
                    <>
                      <div className="bg-white border border-slate-200 rounded-xl p-5">
                        <h3 className="text-sm font-semibold text-slate-900 mb-2">Cross-Paper Synthesis</h3>
                        <p className="text-sm text-slate-700 leading-relaxed">{session.comparison.cross_paper_synthesis}</p>
                      </div>

                      {session.comparison.metric_compatibility_notes.length > 0 && (
                        <div className="bg-amber-50/70 border border-amber-200 rounded-xl p-5 space-y-2">
                          <h3 className="text-sm font-semibold text-amber-950">Metric Compatibility Guardrails</h3>
                          {session.comparison.metric_compatibility_notes.map((note, idx) => (
                            <p key={idx} className="text-xs text-amber-900 leading-relaxed">
                              <strong className="font-semibold">{note.metric_group}</strong> ({note.comparable_papers.join(", ")}):{" "}
                              {note.incompatible_warning}
                            </p>
                          ))}
                        </div>
                      )}

                      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
                        <div className="overflow-x-auto">
                          <table className="w-full text-left border-collapse text-xs">
                            <thead>
                              <tr className="bg-slate-50 border-b border-slate-200 text-slate-700">
                                <th className="py-3 px-4 font-semibold">Paper</th>
                                <th className="py-3 px-4 font-semibold">Objective</th>
                                <th className="py-3 px-4 font-semibold">Models</th>
                                <th className="py-3 px-4 font-semibold">Datasets</th>
                                <th className="py-3 px-4 font-semibold">Methodology</th>
                                <th className="py-3 px-4 font-semibold">Metrics</th>
                                <th className="py-3 px-4 font-semibold">Reported Results</th>
                                <th className="py-3 px-4 font-semibold">Limitations</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-200">
                              {session.comparison.rows.map((row) => (
                                <tr key={row.paper_id} className="hover:bg-slate-50/60 align-top">
                                  <td className="py-3 px-4 min-w-[180px]">
                                    <span className="font-mono font-semibold text-blue-700">[{row.citation_key}]</span>{" "}
                                    <span className="font-medium text-slate-900">{row.paper_title}</span>
                                    <div className="text-[11px] text-slate-400 font-mono mt-0.5">{row.year || "n.d."}</div>
                                  </td>
                                  <td className="py-3 px-4 min-w-[160px] text-slate-700">{row.research_objective}</td>
                                  <td className="py-3 px-4 min-w-[140px] text-slate-700">{row.models_used}</td>
                                  <td className="py-3 px-4 min-w-[130px] text-slate-700">{row.datasets}</td>
                                  <td className="py-3 px-4 min-w-[160px] text-slate-700">{row.methodology}</td>
                                  <td className="py-3 px-4 min-w-[120px] font-mono text-slate-700">{row.evaluation_metrics}</td>
                                  <td className="py-3 px-4 min-w-[160px] text-slate-700">{row.reported_results}</td>
                                  <td className="py-3 px-4 min-w-[160px] text-slate-700">{row.limitations}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </>
                  ) : (
                    <div className="bg-white border border-slate-200 rounded-xl p-6 text-sm text-slate-500">
                      Comparison matrix will appear once paper analyses complete.
                    </div>
                  )}
                </div>
              )}

              {/* TAB 4: GAPS & EXPERIMENT */}
              {activeTab === "gaps_experiment" && (
                <div className="space-y-6">
                  {/* Gaps Section */}
                  <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
                    <div className="flex items-center gap-2">
                      <Lightbulb className="w-4 h-4 text-blue-700" />
                      <h3 className="text-base font-semibold text-slate-900">Evidence-Grounded Research Gaps</h3>
                    </div>

                    {session.gaps ? (
                      <div className="space-y-4">
                        {session.gaps.selected_opportunity && (
                          <div className="border border-blue-200 bg-blue-50/50 rounded-lg p-4 text-xs text-slate-800">
                            <span className="font-semibold text-blue-900 block mb-1">Selected Research Opportunity</span>
                            {session.gaps.selected_opportunity}
                          </div>
                        )}

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                          {session.gaps.evidence_supported_gaps.map((gap) => (
                            <div key={gap.gap_id} className="border border-slate-200 rounded-lg p-4 space-y-2.5">
                              <div className="flex items-center justify-between text-[11px] font-mono text-slate-500">
                                <span className="capitalize">{gap.category.replace(/_/g, " ")}</span>
                                <span>Testability: {gap.local_testability_score}/5</span>
                              </div>
                              <h4 className="text-sm font-semibold text-slate-900">{gap.title}</h4>
                              <div className="text-xs text-slate-700">
                                <span className="font-semibold text-slate-900">Observed Evidence: </span>
                                {gap.evidence_observation}
                              </div>
                              <div className="text-xs text-slate-700">
                                <span className="font-semibold text-blue-800">AI Hypothesis: </span>
                                {gap.ai_hypothesis}
                              </div>
                              <div className="text-[11px] font-mono text-blue-700 pt-1">
                                Supporting Citations: {gap.supporting_citation_keys.map((k) => `[${k}]`).join(", ")}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    ) : (
                      <p className="text-xs text-slate-500">Gap analysis pending...</p>
                    )}
                  </div>

                  {/* Experiment Design & Results */}
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
                      <h3 className="text-sm font-semibold text-slate-900">Experimental Proposal</h3>
                      {session.experiment_design ? (
                        <dl className="space-y-2.5 text-xs">
                          <div>
                            <dt className="font-semibold text-slate-500">Research Hypothesis</dt>
                            <dd className="text-slate-800 mt-0.5">{session.experiment_design.research_hypothesis}</dd>
                          </div>
                          <div className="grid grid-cols-2 gap-3 pt-1">
                            <div>
                              <dt className="font-semibold text-slate-500">Template</dt>
                              <dd className="font-mono text-slate-800 mt-0.5">{session.experiment_design.template_id}</dd>
                            </div>
                            <div>
                              <dt className="font-semibold text-slate-500">Random Seed</dt>
                              <dd className="font-mono tabular-nums text-slate-800 mt-0.5">
                                {session.experiment_design.random_seed}
                              </dd>
                            </div>
                          </div>
                          <div>
                            <dt className="font-semibold text-slate-500">Baseline Model</dt>
                            <dd className="text-slate-800 mt-0.5">{session.experiment_design.baseline_model}</dd>
                          </div>
                          <div>
                            <dt className="font-semibold text-slate-500">Proposed Approach</dt>
                            <dd className="text-slate-800 mt-0.5">{session.experiment_design.proposed_approach}</dd>
                          </div>
                          <div>
                            <dt className="font-semibold text-slate-500">Expected Challenges</dt>
                            <dd className="text-slate-700 mt-0.5">
                              {session.experiment_design.expected_challenges.join("; ")}
                            </dd>
                          </div>
                        </dl>
                      ) : (
                        <p className="text-xs text-slate-500">
                          {session.run_experiment ? "Experiment design pending..." : "Experiment execution disabled for this run."}
                        </p>
                      )}
                    </div>

                    <div className="space-y-4">
                      {session.experiment_result ? (
                        <>
                          <ExperimentChart result={session.experiment_result} />
                          <div className="bg-white border border-slate-200 rounded-xl p-5 text-xs space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="font-semibold text-slate-900">Empirical Verdict</span>
                              <span
                                className={`font-mono font-semibold uppercase ${
                                  session.experiment_result.verdict === "supported"
                                    ? "text-emerald-700"
                                    : session.experiment_result.verdict === "refuted"
                                      ? "text-rose-700"
                                      : "text-amber-700"
                                }`}
                              >
                                {session.experiment_result.verdict}
                              </span>
                            </div>
                            <p className="text-slate-700 leading-relaxed">{session.experiment_result.verdict_rationale}</p>
                            <div className="pt-2 border-t border-slate-100 flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-slate-500 tabular-nums">
                              <span>Source: {session.experiment_result.dataset_source}</span>
                              <span>Time: {session.experiment_result.training_time_sec}s</span>
                              <span>Seed: {session.experiment_result.random_seed}</span>
                            </div>
                          </div>
                        </>
                      ) : (
                        <div className="bg-white border border-slate-200 rounded-xl p-6 text-xs text-slate-500">
                          {session.run_experiment
                            ? "Controlled ML experiment results will appear here after execution."
                            : "Experiment execution was skipped."}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 5: FINAL REPORT */}
              {activeTab === "report" && (
                <div className="space-y-4">
                  {session.report ? (
                    <>
                      <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
                        <div className="text-xs text-slate-600 flex items-center gap-3">
                          <span className="font-semibold text-slate-900">Citation Audit:</span>
                          <span className={session.report.citation_audit_passed ? "text-emerald-700 font-mono font-semibold" : "text-amber-700 font-mono font-semibold"}>
                            {session.report.citation_audit_passed ? "Passed (100% Verified)" : `Flagged (${session.report.unverified_citations.join(", ")})`}
                          </span>
                          <span>·</span>
                          <span className="font-mono">{session.report.bibliography.length} Verified References</span>
                        </div>
                        <div className="flex items-center gap-2.5">
                          <a
                            href={`/api/runs/${session.run_id}/report/export?format=markdown`}
                            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 whitespace-nowrap shrink-0"
                          >
                            <Download className="w-3.5 h-3.5" />
                            <span>Download Markdown</span>
                          </a>
                          <a
                            href={`/api/runs/${session.run_id}/report/export?format=pdf`}
                            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-blue-700 rounded-lg hover:bg-blue-800 whitespace-nowrap shrink-0"
                          >
                            <Download className="w-3.5 h-3.5" />
                            <span>Download PDF</span>
                          </a>
                        </div>
                      </div>

                      <article className="bg-white border border-slate-200 rounded-xl p-6 lg:p-10 prose-report max-w-none">
                        <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
                          {session.report.markdown_content}
                        </ReactMarkdown>
                      </article>
                    </>
                  ) : (
                    <div className="bg-white border border-slate-200 rounded-xl p-8 text-sm text-slate-500">
                      Final structured research report is generated after literature analysis, gap detection, and experimentation complete.
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
