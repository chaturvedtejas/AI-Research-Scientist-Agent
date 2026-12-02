export interface RunSummary {
  run_id: string;
  question: string;
  domain: string;
  max_papers: number;
  run_experiment: boolean | number;
  status: "queued" | "running" | "completed" | "partial_completed" | "failed" | "cancelled";
  current_stage: string;
  progress_pct: number;
  created_at: string;
  completed_at: string | null;
}

export interface ResearchPlan {
  research_question: string;
  domain: string;
  sub_questions: string[];
  search_queries: string[];
  task_type: string;
  target_metrics: string[];
  inclusion_notes?: string;
}

export interface PaperRecord {
  paper_id: string;
  citation_key: string;
  title: string;
  authors: string[];
  year: number | null;
  published_date: string | null;
  venue: string | null;
  doi: string | null;
  arxiv_id: string | null;
  source_provider: "openalex" | "arxiv" | "semantic_scholar";
  source_url: string;
  pdf_url: string | null;
  abstract: string;
  citation_count: number;
  relevance_score: number;
}

export interface ExtractedSection {
  section_name: string;
  content: string;
  page_start: number | null;
  page_end: number | null;
}

export interface EquationItem {
  latex_or_raw: string;
  meaning: string;
  page_number: number | null;
}

export interface ProcessedPaper {
  paper_id: string;
  extraction_source: "full_pdf" | "abstract_only";
  local_pdf_path: string | null;
  page_count: number;
  sections: ExtractedSection[];
  equations_raw: EquationItem[];
  references_raw: string[];
  chunk_count: number;
  extraction_notes: string;
}

export interface PaperAnalysis {
  paper_id: string;
  citation_key: string;
  paper_title: string;
  research_problem: string;
  proposed_solution: string;
  model_architecture: string;
  datasets: string[];
  experimental_methodology: string;
  evaluation_metrics: string[];
  reported_results: string;
  equation_explanations: EquationItem[];
  limitations: string[];
  potential_improvements: string[];
  evidence_level: "full_pdf" | "abstract_only";
}

export interface ComparisonRow {
  citation_key: string;
  paper_id: string;
  paper_title: string;
  year: number | null;
  research_objective: string;
  models_used: string;
  datasets: string;
  methodology: string;
  evaluation_metrics: string;
  reported_results: string;
  limitations: string;
}

export interface MetricCompatibilityNote {
  metric_group: string;
  comparable_papers: string[];
  incompatible_warning: string;
}

export interface PaperComparisonReport {
  rows: ComparisonRow[];
  metric_compatibility_notes: MetricCompatibilityNote[];
  cross_paper_synthesis: string;
}

export interface ResearchGapItem {
  gap_id: string;
  category: string;
  title: string;
  evidence_observation: string;
  ai_hypothesis: string;
  supporting_citation_keys: string[];
  supporting_paper_ids: string[];
  local_testability_score: number;
}

export interface GapAnalysisReport {
  evidence_supported_gaps: ResearchGapItem[];
  research_opportunities: string[];
  selected_opportunity: string;
  unsupported_claims_flagged: string[];
}

export interface ExperimentDesign {
  template_id: string;
  dataset_id: string;
  dataset_source: string;
  research_hypothesis: string;
  baseline_model: string;
  proposed_approach: string;
  training_config: Record<string, unknown>;
  evaluation_metrics: string[];
  expected_challenges: string[];
  random_seed: number;
}

export interface ExperimentExecutionResult {
  status: "completed" | "failed" | "skipped";
  template_id: string;
  dataset_name: string;
  dataset_source: string;
  dataset_shape: string;
  baseline_model: string;
  proposed_model: string;
  training_config: Record<string, unknown>;
  random_seed: number;
  training_time_sec: number;
  primary_metric_name: string;
  baseline_metrics: Record<string, number>;
  proposed_metrics: Record<string, number>;
  metric_deltas: Record<string, number>;
  verdict: "supported" | "refuted" | "inconclusive" | "failed" | "not_run";
  verdict_rationale: string;
  error_message?: string | null;
}

export interface BibliographyEntry {
  citation_key: string;
  paper_id: string;
  title: string;
  authors: string[];
  year: number | null;
  venue: string | null;
  doi: string | null;
  source_url: string;
  pdf_url: string | null;
}

export interface ResearchReport {
  markdown_content: string;
  bibliography: BibliographyEntry[];
  citation_audit_passed: boolean;
  unverified_citations: string[];
}

export interface StageLogEntry {
  stage: string;
  status: "started" | "completed" | "warning" | "failed";
  message: string;
  timestamp: string;
}

export interface ResearchSessionDetail {
  run_id: string;
  question: string;
  domain: string;
  max_papers: number;
  run_experiment: boolean;
  status: string;
  current_stage: string;
  progress_pct: number;
  plan: ResearchPlan | null;
  papers: PaperRecord[];
  processed_papers: ProcessedPaper[];
  analyses: PaperAnalysis[];
  comparison: PaperComparisonReport | null;
  gaps: GapAnalysisReport | null;
  experiment_design: ExperimentDesign | null;
  experiment_result: ExperimentExecutionResult | null;
  report: ResearchReport | null;
  stage_logs: StageLogEntry[];
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface ChunkHit {
  chunk_id: string;
  paper_id: string;
  section_name: string;
  page_number: number | null;
  content: string;
  score: number;
}
