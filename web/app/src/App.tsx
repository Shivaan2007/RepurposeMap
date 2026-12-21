import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { apiClient } from "./api.js";
import { AboutView } from "./components/AboutView.js";
import { BiologyView } from "./components/BiologyView.js";
import { BriefView } from "./components/BriefView.js";
import { CandidatesView } from "./components/CandidatesView.js";
import { CompareView } from "./components/CompareView.js";
import { EvidenceView } from "./components/EvidenceView.js";
import type { EvidenceRequest } from "./components/EvidenceView.js";
import { HomeView } from "./components/HomeView.js";
import { NotebookView } from "./components/NotebookView.js";
import { OverviewView } from "./components/OverviewView.js";
import { SystemView } from "./components/SystemView.js";
import { TargetsView } from "./components/TargetsView.js";
import type { TargetRequest } from "./components/TargetsView.js";
import { ContextBar } from "./components/shell/ContextBar.js";
import { ContextPane } from "./components/shell/ContextPane.js";
import { exampleDiseases } from "./components/shell/DiseasePicker.js";
import { Sidebar, healthOf } from "./components/shell/Sidebar.js";
import { useHashView } from "./hooks/useHashView.js";
import { useLookup } from "./hooks/useLookup.js";
import type { View } from "./hooks/useHashView.js";
import { useNotebook } from "./hooks/useNotebook.js";
import { useTheme } from "./hooks/useTheme.js";
import { track } from "./lib/analytics.js";
import { candidateContextKey, contextFor } from "./lib/candidateContext.js";
import type { CandidateContextResponse } from "./components/CandidateContext.js";
import { describeLookupFailure } from "./components/ui.js";
import { intermediates } from "./lib/pathModel.js";
import { loadRecent, pushRecent, saveRecent } from "./lib/recent.js";
import { buildBriefDoc } from "./lib/researchBrief.js";
import { evidenceKey, scoreOf } from "./lib/types.js";
import type { CandidateDrug, EvidenceMeta, Pin, QueryState, SelectedCandidate, SupportedDiseaseSummary, SystemInfoResponse } from "./lib/types.js";

const MAX_PINS = 4;
const PANE_VIEWS: View[] = ["overview", "candidates", "biology", "targets", "evidence", "compare"];

export function App() {
  const { choice: theme, cycle: cycleTheme } = useTheme();
  const notebook = useNotebook();
  const [view, setView] = useHashView();

  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | null>(null);
  const [systemInfoError, setSystemInfoError] = useState<string | null>(null);
  const [supported, setSupported] = useState<SupportedDiseaseSummary[] | null>(null);
  const [waking, setWaking] = useState(false);

  const [disease, setDisease] = useState("");
  const [queryState, setQueryState] = useState<QueryState>({ phase: "idle" });
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pins, setPins] = useState<Pin[]>([]);
  const [evidenceRequest, setEvidenceRequest] = useState<EvidenceRequest | null>(null);
  const [targetRequest, setTargetRequest] = useState<TargetRequest | null>(null);
  const [evidenceByKey, setEvidenceByKey] = useState<Record<string, EvidenceMeta>>({});
  const [lastEvidence, setLastEvidence] = useState<EvidenceMeta | null>(null);
  const [recent, setRecent] = useState<string[]>(() => loadRecent());
  const [navOpen, setNavOpen] = useState(false);
  const rankToken = useRef(0);

  // The free host sleeps when idle and takes up to a minute to wake: keep trying, and say so, before calling it unreachable.
  useEffect(() => {
    let cancelled = false;
    const attempt = (n: number) => {
      apiClient
        .systemInfo()
        .then((info) => {
          if (cancelled) return;
          setSystemInfo(info);
          setSystemInfoError(null);
          setWaking(false);
        })
        .catch(() => {
          if (cancelled) return;
          if (n >= 8) {
            setWaking(false);
            setSystemInfoError("Unreachable");
            return;
          }
          setWaking(true);
          window.setTimeout(() => attempt(n + 1), 6000);
        });
    };
    attempt(0);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    track("session_started");
    apiClient
      .listSupportedDiseases()
      .then((response) => setSupported(response.diseases ?? []))
      .catch(() => setSupported([]));
  }, []);

  const rank = useCallback(
    async (name: string) => {
      const mine = ++rankToken.current;
      track("disease_searched");
      setDisease(name);
      setPins([]);
      setSelectedId(null);
      setQueryState({ phase: "loading" });
      setView("overview");
      setRecent((current) => {
        const next = pushRecent(current, name);
        saveRecent(next);
        return next;
      });
      try {
        const result = await apiClient.rankCandidates({ disease_name: name, top_k: 10 });
        if (mine === rankToken.current) setQueryState({ phase: "done", result });
      } catch {
        if (mine === rankToken.current) setQueryState({ phase: "error", message: "Could not reach the ranking API." });
      }
    },
    [setView],
  );

  const ranking = queryState.phase === "done" ? queryState.result : null;
  const candidates = useMemo<CandidateDrug[]>(() => (ranking && ranking.model_status !== "not_available" ? (ranking.candidates ?? []) : []), [ranking]);
  const maxScore = useMemo(() => Math.max(0, ...candidates.map((candidate) => scoreOf(candidate) ?? 0)), [candidates]);

  // Open Targets disease context for every ranked drug, fetched once per ranking and kept for the page's life.
  const candidateContext = useLookup<CandidateContextResponse>("candidate-context");
  const runCandidateContext = candidateContext.run;
  useEffect(() => {
    if (!disease || candidates.length === 0) return;
    const names = candidates.map((candidate) => candidate.drug_name);
    void runCandidateContext(
      candidateContextKey(disease, names),
      () => apiClient.lookupCandidateContext({ disease_name: disease, drug_names: names }),
      (error) => describeLookupFailure(error, "Open Targets context"),
    );
  }, [disease, candidates, runCandidateContext]);
  const contextState =
    candidateContext.key !== null && disease && candidateContext.key === candidateContextKey(disease, candidates.map((candidate) => candidate.drug_name)) ? candidateContext.state : ({ phase: "idle" } as const);
  const contexts = contextState.phase === "done" ? contextState.result.context.candidates : null;

  const selectedIndex = selectedId ? candidates.findIndex((candidate) => candidate.drug_id === selectedId) : -1;
  const selectedCandidate = selectedIndex >= 0 ? (candidates[selectedIndex] ?? null) : null;
  const selected: SelectedCandidate | null = selectedCandidate
    ? { drugId: selectedCandidate.drug_id, drugName: selectedCandidate.drug_name, rank: selectedIndex + 1, score: scoreOf(selectedCandidate), pathCount: (selectedCandidate.explanation_paths ?? []).length }
    : null;

  const selectCandidate = useCallback((candidate: CandidateDrug) => {
    track("candidate_opened");
    setSelectedId(candidate.drug_id);
  }, []);
  const selectRank = useCallback(
    (position: number) => {
      const candidate = candidates[position - 1];
      if (candidate) selectCandidate(candidate);
    },
    [candidates, selectCandidate],
  );

  const togglePin = useCallback((pin: Pin) => {
    track("comparison_used");
    setPins((current) => {
      if (current.some((existing) => existing.drugId === pin.drugId)) return current.filter((existing) => existing.drugId !== pin.drugId);
      return current.length >= MAX_PINS ? current : [...current, pin];
    });
  }, []);

  const addByName = useCallback((drugName: string) => {
    setPins((current) => {
      const drugId = `name:${drugName.toLowerCase()}`;
      if (current.length >= MAX_PINS || current.some((existing) => existing.drugId === drugId || existing.drugName.toLowerCase() === drugName.toLowerCase())) return current;
      return [...current, { drugId, drugName, rank: null, score: null }];
    });
  }, []);

  const recordEvidence = useCallback((meta: EvidenceMeta) => {
    setEvidenceByKey((current) => ({ ...current, [evidenceKey(meta.drug, meta.disease)]: meta }));
    setLastEvidence(meta);
  }, []);

  const openEvidence = useCallback(
    (drug: string) => {
      track("evidence_opened");
      setEvidenceRequest({ drug, disease, nonce: Date.now() });
      setView("evidence");
    },
    [disease, setView],
  );

  const openTarget = useCallback(
    (gene: string) => {
      setTargetRequest({ gene, nonce: Date.now() });
      setView("targets");
    },
    [setView],
  );

  const pathGenes = useMemo(() => (selectedCandidate ? intermediates(selectedCandidate.explanation_paths ?? []).filter((node) => node.type.toLowerCase().includes("gene")).map((node) => node.name) : []), [selectedCandidate]);

  const evidenceForSelected = selected ? (evidenceByKey[evidenceKey(selected.drugName, disease)] ?? null) : null;
  const sameDisease = (e: EvidenceMeta | null) => (e && e.disease.trim().toLowerCase() === disease.trim().toLowerCase() ? e : null);
  const currentEvidence = sameDisease(lastEvidence);
  const contextEvidence = evidenceForSelected ?? currentEvidence;

  const briefDoc = useMemo(
    () =>
      buildBriefDoc({
        disease,
        ranking,
        selected: selectedCandidate && selected ? { candidate: selectedCandidate, rank: selected.rank } : null,
        pins: pins.map((pin) => ({ drugName: pin.drugName, rank: pin.rank, score: pin.score, evidence: evidenceByKey[evidenceKey(pin.drugName, disease)] })),
        notes: notebook.entries
          .filter((entry) => entry.diseaseName.trim().toLowerCase() === disease.trim().toLowerCase())
          .map((entry) => ({ drugName: entry.drugName, status: entry.status, rationale: entry.rationale, notes: entry.notes, limitations: entry.limitations, followUp: entry.followUp })),
        openTargets:
          contextState.phase === "done"
            ? { diseaseId: contextState.result.context.disease_id, diseaseName: contextState.result.context.disease_name, retrievedAt: contextState.result.context.retrieved_at, candidates: contextState.result.context.candidates ?? [] }
            : null,
        dataSource: systemInfo?.data_provenance?.source ?? null,
        dataRetrieved: systemInfo?.data_provenance?.retrieved_date ?? null,
        generatedAt: new Date().toISOString(),
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [disease, ranking, selectedCandidate, pins, evidenceByKey, notebook.entries, systemInfo, view, contextState],
  );

  const rankedNames = (supported ?? []).map((item) => item.disease_name);
  const examples = exampleDiseases(supported ?? []);
  const health = healthOf(systemInfo, systemInfoError, waking);
  const showPane = selected !== null && PANE_VIEWS.includes(view);

  const focusPicker = useCallback(() => {
    setNavOpen(true);
    window.setTimeout(() => document.querySelector<HTMLInputElement>(".picker-input")?.focus(), 50);
  }, []);

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to the main content
      </a>
      <Sidebar
        supported={supported}
        disease={disease}
        busy={queryState.phase === "loading"}
        recent={recent}
        onDisease={(name) => void rank(name)}
        view={view}
        onView={setView}
        counts={{ candidates: candidates.length, compare: pins.length, notebook: notebook.entries.length }}
        health={health}
        theme={theme}
        onTheme={cycleTheme}
        open={navOpen}
        onClose={() => setNavOpen(false)}
      />
      {navOpen && <div className="scrim" onClick={() => setNavOpen(false)} aria-hidden="true" />}
      <div className="workspace">
        {view !== "home" && <ContextBar disease={disease} ranking={ranking} selected={selected} evidence={contextEvidence} onClear={() => setSelectedId(null)} onMenu={() => setNavOpen(true)} />}
        {view === "home" && (
          <div className="ctxbar ctxbar-minimal">
            <button type="button" className="menu-button" aria-controls="sidebar" onClick={() => setNavOpen(true)}>
              Menu
            </button>
          </div>
        )}
        <div className={`work-grid${showPane ? " has-pane" : ""}`}>
          <main className="main" id="main" tabIndex={-1}>
            {view === "home" && <HomeView rankedNames={rankedNames} examples={examples} waking={waking} apiDown={systemInfoError !== null} onSearch={(name) => void rank(name)} onView={setView} />}
            {view === "overview" && (
              <OverviewView
                disease={disease}
                state={queryState}
                examples={examples}
                selected={selected}
                evidence={contextEvidence}
                onSearchOther={focusPicker}
                onDisease={(name) => void rank(name)}
                onView={setView}
                onSelectRank={selectRank}
                onOpenTarget={openTarget}
              />
            )}
            {view === "candidates" && (
              <CandidatesView
                disease={disease}
                state={queryState}
                selectedId={selectedId}
                pins={pins}
                maxPins={MAX_PINS}
                onSelect={selectCandidate}
                contextState={contextState}
                contextOf={(drugName) => contextFor(contexts, drugName)}
                onTogglePin={togglePin}
                onEvidence={(name) => {
                  const match = candidates.find((candidate) => candidate.drug_name === name);
                  if (match) selectCandidate(match);
                  openEvidence(name);
                }}
                onView={setView}
              />
            )}
            {view === "biology" && <BiologyView disease={disease} ranking={queryState} selected={selected} candidate={selectedCandidate} onOpenTarget={openTarget} onSelectRank={selectRank} />}
            {view === "targets" && <TargetsView request={targetRequest} pathGenes={pathGenes} candidateName={selected?.drugName ?? null} />}
            {view === "evidence" && <EvidenceView request={evidenceRequest} workspaceDisease={disease} selectedName={selected?.drugName ?? null} mechanismGenes={pathGenes} onResult={recordEvidence} onOpenTarget={openTarget} />}
            {view === "compare" && (
              <CompareView
                disease={disease}
                pins={pins}
                maxPins={MAX_PINS}
                candidateFor={(drugId) => candidates.find((candidate) => candidate.drug_id === drugId) ?? null}
                contextOf={(drugName) => contextFor(contexts, drugName)}
                universeSize={ranking?.artifact?.candidate_universe_size ?? null}
                notebookFor={(drugName) => notebook.entries.find((entry) => entry.drugName.toLowerCase() === drugName.toLowerCase() && entry.diseaseName.toLowerCase() === disease.toLowerCase()) ?? null}
                onUnpin={(drugId) => setPins((current) => current.filter((pin) => pin.drugId !== drugId))}
                onAddByName={addByName}
                onEvidence={openEvidence}
                onResult={recordEvidence}
                onOpenTarget={openTarget}
              />
            )}
            {view === "notebook" && <NotebookView notebook={notebook} workspaceDisease={disease} onView={setView} />}
            {view === "brief" && <BriefView doc={briefDoc} disease={disease} />}
            {view === "system" && <SystemView systemInfo={systemInfo} error={systemInfoError} waking={waking} supportedCount={supported === null ? null : supported.length} ranking={ranking} evidence={currentEvidence} />}
            {view === "about" && <AboutView rankedCount={rankedNames.length} />}
            <footer className="main-foot">
              <p>Research hypothesis ranking. Not a treatment recommendation. Every output requires expert review.</p>
            </footer>
          </main>
          {showPane && selected && (
            <ContextPane
              selected={selected}
              candidate={selectedCandidate}
              maxScore={maxScore}
              total={candidates.length}
              disease={disease}
              evidence={contextEvidence}
              contextState={contextState}
              openTargets={contextFor(contexts, selected.drugName)}
              pinned={pins.some((pin) => pin.drugId === selected.drugId)}
              pinsFull={pins.length >= MAX_PINS}
              inNotebook={notebook.has(selected.drugName, disease)}
              onEvidence={() => openEvidence(selected.drugName)}
              onTogglePin={togglePin}
              onNotebook={() => {
                track("notebook_saved");
                notebook.add(selected.drugName, disease);
              }}
              onOpenTarget={openTarget}
              onView={setView}
            />
          )}
        </div>
      </div>
    </div>
  );
}
