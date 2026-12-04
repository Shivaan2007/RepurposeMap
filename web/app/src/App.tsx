import { useCallback, useEffect, useRef, useState } from "react";
import type { components } from "@repurposemap/api-client";

import { apiClient } from "./api.js";
import { BiologyView } from "./components/BiologyView.js";
import { CandidatesView } from "./components/CandidatesView.js";
import type { Pin, QueryState } from "./components/CandidatesView.js";
import { AboutView } from "./components/AboutView.js";
import { CompareView } from "./components/CompareView.js";
import { EvidenceView, evidenceKey } from "./components/EvidenceView.js";
import type { EvidenceRequest } from "./components/EvidenceView.js";
import { HomeView } from "./components/HomeView.js";
import { NotebookView } from "./components/NotebookView.js";
import { OverviewView } from "./components/OverviewView.js";
import { Rail } from "./components/Rail.js";
import { TargetsView } from "./components/TargetsView.js";
import type { TargetRequest } from "./components/TargetsView.js";
import { useHashView } from "./hooks/useHashView.js";
import { peekLookup } from "./hooks/useLookup.js";
import { useNotebook } from "./hooks/useNotebook.js";
import { useTheme } from "./hooks/useTheme.js";
import { track } from "./lib/analytics.js";
import { downloadMarkdown, slugify } from "./lib/download.js";
import { buildResearchBrief } from "./lib/researchBrief.js";

type SystemInfoResponse = components["schemas"]["SystemInfoResponse"];
type SupportedDiseaseSummary = components["schemas"]["SupportedDiseaseSummary"];
type EvidenceLookupResponse = components["schemas"]["EvidenceLookupResponse"];

const MAX_PINS = 4;

export function App() {
  const { choice: theme, cycle: cycleTheme } = useTheme();
  const notebook = useNotebook();
  const [view, setView] = useHashView();

  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | null>(null);
  const [systemInfoError, setSystemInfoError] = useState<string | null>(null);
  const [supported, setSupported] = useState<SupportedDiseaseSummary[] | null>(null);

  const [disease, setDisease] = useState("");
  const [queryState, setQueryState] = useState<QueryState>({ phase: "idle" });
  const [pins, setPins] = useState<Pin[]>([]);
  const [evidenceRequest, setEvidenceRequest] = useState<EvidenceRequest | null>(null);
  const [targetRequest, setTargetRequest] = useState<TargetRequest | null>(null);
  const rankToken = useRef(0);

  const [waking, setWaking] = useState(false);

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
      setQueryState({ phase: "loading" });
      setView("overview");
      try {
        const result = await apiClient.rankCandidates({ disease_name: name, top_k: 10 });
        if (mine === rankToken.current) setQueryState({ phase: "done", result });
      } catch {
        if (mine === rankToken.current) setQueryState({ phase: "error", message: "Could not reach the ranking API." });
      }
    },
    [setView],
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

  const downloadBrief = useCallback(() => {
    track("brief_downloaded");
    const markdown = buildResearchBrief({
      disease,
      ranking: queryState.phase === "done" ? queryState.result : null,
      pins: pins.map((pin) => ({
        drugName: pin.drugName,
        rank: pin.rank,
        score: pin.score,
        evidence: peekLookup<EvidenceLookupResponse>("evidence", evidenceKey(pin.drugName, disease)),
      })),
      notes: notebook.entries
        .filter((entry) => entry.diseaseName.trim().toLowerCase() === disease.trim().toLowerCase())
        .map((entry) => ({ drugName: entry.drugName, status: entry.status, notes: entry.notes })),
      dataSource: systemInfo?.data_provenance?.source ?? null,
      generatedAt: new Date().toISOString(),
    });
    downloadMarkdown(`research-brief-${slugify(disease)}.md`, markdown);
  }, [disease, queryState, pins, notebook.entries, systemInfo]);

  const rankedNames = (supported ?? []).map((item) => item.disease_name);
  const candidateCount = queryState.phase === "done" && queryState.result.model_status !== "not_available" ? (queryState.result.candidates ?? []).length : 0;

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to the main content
      </a>
      <Rail
        systemInfo={systemInfo}
        systemInfoError={systemInfoError}
        supported={supported}
        disease={disease}
        busy={queryState.phase === "loading"}
        onDisease={(name) => void rank(name)}
        view={view}
        onView={setView}
        counts={{ candidates: candidateCount, compare: pins.length, notebook: notebook.entries.length }}
        theme={theme}
        onTheme={cycleTheme}
      />
      <main className="stage" id="main" tabIndex={-1}>
        <h1 className="visually-hidden">RepurposeMap</h1>
        {view === "home" && <HomeView rankedNames={rankedNames} waking={waking} apiDown={systemInfoError !== null} onSearch={(name) => void rank(name)} onView={setView} />}
        {view === "overview" && (
          <OverviewView
            disease={disease}
            state={queryState}
            rankedNames={rankedNames}
            busy={queryState.phase === "loading"}
            onSearch={(name) => void rank(name)}
            onView={setView}
            onEvidence={openEvidence}
            onOpenTarget={openTarget}
            onBrief={downloadBrief}
          />
        )}
        {view === "about" && <AboutView />}
        {view === "candidates" && (
          <CandidatesView
            disease={disease}
            state={queryState}
            pins={pins}
            maxPins={MAX_PINS}
            onTogglePin={togglePin}
            onEvidence={openEvidence}
            onNotebook={(drugName) => {
              track("notebook_saved");
              return notebook.add(drugName, disease);
            }}
            inNotebook={(drugName) => notebook.has(drugName, disease)}
          />
        )}
        {view === "biology" && <BiologyView disease={disease} onOpenTarget={openTarget} />}
        {view === "targets" && <TargetsView request={targetRequest} />}
        {view === "evidence" && <EvidenceView request={evidenceRequest} workspaceDisease={disease} />}
        {view === "compare" && (
          <CompareView
            disease={disease}
            pins={pins}
            maxPins={MAX_PINS}
            onUnpin={(drugId) => setPins((current) => current.filter((pin) => pin.drugId !== drugId))}
            onAddByName={addByName}
            onEvidence={openEvidence}
          />
        )}
        {view === "notebook" && <NotebookView notebook={notebook} workspaceDisease={disease} onBrief={downloadBrief} />}
        <footer className="stage-foot">
          <p>Research hypothesis ranking. Not a treatment recommendation. Every output requires expert review.</p>
        </footer>
      </main>
    </div>
  );
}
