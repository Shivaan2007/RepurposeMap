"""Typed contracts for the disease-biology domain (PLAN.md's researcher
workflow steps 1 and 2: "What goes wrong in this disease?" -- genes,
pathways and tissues linked to the disease, ranked by strength of
genetic evidence -- and "Which proteins are worth hitting?" -- a target
scorecard of genetic evidence, tissue expression and tractability).

Every record traces back to a real Open Targets Platform identifier (an
EFO/MONDO disease ID, an Ensembl gene ID, a Reactome pathway ID) -- there
is no invented gene-disease link. Presence of an association here is a
research signal from Open Targets' own evidence integration, never a
claim that the gene causes the disease."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DiseaseMatch(BaseModel):
    """One candidate disease returned when resolving a free-text name to
    an Open Targets disease ID (EFO or MONDO)."""

    id: str
    name: str
    search_score: float = Field(description="Open Targets' own search relevance score, not a biological score")


class Pathway(BaseModel):
    """One Reactome pathway a target participates in."""

    pathway_id: str
    pathway: str
    top_level_term: str


class TargetAssociation(BaseModel):
    """One gene/protein target associated with the disease, with Open
    Targets' own evidence-integration scores. ``genetic_association_score``
    is ``None`` when Open Targets has no genetic-evidence datatype score
    for this target/disease pair -- never defaulted to 0, which would
    read as "evidence against" rather than "no genetic evidence datatype
    scored"."""

    ensembl_id: str
    approved_symbol: str
    approved_name: str
    overall_score: float = Field(description="Open Targets' overall association score (0-1), across all datatypes")
    genetic_association_score: float | None = Field(
        default=None, description="the 'genetic_association' datatype score (0-1), if Open Targets reports one"
    )
    pathways: list[Pathway] = Field(default_factory=list)


class TherapeuticArea(BaseModel):
    """One Open Targets therapeutic area a disease is filed under, with the
    ontology ID Open Targets itself uses for it (EFO, MONDO or OTAR), so a
    reader can open that area in Open Targets rather than trust the name."""

    id: str
    name: str


class Phenotype(BaseModel):
    """One Human Phenotype Ontology term Open Targets links to a disease."""

    hpo_id: str
    name: str


class DiseaseBiologyModule(BaseModel):
    """What Open Targets reports for one disease: its own description,
    plus the targets most strongly associated with it, ranked by genetic
    evidence. ``total_associated_targets`` is Open Targets' total match
    count, independent of how many are returned in ``targets``."""

    disease_id: str
    disease_name: str
    disease_description: str | None = None
    therapeutic_areas: list[str] = Field(
        default_factory=list, description="Open Targets' own broad categories for the disease, as reported"
    )
    therapeutic_area_terms: list[TherapeuticArea] = Field(
        default_factory=list,
        description="the same categories with their Open Targets IDs; empty when Open Targets reports none",
    )
    total_phenotypes: int | None = Field(
        default=None, description="how many HPO phenotypes Open Targets links to this exact term; null if not reported"
    )
    phenotypes: list[Phenotype] = Field(default_factory=list, description="a sample of those phenotypes, as reported")
    total_associated_targets: int
    targets: list[TargetAssociation] = Field(default_factory=list)
    retrieved_at: str


class GeneAssociation(BaseModel):
    """One row of the full gene list for a disease: no pathways, so
    thousands of rows stay small enough to send in one response."""

    ensembl_id: str
    approved_symbol: str
    approved_name: str
    overall_score: float = Field(description="Open Targets' overall association score (0-1), across all datatypes")
    genetic_association_score: float | None = Field(
        default=None, description="the 'genetic_association' datatype score (0-1), if Open Targets reports one"
    )


class DiseaseGeneList(BaseModel):
    """Every gene Open Targets associates with one disease, ordered by
    overall score. ``total_associated_targets`` is Open Targets' own count;
    ``genes`` holds all of them (the adapter raises rather than return a
    partial list)."""

    disease_id: str
    disease_name: str
    total_associated_targets: int
    genes: list[GeneAssociation] = Field(default_factory=list)
    retrieved_at: str


class TargetMatch(BaseModel):
    """One candidate target returned when resolving a free-text gene
    symbol to an Open Targets target ID (Ensembl)."""

    id: str
    name: str
    search_score: float = Field(description="Open Targets' own search relevance score, not a biological score")


class TractabilityAssessment(BaseModel):
    """One tractability criterion Open Targets checked for a target --
    e.g. whether it has an approved drug, a druggable pocket, or a
    high-quality ligand, for a given drug modality (small molecule,
    antibody, PROTAC, other). ``value`` is the criterion's own
    true/false result, not a composite score."""

    label: str
    modality: str
    value: bool


class TissueExpression(BaseModel):
    """The target's expression level in one tissue, from Open Targets'
    baseline expression data (Expression Atlas / HPA / GTEx, as Open
    Targets integrates them). ``median`` is ``None`` when Open Targets
    reports no quantified value for this tissue/unit pair -- never
    defaulted to 0, which would read as "not expressed" rather than
    "not quantified"."""

    tissue: str
    median: float | None = None
    unit: str


class TargetScorecard(BaseModel):
    """What Open Targets reports for one target in isolation (no
    disease context): tractability, Open Targets' own target
    prioritisation factors, and the tissues where it is most highly
    expressed. ``prioritisation_factors`` keeps Open Targets' own factor
    names (e.g. ``geneticConstraint``, ``mouseKOScore``,
    ``tissueSpecificity``) as keys -- see the Open Targets documentation
    for what each one means; this never re-labels or re-scores them."""

    ensembl_id: str
    approved_symbol: str
    approved_name: str
    tractability: list[TractabilityAssessment] = Field(default_factory=list)
    prioritisation_factors: dict[str, float] = Field(default_factory=dict)
    top_tissue_expression: list[TissueExpression] = Field(default_factory=list)
    retrieved_at: str


class CandidateTarget(BaseModel):
    """One protein a candidate drug acts on, by Open Targets' (ChEMBL-curated)
    mechanism-of-action records, with how strongly Open Targets associates
    that protein with the disease being ranked. ``disease_association_score``
    is ``None`` when Open Targets reports no association between this target
    and the disease -- never defaulted to 0, which would read as a scored
    "weak association" rather than "none recorded"."""

    ensembl_id: str
    approved_symbol: str
    mechanism_of_action: str
    action_type: str | None = None
    disease_association_score: float | None = Field(
        default=None, description="Open Targets' overall association score (0-1) for this target and the disease, if any"
    )


class CandidateDiseaseContext(BaseModel):
    """What Open Targets records about one ranked drug in the context of the
    ranked disease. ``chembl_id`` is ``None`` when the drug's name did not map
    exactly (case aside) to an Open Targets drug; every other field is then
    empty, because nothing was looked up for it. ``clinical_stage`` is Open
    Targets' own highest clinical stage for this drug *for this disease*
    (``APPROVAL``, ``PHASE_3``, ...), or ``None`` when Open Targets has no
    clinical record pairing them."""

    drug_name: str
    chembl_id: str | None = None
    open_targets_name: str | None = None
    clinical_stage: str | None = Field(
        default=None, description="Open Targets' highest clinical stage for this drug and disease, e.g. APPROVAL or PHASE_2"
    )
    targets: list[CandidateTarget] = Field(default_factory=list)


class CandidateContextSet(BaseModel):
    """Open Targets disease context for a list of ranked drugs, in the order
    they were asked for. ``total_clinical_candidates`` is how many drugs Open
    Targets records as approved or in clinical development for the disease
    overall, so a reader can see how crowded the disease already is."""

    disease_id: str
    disease_name: str
    total_clinical_candidates: int
    candidates: list[CandidateDiseaseContext] = Field(default_factory=list)
    retrieved_at: str
