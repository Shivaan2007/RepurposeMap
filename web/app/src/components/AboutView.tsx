import { PageHead } from "./ui.js";

const REPO = "https://github.com/Shivaan2007/RepurposeMap";

export function AboutView({ rankedCount }: { rankedCount: number }) {
  return (
    <div className="page about-view">
      <PageHead eyebrow="About" title="How well does this work?" lede="The plain version first, then the numbers. We would rather show you the limits than hide them." />

      <section className="prose-section">
        <h3>What it is</h3>
        <p>
          A computer model learned from a large public map of biology (PrimeKG: about 8 million links between drugs, diseases, genes and more). For a disease it
          has been run on, it lists existing drugs in the order it finds most plausible. Those are ideas for scientists to test. They are not treatments.
        </p>
      </section>

      <section className="prose-section">
        <h3>How we tested the model</h3>
        <p>
          We held back 100 diseases whose known treatments the model never saw during training, and tested it once, with the method written down before the
          results were known. On those diseases the true drug landed in the model's top 10 for <strong>about 6 in 100</strong> known cases (Hits@10 0.062). A
          simpler method scored 0.016. That is a real improvement over the simple method, and it is also a low absolute number: most of the time the right
          drug is not near the top.
        </p>
        <p>
          <a href={`${REPO}/blob/main/docs/FINAL_RESULTS.md`} target="_blank" rel="noreferrer">
            Full results and caveats
          </a>
        </p>
      </section>

      <section className="prose-section">
        <h3>A test against the future</h3>
        <p>
          We asked: for drugs the model ranked highly but that had no link to the disease in the data, did new papers or trials connecting them show up
          afterwards? For 100 diseases, new links appeared for <strong>1.9%</strong> of the model's picks, against <strong>0.5%</strong> for random picks
          (clearly higher) and <strong>1.5%</strong> for simply choosing the most-studied drugs (no clear difference). A new link means a paper mentions both
          or a trial was registered. It does not mean the drug works. We chose to extend the test to 100 diseases after seeing the first 50, so that result is
          labelled exploratory.
        </p>
        <p>
          <a href={`${REPO}/blob/main/docs/TIME_TRAVEL_RESULTS_100.md`} target="_blank" rel="noreferrer">
            Method and numbers
          </a>
        </p>
      </section>

      <section className="prose-section">
        <h3>What this does not show</h3>
        <ul>
          <li>It does not show that any listed drug treats any disease.</li>
          <li>It does not show the model beats simply picking the most-studied drugs.</li>
          <li>Rankings exist for {rankedCount > 0 ? rankedCount : "a limited set of"} diseases, and they are precomputed, not live.</li>
          <li>No clinician has reviewed the output. Explanation paths are shown where the graph search found a route; many candidates have none, and many paths run through generic genes or symptoms.</li>
        </ul>
      </section>

      <section className="prose-section">
        <h3>Where the information comes from</h3>
        <ul>
          <li>Drug rankings: our own model on PrimeKG.</li>
          <li>Genes and druggability: Open Targets.</li>
          <li>Papers: PubMed. Trials: ClinicalTrials.gov. Label warnings: openFDA and DailyMed.</li>
        </ul>
        <p>
          The whole project is open source:{" "}
          <a href={REPO} target="_blank" rel="noreferrer">
            {REPO.replace("https://", "")}
          </a>
          . Found a mistake? Please open an issue there.
        </p>
      </section>

      <section className="safety-note">
        <h3>Not medical advice</h3>
        <p>Do not start, stop or change a medicine because of anything on this site. Talk to a doctor or pharmacist.</p>
      </section>
    </div>
  );
}
