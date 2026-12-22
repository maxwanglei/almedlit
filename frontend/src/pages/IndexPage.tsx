import { useEffect, useState } from "react";
import type { MouseEvent as ReactMouseEvent, ReactElement } from "react";
import {
  ArrowRight,
  Award,
  BookOpenCheck,
  BrainCircuit,
  ExternalLink,
  FileText,
  GitBranch,
  Highlighter,
  Layers,
  RefreshCw,
  Scale,
  ScanSearch,
  Server,
  Users,
  type LucideIcon,
} from "lucide-react";

import { getAuthPolicy } from "@/api/client";
import BrandLogo from "@/components/BrandLogo";
import { shouldHandleSpaClick } from "@/components/ModuleSwitcher";
import { Button } from "@/ui";

export interface IndexPageProps {
  onOpenAuth: (mode: "login" | "register") => void;
}

interface LoopStep {
  number: string;
  title: string;
  description: string;
  icon: LucideIcon;
}

interface CapabilityItem {
  title: string;
  description: string;
  meta: string;
  icon: LucideIcon;
}

interface ArchitectureItem {
  title: string;
  description: string;
  icon: LucideIcon;
}

const SECTION_LINKS = [
  { href: "#overview", label: "Overview" },
  { href: "#co-learning", label: "Co-Learning" },
  { href: "#capabilities", label: "Capabilities" },
  { href: "#architecture", label: "Architecture" },
] as const;

const HIGHLIGHTS = [
  "PubMed & local corpora",
  "Entities, relations & Evidence Blocks",
  "Immutable provenance",
  "Self-hostable (MIT)",
] as const;

const LOOP_STEPS = [
  {
    number: "01",
    title: "Curate & annotate",
    description:
      "Import PubMed PMIDs or local corpora and label documents, entities, relations, sentences, and Evidence Blocks against versioned Markdown guidelines.",
    icon: FileText,
  },
  {
    number: "02",
    title: "Adjudicate & measure IAA",
    description:
      "Coordinate team annotation rounds, compute Cohen's Kappa, Fleiss' Kappa, and span F1 agreement, and resolve disagreements into gold-standard sets.",
    icon: Scale,
  },
  {
    number: "03",
    title: "Train & predict",
    description:
      "Train models locally or on SSH/SLURM clusters, register immutable checkpoints, and run versioned batch predictions with append-only human review.",
    icon: BrainCircuit,
  },
  {
    number: "04",
    title: "Reflect & co-learn",
    description:
      "Turn recurrent corrections and disagreements into structured guideline updates and retraining cycles; the error-guideline foundation is live while automated selection and critique are staged.",
    icon: RefreshCw,
  },
] as const satisfies readonly LoopStep[];

const CAPABILITIES = [
  {
    title: "Multi-layer biomedical annotation",
    description:
      "Document classification, named entities, directed relations, sentence/passage labels, and target-conditioned Evidence Blocks with PubMed PMID import and schema-driven UI.",
    meta: "DOC · ENTITY · RELATION · EVIDENCE",
    icon: Highlighter,
  },
  {
    title: "Multi-annotator teams & IAA",
    description:
      "Isolated individual and team workspaces with role-based permissions, structured assignment rounds, inter-annotator agreement metrics, and manager-authorized adjudication.",
    meta: "ROUNDS · KAPPA · F1 · ADJUDICATION",
    icon: Users,
  },
  {
    title: "Training & model registry",
    description:
      "Dedicated Training and Models workspaces supporting local execution and SSH/SLURM compute backends, versioned training datasets, evaluation splits, and immutable checkpoints.",
    meta: "LOCAL · SSH/SLURM · CHECKPOINTS",
    icon: BrainCircuit,
  },
  {
    title: "Predictions & human review",
    description:
      "Versioned batch prediction runs linked to saved checkpoints, candidate-window review queues, and append-only human verification records.",
    meta: "BATCH INFERENCE · CANDIDATE REVIEW",
    icon: ScanSearch,
  },
  {
    title: "Error-guideline & co-learning",
    description:
      "Living Markdown annotation guidelines with version history and correction-derived learning records laying the foundation for disagreement review and annotator calibration.",
    meta: "GUIDELINES · CO-LEARNING LOOP",
    icon: BookOpenCheck,
  },
  {
    title: "Reproducible provenance",
    description:
      "Every annotation, prediction review, checkpoint, and authenticated export pins its exact corpus snapshot, structure schema, and guideline version for publishable research.",
    meta: "SNAPSHOTS · LINEAGE · EXPORTS",
    icon: GitBranch,
  },
] as const satisfies readonly CapabilityItem[];

const ARCHITECTURE_ITEMS = [
  {
    title: "Individual express to full team pipeline",
    description:
      "Capability-scoped workspaces adapt the same codebase from lightweight single-researcher annotation to full multi-role team workflows spanning My Work, Projects, Training, and Models.",
    icon: Layers,
  },
  {
    title: "Modular monolith, laptop to lab",
    description:
      "One FastAPI, PostgreSQL, MinIO, and React stack deployed with Docker Compose delivers identical multi-user isolation across local laptops, shared web hosts, and HPC-connected labs.",
    icon: Server,
  },
] as const satisfies readonly ArchitectureItem[];

export default function IndexPage({ onOpenAuth }: IndexPageProps): ReactElement {
  const [allowSelfRegistration, setAllowSelfRegistration] = useState(false);

  useEffect(() => {
    let active = true;
    getAuthPolicy()
      .then((policy) => {
        if (!active) return;
        setAllowSelfRegistration(Boolean(policy.allow_self_registration));
      })
      .catch(() => {
        if (!active) return;
        setAllowSelfRegistration(false);
      });
    return () => {
      active = false;
    };
  }, []);

  function handleAuthClick(mode: "login" | "register") {
    return (event: ReactMouseEvent<HTMLButtonElement | HTMLAnchorElement>): void => {
      if (!shouldHandleSpaClick(event as ReactMouseEvent<HTMLAnchorElement>)) {
        return;
      }
      event.preventDefault();
      onOpenAuth(mode);
    };
  }

  return (
    <div className="index-shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <header className="index-topbar">
        <a className="brand-identity" href="#overview">
          <BrandLogo size="mark" />
          <span className="brand-block">
            <strong className="brand-title">AL-MedLit</strong>
            <span className="brand-subtitle">Biomedical NLP</span>
          </span>
        </a>

        <nav className="index-nav" aria-label="Page sections">
          {SECTION_LINKS.map((link) => (
            <a key={link.href} className="index-nav-link" href={link.href}>
              {link.label}
            </a>
          ))}
        </nav>

        <div className="index-topbar-actions">
          {allowSelfRegistration ? (
            <Button
              className="index-topbar-register"
              label="Create account"
              variant="ghost"
              size="sm"
              href="/login?mode=register"
              onClick={handleAuthClick("register")}
            />
          ) : null}
          <Button
            label="Sign in"
            variant="solid"
            size="sm"
            href="/login"
            onClick={handleAuthClick("login")}
          />
        </div>
      </header>

      <main id="main-content" className="index-main" tabIndex={-1}>
        <section
          id="overview"
          className="index-hero"
          aria-labelledby="index-hero-title"
        >
          <div className="index-hero-emblem ae-glass-raised ae-refraction">
            <BrandLogo size="hero" />
          </div>
          <span className="ae-badge ae-badge--accent index-hero-badge">
            Active Learning · Biomedical NLP
          </span>
          <h1 id="index-hero-title">
            Active learning for biomedical NLP, built for humans and models
            to improve together.
          </h1>
          <p className="index-hero-lead">
            AL-MedLit is a modular web platform for biomedical NLP research. It
            unites corpus management, multi-annotator labeling, model training,
            prediction review, and exact provenance in one workspace for solo
            researchers and collaborative labs.
          </p>
          <div className="index-hero-actions">
            <Button
              label="Sign in"
              variant="primary"
              size="lg"
              chipIcon={<ArrowRight size={16} strokeWidth={1.75} />}
              href="/login"
              onClick={handleAuthClick("login")}
            />
            {allowSelfRegistration ? (
              <Button
                label="Create account"
                variant="secondary"
                size="lg"
                href="/login?mode=register"
                onClick={handleAuthClick("register")}
              />
            ) : (
              <Button
                label="Explore workflow"
                variant="secondary"
                size="lg"
                href="#co-learning"
              />
            )}
          </div>
          <ul className="index-highlights" aria-label="Platform highlights">
            {HIGHLIGHTS.map((highlight) => (
              <li key={highlight} className="ae-badge ae-mono index-highlight-pill">
                {highlight}
              </li>
            ))}
          </ul>
        </section>

        <section
          id="co-learning"
          className="index-section"
          aria-labelledby="index-loop-title"
        >
          <div className="index-section-header">
            <p className="index-eyebrow">Bidirectional co-learning</p>
            <h2 id="index-loop-title">Beyond one-way active learning</h2>
            <p className="index-section-lead">
              Traditional active learning improves only the model from human
              labels. AL-MedLit is built around a bidirectional loop where model
              outputs and error-guideline learning also strengthen annotator
              consistency and calibration.
            </p>
          </div>

          <div className="index-loop-card ae-glass-raised ae-refraction">
            <div className="index-loop-brand">
              <BrandLogo size="mark" />
              <p>
                <strong>AL-MedLit Bidirectional Loop</strong> — human expertise
                and model performance evolve together across biomedical
                literature.
              </p>
            </div>
            <ol className="index-loop-grid">
              {LOOP_STEPS.map((step) => {
                const Icon = step.icon;
                return (
                  <li key={step.number} className="index-loop-step">
                    <div className="index-loop-step-head">
                      <span className="index-step-number ae-mono">
                        {step.number}
                      </span>
                      <span className="index-step-icon" aria-hidden="true">
                        <Icon size={18} strokeWidth={1.75} />
                      </span>
                    </div>
                    <h3>{step.title}</h3>
                    <p>{step.description}</p>
                  </li>
                );
              })}
            </ol>
          </div>
        </section>

        <section
          id="capabilities"
          className="index-section"
          aria-labelledby="index-capabilities-title"
        >
          <div className="index-section-header">
            <p className="index-eyebrow">Platform capabilities</p>
            <h2 id="index-capabilities-title">
              One workspace from raw papers to reproducible models
            </h2>
            <p className="index-section-lead">
              Every module shares one identity, authorization, and provenance
              model so teams move seamlessly from literature curation to
              adjudicated corpora and versioned models.
            </p>
          </div>

          <div className="index-cap-grid">
            {CAPABILITIES.map((item) => {
              const Icon = item.icon;
              return (
                <article
                  key={item.title}
                  className="index-cap-card ae-glass-strong"
                >
                  <span className="ae-card-icon" aria-hidden="true">
                    <Icon size={19} strokeWidth={1.75} />
                  </span>
                  <h3>{item.title}</h3>
                  <p>{item.description}</p>
                  <span className="index-cap-meta ae-mono">{item.meta}</span>
                </article>
              );
            })}
          </div>
        </section>

        <section
          id="architecture"
          className="index-section"
          aria-labelledby="index-arch-title"
        >
          <div className="index-section-header">
            <p className="index-eyebrow">Architecture &amp; deployment</p>
            <h2 id="index-arch-title">
              Scaled from a single laptop to a hosted lab
            </h2>
          </div>

          <div className="index-arch-grid">
            {ARCHITECTURE_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <article
                  key={item.title}
                  className="index-arch-card ae-glass-strong"
                >
                  <span className="ae-card-icon" aria-hidden="true">
                    <Icon size={19} strokeWidth={1.75} />
                  </span>
                  <h3>{item.title}</h3>
                  <p>{item.description}</p>
                </article>
              );
            })}
          </div>
        </section>

        <section
          className="index-cta-card ae-glass-raised ae-refraction"
          aria-labelledby="index-cta-title"
        >
          <div className="index-cta-copy">
            <h2 id="index-cta-title">Ready to open your workspace?</h2>
            <p>
              {allowSelfRegistration
                ? "Sign in with an existing account or create a new individual or team workspace to get started."
                : "Sign in with your workspace account, or open an invitation link from your administrator."}
            </p>
          </div>
          <div className="index-cta-actions">
            <Button
              label="Sign in"
              variant="primary"
              size="lg"
              chipIcon={<ArrowRight size={16} strokeWidth={1.75} />}
              href="/login"
              onClick={handleAuthClick("login")}
            />
            {allowSelfRegistration ? (
              <Button
                label="Create account"
                variant="secondary"
                size="lg"
                href="/login?mode=register"
                onClick={handleAuthClick("register")}
              />
            ) : null}
          </div>
        </section>

        <section
          id="funding"
          className="index-funding-card ae-glass-strong"
          aria-labelledby="index-funding-title"
        >
          <div className="index-funding-header">
            <span className="ae-card-icon" aria-hidden="true">
              <Award size={19} strokeWidth={1.75} />
            </span>
            <div className="index-funding-heading">
              <h2 id="index-funding-title">Funding acknowledgment</h2>
              <span className="ae-badge ae-badge--accent ae-mono">
                NIH / NLM · 1R50LM014942-01
              </span>
            </div>
          </div>
          <p className="index-funding-body">
            Research and software development for AL-MedLit are supported by the{" "}
            <a
              href="https://www.nlm.nih.gov/"
              target="_blank"
              rel="noopener noreferrer"
            >
              National Library of Medicine (NLM)
            </a>{" "}
            of the National Institutes of Health (NIH) under Award Number{" "}
            <strong className="ae-mono">1R50LM014942-01</strong>.
          </p>
          <p className="index-funding-disclaimer">
            The content is solely the responsibility of the authors and does not
            necessarily represent the official views of the National Institutes
            of Health.
          </p>
        </section>
      </main>

      <footer className="index-footer">
        <p className="index-footer-meta">
          <strong>AL-MedLit</strong> · Active Learning for Biomedical NLP · MIT
          License
        </p>
        <div className="index-footer-links">
          <a
            href="https://github.com/maxwanglei/almedlit"
            target="_blank"
            rel="noopener noreferrer"
          >
            <span>GitHub</span>
            <ExternalLink size={14} strokeWidth={1.75} aria-hidden="true" />
          </a>
          <a
            href="https://doi.org/10.5281/zenodo.23045154"
            target="_blank"
            rel="noopener noreferrer"
          >
            <span className="ae-mono">DOI 10.5281/zenodo.23045154</span>
            <ExternalLink size={14} strokeWidth={1.75} aria-hidden="true" />
          </a>
        </div>
      </footer>
    </div>
  );
}
