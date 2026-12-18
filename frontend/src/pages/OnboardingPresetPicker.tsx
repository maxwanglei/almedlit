import { useState } from "react";
import type { ReactElement } from "react";
import { Cpu, FileText, Layers, Radar, Sparkles, type LucideIcon } from "lucide-react";

import { setWorkspaceCapability } from "@/api/client";
import { WORKSPACE_PRESET_LABELS, type WorkspacePreset } from "@/lib/workspacePresentation";
import { Banner, ClickableCard } from "@/ui";

const PRESET_ICONS: Record<WorkspacePreset, LucideIcon> = {
  annotate: FileText,
  train: Cpu,
  annotate_train: Layers,
  annotate_train_al: Radar,
  full: Sparkles,
};

const TEAM_PRESETS: { key: WorkspacePreset; blurb: string }[] = [
  { key: "annotate", blurb: "Just annotation. The lightest setup." },
  {
    key: "train",
    blurb: "Independent training and model registry without annotation.",
  },
  { key: "annotate_train", blurb: "Annotate and train models." },
  {
    key: "annotate_train_al",
    blurb: "Enable the planned active-learning capability.",
  },
  { key: "full", blurb: "Everything your deployment supports." },
];

const PERSONAL_PRESETS: { key: WorkspacePreset; blurb: string }[] = [
  {
    key: "annotate",
    blurb: "Private projects, PMID import, and your My Work queue.",
  },
  {
    key: "annotate_train",
    blurb: "Add model-training tools after you build a labeled set.",
  },
  {
    key: "train",
    blurb: "Use uploaded or public datasets without enabling annotation.",
  },
  {
    key: "full",
    blurb: "Enable every available tool for an advanced solo workflow.",
  },
];

export default function OnboardingPresetPicker({
  isPersonalWorkspace = false,
  workspaceId,
  onDone,
}: {
  isPersonalWorkspace?: boolean;
  workspaceId: number;
  onDone: () => Promise<void>;
}): ReactElement {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const presets = isPersonalWorkspace ? PERSONAL_PRESETS : TEAM_PRESETS;

  async function choose(preset: string): Promise<void> {
    setBusy(true);
    setError(null);
    try {
      await setWorkspaceCapability(workspaceId, preset);
      await onDone();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not set preset");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="app-shell preset-shell">
      <section className="preset-panel" aria-labelledby="preset-title">
        <div>
          <h1 id="preset-title">
            {isPersonalWorkspace ? "Set up your personal workspace" : "Choose your workspace"}
          </h1>
          <p>
            {isPersonalWorkspace
              ? "Start with the tools you need now. You can add more later."
              : "You can change this anytime in workspace settings."}
          </p>
        </div>
        {error ? (
          <Banner
            className="form-banner"
            status="error"
            title="Preset update failed"
            description={error}
          />
        ) : null}
        <div className="preset-grid">
          {presets.map((preset, index) => {
            const Icon = PRESET_ICONS[preset.key];
            const isRecommended = index === 0 && isPersonalWorkspace;
            return (
              <ClickableCard
                key={preset.key}
                label={WORKSPACE_PRESET_LABELS[preset.key]}
                isDisabled={busy}
                onClick={() => void choose(preset.key)}
                className={isRecommended ? "preset-card recommended" : "preset-card"}
              >
                <div className="preset-card-top">
                  <span
                    className={isRecommended ? "ae-card-icon" : "ae-card-icon ae-card-icon--soft"}
                    aria-hidden="true"
                  >
                    <Icon size={20} strokeWidth={1.75} />
                  </span>
                  {isRecommended ? <small>Recommended</small> : null}
                </div>
                <strong>{WORKSPACE_PRESET_LABELS[preset.key]}</strong>
                <span className="preset-card-blurb">{preset.blurb}</span>
              </ClickableCard>
            );
          })}
        </div>
      </section>
    </main>
  );
}
