// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";

import type { Project, ProjectUpdate } from "@/types/api";
import SettingsScreen from "./SettingsScreen";
import { EMPTY_PLATFORM_PROJECT_DATA, type PlatformProjectData } from "./types";

const project: Project = {
  id: 7, workspace_id: 4, name: "Evidence", description: null,
  annotation_schema: { labels: {} }, annotation_validation_mode: "strict",
  tasks: [], settings: { default_export_format: "parquet" },
};
const data: PlatformProjectData = {
  ...EMPTY_PLATFORM_PROJECT_DATA,
  projectModules: {
    project_id: 7,
    selected: ["data", "annotate", "models", "train", "activity", "learning", "guidelines"],
    effective: ["data", "annotate", "models", "train", "activity"],
    workspace_capabilities: ["annotation", "training", "inference", "lineage"],
  },
};

afterEach(cleanup);

it("hides training defaults when the project training module is disabled", () => {
  render(<SettingsScreen project={project} data={{ ...data, projectModules: { ...data.projectModules, effective: ["data", "annotate"] } }} busy={false} onUpdateProject={vi.fn()} onUpdateModules={vi.fn()} />);
  expect(screen.queryByRole("heading", { name: "Training defaults" })).toBeNull();
  expect(screen.queryByLabelText("Default runtime")).toBeNull();
});

it("counts visible modules and cascades disabling data to dependent modules after confirmation", async () => {
  const user = userEvent.setup();
  const onUpdateModules = vi.fn().mockResolvedValue(undefined);
  render(<SettingsScreen project={project} data={data} busy={false} onUpdateProject={vi.fn()} onUpdateModules={onUpdateModules} />);
  expect(screen.getByText("5 selected for this project")).toBeTruthy();
  expect(screen.getAllByRole("checkbox")).toHaveLength(5);
  await user.click(screen.getByRole("checkbox", { name: /^Data/ }));
  expect(onUpdateModules).not.toHaveBeenCalled();
  const dialog = screen.getByRole("alertdialog");
  await user.click(within(dialog).getByRole("button", { name: "Disable module" }));
  await waitFor(() => expect(onUpdateModules).toHaveBeenCalledWith(["models", "activity"]));
});

it("cascades disabling annotation to learning and guidelines", async () => {
  const user = userEvent.setup();
  const onUpdateModules = vi.fn().mockResolvedValue(undefined);
  render(<SettingsScreen project={project} data={data} busy={false} onUpdateProject={vi.fn()} onUpdateModules={onUpdateModules} />);
  await user.click(screen.getByRole("checkbox", { name: /^Annotation/ }));
  const dialog = screen.getByRole("alertdialog");
  await user.click(within(dialog).getByRole("button", { name: "Disable module" }));
  await waitFor(() => expect(onUpdateModules).toHaveBeenCalledWith(["data", "models", "train", "activity"]));
});

it("retains non-dependent hidden modules when disabling models", async () => {
  const user = userEvent.setup();
  const onUpdateModules = vi.fn().mockResolvedValue(undefined);
  render(<SettingsScreen project={project} data={data} busy={false} onUpdateProject={vi.fn()} onUpdateModules={onUpdateModules} />);
  await user.click(screen.getByRole("checkbox", { name: /^Models/ }));
  const dialog = screen.getByRole("alertdialog");
  await user.click(within(dialog).getByRole("button", { name: "Disable module" }));
  await waitFor(() => expect(onUpdateModules).toHaveBeenCalledWith(["data", "annotate", "activity", "learning", "guidelines"]));
});

it("keeps save banners visible across project prop identity updates and clears them on project switch", async () => {
  const user = userEvent.setup();
  let currentProject = project;
  const onUpdateProject = vi.fn().mockImplementation(async (payload: ProjectUpdate) => {
    currentProject = {
      ...currentProject,
      ...payload,
      settings: payload.settings ? { ...currentProject.settings, ...payload.settings } : currentProject.settings,
    };
  });
  const onUpdateModules = vi.fn().mockResolvedValue(undefined);
  const { rerender } = render(
    <SettingsScreen project={currentProject} data={data} busy={false} onUpdateProject={onUpdateProject} onUpdateModules={onUpdateModules} />,
  );

  await user.clear(screen.getByRole("textbox", { name: "Project name" }));
  await user.type(screen.getByRole("textbox", { name: "Project name" }), "Evidence v2");
  await user.click(screen.getByRole("button", { name: "Save project" }));

  await waitFor(() => expect(screen.getByText("Project settings saved.").getAttribute("role")).toBe("status"));
  rerender(<SettingsScreen project={{ ...currentProject }} data={data} busy={false} onUpdateProject={onUpdateProject} onUpdateModules={onUpdateModules} />);
  expect(screen.getByText("Project settings saved.").getAttribute("role")).toBe("status");

  await user.click(screen.getByRole("button", { name: "Save defaults" }));
  await waitFor(() => expect(screen.getByText("Training defaults saved.").getAttribute("role")).toBe("status"));
  rerender(<SettingsScreen project={{ ...currentProject }} data={data} busy={false} onUpdateProject={onUpdateProject} onUpdateModules={onUpdateModules} />);
  expect(screen.getByText("Training defaults saved.").getAttribute("role")).toBe("status");

  await user.click(screen.getByRole("checkbox", { name: /^Activity/ }));
  await user.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Disable module" }));
  await waitFor(() => expect(screen.getByText("Project modules saved.").getAttribute("role")).toBe("status"));
  rerender(<SettingsScreen project={{ ...currentProject }} data={data} busy={false} onUpdateProject={onUpdateProject} onUpdateModules={onUpdateModules} />);
  expect(screen.getByText("Project modules saved.").getAttribute("role")).toBe("status");

  rerender(
    <SettingsScreen
      project={{ ...currentProject, id: 8, name: "Another project" }}
      data={{ ...data, projectModules: { ...data.projectModules, project_id: 8 } }}
      busy={false}
      onUpdateProject={onUpdateProject}
      onUpdateModules={onUpdateModules}
    />,
  );
  expect(screen.queryByText(/saved\./)).toBeNull();
  expect((screen.getByRole("textbox", { name: "Project name" }) as HTMLInputElement).value).toBe("Another project");
});

it("disables save buttons and blocks concurrent saves while a save is in flight", async () => {
  const user = userEvent.setup();
  let resolveIdentity!: () => void;
  const identityPromise = new Promise<void>((resolve) => {
    resolveIdentity = resolve;
  });
  let resolveDefaults!: () => void;
  const defaultsPromise = new Promise<void>((resolve) => {
    resolveDefaults = resolve;
  });
  const onUpdateProject = vi
    .fn()
    .mockReturnValueOnce(identityPromise)
    .mockReturnValueOnce(defaultsPromise);

  render(<SettingsScreen project={project} data={data} busy={false} onUpdateProject={onUpdateProject} onUpdateModules={vi.fn()} />);

  await user.click(screen.getByRole("button", { name: "Save project" }));
  expect(onUpdateProject).toHaveBeenCalledTimes(1);

  const savingDuringIdentity = screen.getAllByRole<HTMLButtonElement>("button", { name: "Saving…" });
  expect(savingDuringIdentity).toHaveLength(2);
  expect(savingDuringIdentity.every((button) => button.disabled)).toBe(true);
  expect((screen.getByRole("checkbox", { name: /^Data/ }) as HTMLInputElement).disabled).toBe(true);

  fireEvent.click(savingDuringIdentity[0]);
  fireEvent.click(savingDuringIdentity[1]);
  expect(onUpdateProject).toHaveBeenCalledTimes(1);

  resolveIdentity();
  await waitFor(() => expect(screen.getByText("Project settings saved.").getAttribute("role")).toBe("status"));
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Save project" }).disabled).toBe(false);
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Save defaults" }).disabled).toBe(false);
  expect((screen.getByRole("checkbox", { name: /^Data/ }) as HTMLInputElement).disabled).toBe(false);

  await user.click(screen.getByRole("button", { name: "Save defaults" }));
  expect(onUpdateProject).toHaveBeenCalledTimes(2);

  const savingDuringDefaults = screen.getAllByRole<HTMLButtonElement>("button", { name: "Saving…" });
  expect(savingDuringDefaults).toHaveLength(2);
  expect(savingDuringDefaults.every((button) => button.disabled)).toBe(true);

  fireEvent.click(savingDuringDefaults[0]);
  fireEvent.click(savingDuringDefaults[1]);
  expect(onUpdateProject).toHaveBeenCalledTimes(2);

  resolveDefaults();
  await waitFor(() => expect(screen.getByText("Training defaults saved.").getAttribute("role")).toBe("status"));
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Save defaults" }).disabled).toBe(false);
});

it("associates an empty project name with its inline error", () => {
  render(<SettingsScreen project={project} data={data} busy={false} onUpdateProject={vi.fn()} onUpdateModules={vi.fn()} />);
  const name = screen.getByRole("textbox", { name: "Project name" });
  fireEvent.change(name, { target: { value: " " } });
  fireEvent.blur(name);
  expect(name.getAttribute("aria-invalid")).toBe("true");
  expect(document.getElementById(name.getAttribute("aria-describedby") ?? "")?.textContent).toBe("Enter a project name.");
  expect(screen.queryByLabelText("Default export format")).toBeNull();
});
