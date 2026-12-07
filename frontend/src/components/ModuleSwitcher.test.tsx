// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import ModuleSwitcher from "./ModuleSwitcher";

afterEach(cleanup);

describe("ModuleSwitcher", () => {
  const modules = [
    { id: "my-work" as const, label: "My Work", path: "/my-work" },
    {
      id: "projects" as const,
      label: "Project Setup",
      path: "/projects/9/overview",
    },
  ];

  it("renders real links and intercepts only an unmodified primary click", () => {
    const onNavigate = vi.fn();
    render(
      <ModuleSwitcher
        modules={modules}
        currentModuleId="my-work"
        onNavigate={onNavigate}
      />,
    );

    const current = screen.getByRole("link", { name: "My Work" });
    const projectSetup = screen.getByRole("link", { name: "Project Setup" });
    expect(current.getAttribute("aria-current")).toBe("page");
    expect(projectSetup.getAttribute("href")).toBe("/projects/9/overview");

    fireEvent.click(projectSetup);
    expect(onNavigate).toHaveBeenCalledWith("/projects/9/overview");

    onNavigate.mockClear();
    fireEvent.click(projectSetup, { ctrlKey: true });
    expect(onNavigate).not.toHaveBeenCalled();
  });

  it("is hidden when no module is available", () => {
    const { container } = render(
      <ModuleSwitcher
        modules={[]}
        currentModuleId={null}
        onNavigate={vi.fn()}
      />,
    );
    expect(container.innerHTML).toBe("");
  });

  it("releases the mobile drawer before opening workspace management", async () => {
    const onManage = vi.fn();
    render(<ModuleSwitcher presentation="mobile" modules={modules} currentModuleId="my-work" onNavigate={vi.fn()} workspaceSwitcher={<button onClick={onManage}>Add workspace</button>} />);
    fireEvent.click(screen.getByRole("button", { name: "Open navigation menu" }));
    expect(document.body.style.overflow).toBe("hidden");
    fireEvent.click(screen.getByRole("button", { name: "Add workspace" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Navigation" })).toBeNull());
    expect(document.body.style.overflow).toBe("");
    expect(onManage).toHaveBeenCalledOnce();
  });

  it("renders an accessible mobile drawer with distinct destination and workspace groups", async () => {
    const onNavigate = vi.fn();
    render(
      <ModuleSwitcher
        presentation="mobile"
        modules={modules}
        currentModuleId="my-work"
        workspaceSwitcher={(
          <label>
            Switch workspace
            <select defaultValue="10">
              <option value="10">Personal · Owner</option>
            </select>
          </label>
        )}
        workspaceSettings={{
          id: "workspace-settings",
          label: "Workspace Settings",
          path: "/workspace-settings",
        }}
        onNavigate={onNavigate}
        onLogout={vi.fn()}
      />,
    );

    const trigger = screen.getByRole("button", {
      name: "Open navigation menu",
    });
    fireEvent.click(trigger);

    expect(screen.getByRole("dialog", { name: "Navigation" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Go to" })).toBeTruthy();
    expect(
      screen.getByRole("heading", { name: "Switch workspace" }),
    ).toBeTruthy();
    expect(screen.getByRole("combobox", { name: "Switch workspace" })).toBeTruthy();
    expect(document.body.style.overflow).toBe("hidden");

    fireEvent.keyDown(document, { key: "Escape" });
    await waitFor(() =>
      expect(screen.queryByRole("dialog", { name: "Navigation" })).toBeNull(),
    );
    expect(document.body.style.overflow).toBe("");
    expect(document.activeElement).toBe(trigger);
  });

  it("cleans up scroll lock, key listeners, and animation frame when modules disappear or switching to desktop", () => {
    const cancelSpy = vi.spyOn(window, "cancelAnimationFrame");
    const { rerender } = render(
      <ModuleSwitcher
        presentation="mobile"
        modules={modules}
        currentModuleId="my-work"
        onNavigate={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Open navigation menu" }));
    expect(document.body.style.overflow).toBe("hidden");

    rerender(
      <ModuleSwitcher
        presentation="desktop"
        modules={modules}
        currentModuleId="my-work"
        onNavigate={vi.fn()}
      />,
    );
    expect(document.body.style.overflow).toBe("");
    expect(cancelSpy).toHaveBeenCalled();

    rerender(
      <ModuleSwitcher
        presentation="mobile"
        modules={modules}
        currentModuleId="my-work"
        onNavigate={vi.fn()}
      />,
    );
    expect(screen.queryByRole("dialog", { name: "Navigation" })).toBeNull();

    cancelSpy.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Open navigation menu" }));
    expect(document.body.style.overflow).toBe("hidden");

    rerender(
      <ModuleSwitcher
        presentation="mobile"
        modules={[]}
        currentModuleId={null}
        onNavigate={vi.fn()}
      />,
    );
    expect(document.body.style.overflow).toBe("");
    expect(cancelSpy).toHaveBeenCalled();

    rerender(
      <ModuleSwitcher
        presentation="mobile"
        modules={modules}
        currentModuleId="my-work"
        onNavigate={vi.fn()}
      />,
    );
    expect(screen.queryByRole("dialog", { name: "Navigation" })).toBeNull();
    cancelSpy.mockRestore();
  });

  it("brings Tab focus back inside the mobile drawer when focus is outside", () => {
    render(
      <>
        <button type="button">Outside trigger</button>
        <ModuleSwitcher
          presentation="mobile"
          modules={modules}
          currentModuleId="my-work"
          onNavigate={vi.fn()}
        />
      </>,
    );
    fireEvent.click(screen.getByRole("button", { name: "Open navigation menu" }));
    const outside = screen.getByRole("button", { name: "Outside trigger" });
    outside.focus();
    fireEvent.keyDown(document, { key: "Tab" });
    const drawer = screen.getByRole("dialog", { name: "Navigation" });
    expect(drawer.contains(document.activeElement)).toBe(true);
    expect(document.activeElement).toBe(within(drawer).getByRole("button", { name: "Close navigation menu" }));

    outside.focus();
    fireEvent.keyDown(document, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(within(drawer).getByRole("link", { name: "Project Setup" }));
  });
});
