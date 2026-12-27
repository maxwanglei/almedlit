// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { MeMembership } from "@/api/client";

import WorkspaceSwitcher from "./WorkspaceSwitcher";

const memberships: MeMembership[] = [
  {
    workspace_id: 10,
    workspace_name: "Personal",
    workspace_kind: "individual",
    role: "admin",
  },
  {
    workspace_id: 20,
    workspace_name: "Research team",
    workspace_kind: "team",
    role: "annotator",
  },
];

afterEach(cleanup);

describe("WorkspaceSwitcher", () => {
  it("requires confirmation before switching a selected membership", () => {
    const onWorkspaceChange = vi.fn();
    render(
      <WorkspaceSwitcher
        memberships={memberships}
        activeWorkspaceId={10}
        onWorkspaceChange={onWorkspaceChange}
      />,
    );

    fireEvent.change(screen.getByLabelText("Workspace"), { target: { value: "20" } });
    expect(onWorkspaceChange).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Switch workspace" }));
    expect(onWorkspaceChange).toHaveBeenCalledWith(20);
  });

  it("resets an unconfirmed selection when the active workspace changes", () => {
    const onWorkspaceChange = vi.fn();
    const props = { memberships, onWorkspaceChange };
    const { rerender } = render(<WorkspaceSwitcher {...props} activeWorkspaceId={10} />);
    fireEvent.change(screen.getByLabelText("Workspace"), { target: { value: "20" } });
    rerender(<WorkspaceSwitcher {...props} activeWorkspaceId={20} />);
    expect(screen.queryByRole("button", { name: "Switch workspace" })).toBeNull();
    rerender(<WorkspaceSwitcher {...props} activeWorkspaceId={10} />);
    expect((screen.getByLabelText("Workspace") as HTMLSelectElement).value).toBe("10");
    expect(screen.queryByRole("button", { name: "Switch workspace" })).toBeNull();
    expect(onWorkspaceChange).not.toHaveBeenCalled();
  });

  it("keeps the active workspace and effective role visible for one workspace", () => {
    render(
      <WorkspaceSwitcher
        memberships={[memberships[0]]}
        activeWorkspaceId={10}
        onWorkspaceChange={vi.fn()}
      />,
    );

    const selector = screen.getByLabelText("Workspace") as HTMLSelectElement;
    expect(selector.disabled).toBe(true);
    expect(selector.options[0]?.text).toBe("Personal · Owner");
  });

  it("uses the user-facing hierarchical role label", () => {
    render(
      <WorkspaceSwitcher
        memberships={[
          {
            workspace_id: 30,
            workspace_name: "Model lab",
            workspace_kind: "team",
            role: "trainer",
          },
        ]}
        activeWorkspaceId={30}
        onWorkspaceChange={vi.fn()}
      />,
    );

    expect(
      (screen.getByLabelText("Workspace") as HTMLSelectElement).options[0]?.text,
    ).toBe("Model lab · Model trainer");
  });

  it("preserves a non-owner role in an individual workspace", () => {
    render(
      <WorkspaceSwitcher
        memberships={[{ ...memberships[0], role: "trainer" }]}
        activeWorkspaceId={10}
        onWorkspaceChange={vi.fn()}
      />,
    );

    expect(screen.getByRole<HTMLOptionElement>("option").text).toBe("Personal · Model trainer");
  });

  it("keeps a single fallback membership unlocked and actionable when activeWorkspaceId is not in memberships", () => {
    const onWorkspaceChange = vi.fn();
    render(
      <WorkspaceSwitcher
        memberships={[memberships[0]]}
        activeWorkspaceId={20}
        onWorkspaceChange={onWorkspaceChange}
      />,
    );

    const selector = screen.getByLabelText("Workspace") as HTMLSelectElement;
    expect(selector.disabled).toBe(false);
    expect(selector.value).toBe("10");

    const switchButton = screen.getByRole("button", { name: "Switch workspace" });
    fireEvent.click(switchButton);
    expect(onWorkspaceChange).toHaveBeenCalledExactlyOnceWith(10);
  });

  it("renders an actionable fallback switcher when memberships exist and activeWorkspaceId is null", () => {
    const onWorkspaceChange = vi.fn();
    render(
      <WorkspaceSwitcher
        memberships={[memberships[0]]}
        activeWorkspaceId={null}
        onWorkspaceChange={onWorkspaceChange}
      />,
    );

    const selector = screen.getByLabelText("Workspace") as HTMLSelectElement;
    expect(selector.disabled).toBe(false);
    expect(selector.value).toBe("10");
    fireEvent.click(screen.getByRole("button", { name: "Switch workspace" }));
    expect(onWorkspaceChange).toHaveBeenCalledExactlyOnceWith(10);
  });
});
