// @vitest-environment jsdom

import { createRef } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { ArrowRight, Plus } from "lucide-react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  Banner,
  Button,
  ClickableCard,
  EmptyState,
  IconButton,
  Selector,
  Spinner,
  TextInput,
} from "./index";

afterEach(cleanup);

describe("Aether UI primitives", () => {
  it("renders Button with primary charcoal chip hidden from accessible name", () => {
    const onClick = vi.fn();
    render(
      <Button
        label="Create project"
        variant="primary"
        chipIcon={<ArrowRight size={16} />}
        onClick={onClick}
      />,
    );

    const button = screen.getByRole("button", { name: "Create project" });
    expect(button.className).toContain("ae-btn--primary");
    const chip = button.querySelector(".ae-btn-chip");
    expect(chip).not.toBeNull();
    expect(chip?.getAttribute("aria-hidden")).toBe("true");
    fireEvent.click(button);
    expect(onClick).toHaveBeenCalledOnce();
  });

  it("renders Button primary without chipIcon as solid charcoal anchor", () => {
    render(<Button label="Save" variant="primary" />);
    const button = screen.getByRole("button", { name: "Save" });
    expect(button.className).toContain("ae-btn--solid");
    expect(button.querySelector(".ae-btn-chip")).toBeNull();
  });

  it("supports isIconOnly, isDisabled, and isLoading on Button", () => {
    const { rerender } = render(
      <Button
        label="Add workspace"
        tooltip="Manage workspaces"
        icon={<Plus size={16} />}
        isIconOnly
        variant="ghost"
        size="sm"
      />,
    );

    const iconBtn = screen.getByRole("button", { name: "Add workspace" });
    expect(iconBtn.getAttribute("title")).toBe("Manage workspaces");
    expect(iconBtn.className).toContain("ae-btn--icon");

    rerender(<Button label="Submitting" variant="primary" isDisabled isLoading />);
    const disabledBtn = screen.getByRole("button", { name: "Submitting" }) as HTMLButtonElement;
    expect(disabledBtn.disabled).toBe(true);
    expect(disabledBtn.getAttribute("aria-busy")).toBe("true");
  });

  it("forwards ref, aria-label, and title on IconButton", () => {
    const ref = createRef<HTMLButtonElement>();
    const onClick = vi.fn();
    render(
      <IconButton
        ref={ref}
        label="Open navigation menu"
        tooltip="Open menu"
        icon={<Plus size={16} />}
        aria-expanded={false}
        onClick={onClick}
      />,
    );

    const button = screen.getByRole("button", { name: "Open navigation menu" });
    expect(ref.current).toBe(button);
    expect(button.getAttribute("title")).toBe("Open menu");
    expect(button.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(button);
    expect(onClick).toHaveBeenCalledOnce();
  });

  it("satisfies auth-fields wrapper, Required label, and error accessibility on TextInput", () => {
    const ref = createRef<HTMLInputElement>();
    const onChange = vi.fn();
    render(
      <TextInput
        ref={ref}
        className="auth-field-control"
        label="Username"
        value="alice"
        onChange={onChange}
        isRequired
        htmlName="username"
        autoCapitalize="none"
        spellCheck={false}
        autoComplete="section-login username"
        status={{ type: "error", message: "Enter your username." }}
      />,
    );

    const input = screen.getByLabelText(/^Username/) as HTMLInputElement;
    expect(ref.current).toBe(input);
    expect(input.getAttribute("name")).toBe("username");
    expect(input.getAttribute("autocomplete")).toBe("section-login username");
    expect(input.getAttribute("autocapitalize")).toBe("none");
    expect(input.getAttribute("aria-invalid")).toBe("true");
    expect(input.parentElement?.className).toContain("auth-field-control");

    const label = document.querySelector(`label[for="${input.id}"]`);
    expect(label?.textContent).toContain("Required");

    const describedById = input.getAttribute("aria-describedby");
    expect(describedById).toBeTruthy();
    expect(document.getElementById(describedById!)?.textContent).toBe("Enter your username.");

    fireEvent.change(input, { target: { value: "bob" } });
    expect(onChange).toHaveBeenCalledWith("bob");
  });

  it("opens Selector popover listbox, selects an option, and restores focus on Escape", () => {
    const onChange = vi.fn();
    render(
      <Selector
        label="Workspace"
        value="individual"
        onChange={onChange}
        placement="below"
        options={[
          { value: "individual", label: "Individual" },
          { value: "team", label: "Team" },
        ]}
      />,
    );

    const trigger = screen.getByRole("combobox", { name: "Workspace" });
    expect(trigger.textContent).toContain("Individual");
    expect(trigger.getAttribute("aria-expanded")).toBe("false");

    fireEvent.click(trigger);
    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    const listbox = screen.getByRole("listbox");
    expect(listbox.closest("[popover]")).not.toBeNull();
    expect(listbox.closest('[role="dialog"]')).not.toBeNull();

    const teamOption = screen.getByRole("option", { name: "Team" });
    fireEvent.click(teamOption);
    expect(onChange).toHaveBeenCalledWith("team");
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(document.activeElement).toBe(trigger);

    fireEvent.click(trigger);
    expect(screen.getByRole("listbox")).toBeTruthy();
    fireEvent.keyDown(screen.getByRole("listbox"), { key: "Escape" });
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it("renders Banner with role=alert on error and endContent", () => {
    render(
      <Banner
        status="error"
        title="Sign out failed"
        description="Try again."
        endContent={<Button label="Retry" size="sm" />}
      />,
    );

    const banner = screen.getByRole("alert");
    expect(banner.textContent).toContain("Sign out failed");
    expect(banner.textContent).toContain("Try again.");
    expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
  });

  it("renders ClickableCard as native button with exact aria-label", () => {
    const onClick = vi.fn();
    render(
      <ClickableCard label="Annotate" isDisabled={false} onClick={onClick}>
        <small>Recommended</small>
        <strong>Annotate</strong>
        <span>Private projects</span>
      </ClickableCard>,
    );

    const card = screen.getByRole("button", { name: "Annotate" }) as HTMLButtonElement;
    expect(card.type).toBe("button");
    expect(card.disabled).toBe(false);
    fireEvent.click(card);
    expect(onClick).toHaveBeenCalledOnce();
  });

  it("renders EmptyState title, description, and actions", () => {
    render(
      <EmptyState
        title="No projects yet"
        description="Create a project to begin."
        actions={<Button label="Create project" variant="primary" />}
      />,
    );

    expect(screen.getByText("No projects yet")).toBeTruthy();
    expect(screen.getByText("Create a project to begin.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Create project" })).toBeTruthy();
  });

  it("renders Spinner with exact accessible status name", () => {
    render(<Spinner label="Loading project…" size="md" />);
    expect(
      screen.getByRole("status", { name: "Loading project…" }),
    ).toBeTruthy();
  });
});
