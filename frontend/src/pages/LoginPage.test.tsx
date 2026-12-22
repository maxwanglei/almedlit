// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import LoginPage from "@/pages/LoginPage";

const mocks = vi.hoisted(() => ({
  getAuthPolicy: vi.fn(),
  login: vi.fn(),
  register: vi.fn(),
}));

vi.mock("@/api/client", () => ({
  getAuthPolicy: mocks.getAuthPolicy,
  login: mocks.login,
  register: mocks.register,
}));

function input(label: string): HTMLInputElement {
  return screen.getByLabelText(new RegExp(`^${label}`)) as HTMLInputElement;
}

beforeEach(() => {
  vi.clearAllMocks();
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
  mocks.getAuthPolicy.mockResolvedValue({ allow_self_registration: true });
  mocks.login.mockResolvedValue(undefined);
  mocks.register.mockResolvedValue(undefined);
});

afterEach(cleanup);

describe("LoginPage credential fields", () => {
  it("does not carry saved login credentials into registration", async () => {
    render(<LoginPage onAuthed={vi.fn()} />);

    expect(input("Username").value).toBe("");
    expect(input("Username").getAttribute("autocomplete")).toBe(
      "section-login username",
    );
    expect(input("Password").getAttribute("autocomplete")).toBe(
      "section-login current-password",
    );

    fireEvent.change(input("Username"), { target: { value: "test3" } });
    fireEvent.change(input("Password"), { target: { value: "old-password" } });
    fireEvent.click(
      await screen.findByRole("button", { name: "Create an account" }),
    );

    expect(input("Username").value).toBe("");
    expect(input("Password").value).toBe("");
    expect(input("Username").getAttribute("autocomplete")).toBe(
      "section-register username",
    );
    expect(input("Password").getAttribute("autocomplete")).toBe(
      "section-register new-password",
    );
    expect(input("Display name").getAttribute("autocomplete")).toBe(
      "section-register name",
    );
  });

  it("submits only credentials entered in the fresh registration form", async () => {
    const onAuthed = vi.fn();
    render(<LoginPage onAuthed={onAuthed} />);

    fireEvent.change(input("Username"), { target: { value: "test3" } });
    fireEvent.change(input("Password"), { target: { value: "old-password" } });
    fireEvent.click(
      await screen.findByRole("button", { name: "Create an account" }),
    );

    fireEvent.change(input("Username"), { target: { value: "fresh-user" } });
    fireEvent.change(input("Password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Register" }));

    await waitFor(() =>
      expect(mocks.register).toHaveBeenCalledWith(
        "fresh-user",
        "correct-horse-battery",
        {
          displayName: undefined,
          workspaceKind: "individual",
          workspaceName: undefined,
        },
      ),
    );
    expect(onAuthed).toHaveBeenCalledWith(true);
  });

  it("hides account creation when self-registration is disabled", async () => {
    mocks.getAuthPolicy.mockResolvedValue({ allow_self_registration: false });
    render(<LoginPage onAuthed={vi.fn()} />);

    await waitFor(() => expect(mocks.getAuthPolicy).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();
    expect(
      screen.queryByRole("button", { name: "Create an account" }),
    ).toBeNull();
  });

  it("keeps account creation hidden when the auth policy request fails", async () => {
    mocks.getAuthPolicy.mockRejectedValue(new Error("Policy unavailable"));
    render(<LoginPage onAuthed={vi.fn()} />);

    await waitFor(() => expect(mocks.getAuthPolicy).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Create an account" })).toBeNull();
    expect(screen.queryByText("Authentication failed")).toBeNull();
  });

  it("opens registration when initialMode is register and self-registration is enabled", async () => {
    render(<LoginPage initialMode="register" onAuthed={vi.fn()} />);

    expect(await screen.findByRole("button", { name: "Register" })).toBeTruthy();
    expect(screen.getByText("Create your workspace")).toBeTruthy();
  });

  it("stays in sign-in mode when initialMode is register but policy disables registration", async () => {
    mocks.getAuthPolicy.mockResolvedValue({ allow_self_registration: false });
    render(<LoginPage initialMode="register" onAuthed={vi.fn()} />);

    await waitFor(() => expect(mocks.getAuthPolicy).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Register" })).toBeNull();
  });

  it("stays in sign-in mode when initialMode is register and policy request fails", async () => {
    mocks.getAuthPolicy.mockRejectedValue(new Error("Policy unavailable"));
    render(<LoginPage initialMode="register" onAuthed={vi.fn()} />);

    await waitFor(() => expect(mocks.getAuthPolicy).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Register" })).toBeNull();
    expect(screen.queryByText("Authentication failed")).toBeNull();
  });

  it("does not switch modes if the user starts typing before auth policy resolves", async () => {
    let resolvePolicy!: (value: { allow_self_registration: boolean }) => void;
    mocks.getAuthPolicy.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolvePolicy = resolve;
        }),
    );

    render(<LoginPage initialMode="register" onAuthed={vi.fn()} />);
    fireEvent.change(input("Username"), { target: { value: "alice" } });

    resolvePolicy({ allow_self_registration: true });
    await screen.findByRole("button", { name: "Create an account" });

    expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Register" })).toBeNull();
    expect(input("Username").value).toBe("alice");
  });

  it("renders a back-to-overview link and invokes onBackToIndex only on normal clicks", () => {
    const onBackToIndex = vi.fn();
    render(<LoginPage onAuthed={vi.fn()} onBackToIndex={onBackToIndex} />);

    const link = screen.getByRole("link", { name: "Back to AL-MedLit overview" });
    expect(link.getAttribute("href")).toBe("/");

    fireEvent.click(link, { ctrlKey: true });
    expect(onBackToIndex).not.toHaveBeenCalled();

    fireEvent.click(link);
    expect(onBackToIndex).toHaveBeenCalledTimes(1);
  });
});
