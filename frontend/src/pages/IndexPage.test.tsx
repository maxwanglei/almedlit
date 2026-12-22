// @vitest-environment jsdom

import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import IndexPage from "@/pages/IndexPage";

const mocks = vi.hoisted(() => ({
  getAuthPolicy: vi.fn(),
}));

vi.mock("@/api/client", () => ({
  getAuthPolicy: mocks.getAuthPolicy,
}));

beforeEach(() => {
  vi.clearAllMocks();
  mocks.getAuthPolicy.mockResolvedValue({ allow_self_registration: false });
});

afterEach(cleanup);

describe("IndexPage", () => {
  it("renders the project introduction sections, landmarks, and reference links", async () => {
    const { container } = render(<IndexPage onOpenAuth={vi.fn()} />);

    const headings = screen.getAllByRole("heading", { level: 1 });
    expect(headings).toHaveLength(1);
    expect(screen.getByRole("banner")).toBeTruthy();
    expect(screen.getByRole("navigation", { name: "Page sections" })).toBeTruthy();
    expect(screen.getByRole("main")).toBeTruthy();
    expect(screen.getByRole("contentinfo")).toBeTruthy();
    expect(
      container.querySelector(".index-hero-emblem .brand-logo--hero"),
    ).toBeTruthy();
    expect(
      container.querySelector(".index-loop-brand .brand-logo--mark"),
    ).toBeTruthy();

    const loopSection = screen.getByRole("region", {
      name: "Beyond one-way active learning",
    });
    expect(within(loopSection).getAllByRole("listitem")).toHaveLength(4);

    const capabilitiesSection = screen.getByRole("region", {
      name: "One workspace from raw papers to reproducible models",
    });
    expect(within(capabilitiesSection).getAllByRole("article")).toHaveLength(6);

    const architectureSection = screen.getByRole("region", {
      name: "Scaled from a single laptop to a hosted lab",
    });
    expect(within(architectureSection).getAllByRole("article")).toHaveLength(2);

    const fundingSection = screen.getByRole("region", {
      name: "Funding acknowledgment",
    });
    expect(fundingSection.textContent).toContain("1R50LM014942-01");
    expect(fundingSection.textContent).toContain(
      "does not necessarily represent the official views of the National Institutes of Health.",
    );
    const nlmLink = within(fundingSection).getByRole("link", {
      name: "National Library of Medicine (NLM)",
    });
    expect(nlmLink.getAttribute("href")).toBe("https://www.nlm.nih.gov/");
    expect(nlmLink.getAttribute("rel")).toBe("noopener noreferrer");

    const github = screen.getByRole("link", { name: "GitHub" });
    expect(github.getAttribute("href")).toBe(
      "https://github.com/maxwanglei/almedlit",
    );
    expect(github.getAttribute("rel")).toBe("noopener noreferrer");

    const doi = screen.getByRole("link", { name: "DOI 10.5281/zenodo.23045154" });
    expect(doi.getAttribute("href")).toBe(
      "https://doi.org/10.5281/zenodo.23045154",
    );
    expect(doi.getAttribute("rel")).toBe("noopener noreferrer");

    await waitFor(() => expect(mocks.getAuthPolicy).toHaveBeenCalledTimes(1));
  });

  it("opens login on normal Sign in clicks and preserves modifier clicks", async () => {
    const onOpenAuth = vi.fn();
    render(<IndexPage onOpenAuth={onOpenAuth} />);

    const signInLinks = screen.getAllByRole("link", { name: "Sign in" });
    expect(signInLinks.length).toBeGreaterThanOrEqual(3);
    for (const link of signInLinks) {
      expect(link.getAttribute("href")).toBe("/login");
    }

    fireEvent.click(signInLinks[0], { ctrlKey: true });
    fireEvent.click(signInLinks[0], { metaKey: true });
    expect(onOpenAuth).not.toHaveBeenCalled();

    fireEvent.click(signInLinks[0]);
    expect(onOpenAuth).toHaveBeenCalledTimes(1);
    expect(onOpenAuth).toHaveBeenCalledWith("login");

    await waitFor(() => expect(mocks.getAuthPolicy).toHaveBeenCalledTimes(1));
  });

  it("shows Create account links when self-registration is enabled and opens register mode", async () => {
    mocks.getAuthPolicy.mockResolvedValue({ allow_self_registration: true });
    const onOpenAuth = vi.fn();
    render(<IndexPage onOpenAuth={onOpenAuth} />);

    const createLinks = await screen.findAllByRole("link", {
      name: "Create account",
    });
    expect(createLinks.length).toBe(3);
    for (const link of createLinks) {
      expect(link.getAttribute("href")).toBe("/login?mode=register");
    }

    fireEvent.click(createLinks[1], { metaKey: true });
    expect(onOpenAuth).not.toHaveBeenCalled();

    fireEvent.click(createLinks[1]);
    expect(onOpenAuth).toHaveBeenCalledTimes(1);
    expect(onOpenAuth).toHaveBeenCalledWith("register");
  });

  it("hides Create account links when self-registration is disabled or policy fails", async () => {
    mocks.getAuthPolicy.mockRejectedValueOnce(new Error("Policy unavailable"));
    render(<IndexPage onOpenAuth={vi.fn()} />);

    await waitFor(() => expect(mocks.getAuthPolicy).toHaveBeenCalledTimes(1));
    expect(
      screen.queryByRole("link", { name: "Create account" }),
    ).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(
      screen.getByRole("link", { name: "Explore workflow" }).getAttribute("href"),
    ).toBe("#co-learning");
  });
});
