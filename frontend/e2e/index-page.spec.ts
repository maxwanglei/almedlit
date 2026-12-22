import AxeBuilder from "@axe-core/playwright";
import { type Page } from "@playwright/test";
import { expect, test } from "./fixtures/test";

import { installPlatformApiMock } from "./fixtures/mockPlatformApi";

test.setTimeout(60_000);

const viewports = [
  { label: "desktop", width: 1440, height: 900 },
  { label: "tablet", width: 820, height: 1180 },
  { label: "mobile", width: 390, height: 844 },
] as const;

async function disableMotion(page: Page): Promise<void> {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.addStyleTag({
    content: "*, *::before, *::after { animation: none !important; transition: none !important; caret-color: transparent !important; }",
  });
}

async function expectNoDocumentOverflow(page: Page): Promise<void> {
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          document.documentElement.scrollWidth <=
          document.documentElement.clientWidth + 1,
      ),
    )
    .toBe(true);
}

async function expectNoAxeViolations(page: Page): Promise<void> {
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa"])
    .analyze();
  expect(
    results.violations,
    results.violations
      .map(
        (violation) =>
          `${violation.id}: ${violation.nodes
            .map((node) => node.target.join(" "))
            .join(", ")}`,
      )
      .join("\n"),
  ).toEqual([]);
}

for (const viewport of viewports) {
  test.describe(`${viewport.label} public index page`, () => {
    test.use({ viewport });

    test("renders accessibly without overflow and navigates between / and /login", async ({
      page,
    }) => {
      await page.route("**/api/auth/policy", (route) =>
        route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ allow_self_registration: false }),
        }),
      );
      await page.route("**/api/auth/me", (route) =>
        route.fulfill({
          status: 401,
          contentType: "application/json",
          body: JSON.stringify({ detail: "Sign in required" }),
        }),
      );

      await page.goto("/");
      await disableMotion(page);

      await expect(page).toHaveTitle(
        "AL-MedLit — Active Learning for Biomedical NLP",
      );
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await expect(page.getByText("1R50LM014942-01").first()).toBeVisible();
      await expect(
        page.getByRole("link", { name: "Create account" }),
      ).toHaveCount(0);

      await page.keyboard.press("Tab");
      await expect(
        page.getByRole("link", { name: "Skip to main content" }),
      ).toBeFocused();

      await expectNoDocumentOverflow(page);
      await expectNoAxeViolations(page);

      await page.getByRole("link", { name: "Sign in", exact: true }).first().click();
      await expect(page).toHaveURL(/\/login$/);
      await expect(
        page.getByRole("button", { name: "Sign in", exact: true }),
      ).toBeVisible();

      await page.getByRole("link", { name: "Back to AL-MedLit overview" }).click();
      await expect(page).toHaveURL(/\/$/);
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    });
  });
}

test("signing in from / via /login opens the user workspace", async ({ page }) => {
  await installPlatformApiMock(page);
  let authenticated = false;
  await page.route("**/api/auth/me", async (route) => {
    if (authenticated) await route.fallback();
    else {
      await route.fulfill({
        status: 401,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Sign in required" }),
      });
    }
  });
  await page.route("**/api/auth/login", async (route) => {
    authenticated = true;
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ authenticated: true }),
    });
  });

  await page.goto("/");
  await page.getByRole("link", { name: "Sign in", exact: true }).first().click();
  await expect(page).toHaveURL(/\/login$/);

  await page.getByRole("textbox", { name: /^Username/ }).fill("alice");
  await page.getByLabel(/^Password/).fill("correct-password");
  await page.getByRole("button", { name: "Sign in", exact: true }).click();

  await expect(page).not.toHaveURL(/\/login/);
  await expect(page.getByRole("heading", { name: "Page not found" })).toHaveCount(0);
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
});

test("self-registration CTA opens /login?mode=register in registration mode", async ({
  page,
}) => {
  await page.route("**/api/auth/policy", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ allow_self_registration: true }),
    }),
  );
  await page.route("**/api/auth/me", (route) =>
    route.fulfill({
      status: 401,
      contentType: "application/json",
      body: JSON.stringify({ detail: "Sign in required" }),
    }),
  );

  await page.goto("/");
  await page
    .getByRole("link", { name: "Create account", exact: true })
    .first()
    .click();
  await expect(page).toHaveURL(/\/login\?mode=register$/);
  await expect(
    page.getByRole("button", { name: "Register", exact: true }),
  ).toBeVisible();
});
