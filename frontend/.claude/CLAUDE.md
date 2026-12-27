# Frontend UI changes

## Local Aether UI primitives (`src/ui/`)

The application uses local Aether UI primitives exported from `src/ui/index.ts`
(`@/ui`): `Banner`, `Button`, `ClickableCard`, `EmptyState`, `IconButton`,
`Selector`, `Spinner`, and `TextInput`. Prefer these shared primitives over
ad-hoc markup for buttons, banners, cards, empty states, dropdown selectors,
spinners, and text fields.

## Stylesheet load order (`src/main.tsx`)

The application uses a light theme. Keep the font imports and stylesheets loaded
in this exact order in `src/main.tsx`:

1. Inter and JetBrains Mono fonts (`@fontsource/inter/400.css`, `500.css`,
   `600.css`; `@fontsource/jetbrains-mono/400.css`, `500.css`)
2. `./ui/aether-reset.css`
3. `./ui/aether-tokens.css`
4. `./ui/aether-primitives.css`
5. `./styles.css`
6. `./ui/aether-shell.css`
7. `./ui/aether-flagship.css`
8. `./ui/aether-index.css`
9. `./ui/aether-consoles.css`
10. `./ui/aether-workbench.css`

## Semantic native wrappers and shared platform helpers

- Preserve semantic native elements in document editors and data workflows using
  the wrappers in `src/components/`: `NativeInput`, `NativeSelect`, and
  `NativeTextarea` (`src/components/NativeField.tsx`), `ValidatedForm`
  (`src/components/ValidatedForm.tsx`), `DialogFrame`
  (`src/components/DialogFrame.tsx`), and `ConfirmDialog`
  (`src/components/ConfirmDialog.tsx`).
- Reuse shared platform layout and presentation helpers from
  `src/platform/components.tsx`: `PlatformPageHeader`, `PlatformSection`,
  `PlatformStats`, `PlatformEmpty`, `PlatformStatus`, `PlatformRouteLink`,
  `statusVariant`, `formatStatus`, `formatCount`, `formatPercent`,
  `formatDateTime`, and `shortHash`.
- Update shared style rules when fixing repeated controls rather than adding
  page-specific overrides.

## Verification

Verify UI changes at desktop and mobile widths, covering loading, failure,
keyboard interaction, and focus management whenever those behaviors change.
From `frontend/`, run:

- `npm run lint`
- `npx tsc --noEmit`
- `npm run test:e2e:typecheck`
- `npm run audit:reachability`
- `npm test`
- `npm run test:e2e`
