import {
  useEffect,
  useRef,
  useState,
  type ReactNode,
  type MouseEvent as ReactMouseEvent,
} from "react";
import { Button, IconButton } from "@/ui";
import {
  BrainCircuit,
  ClipboardList,
  FolderKanban,
  Menu,
  PackageOpen,
  ShieldCheck,
  X,
  type LucideIcon,
} from "lucide-react";

import type {
  ModuleDestination,
  ModuleId,
  UtilityDestination,
} from "@/navigation/moduleNavigation";
import { focusableElements } from "./DialogFrame";

interface ModuleSwitcherProps {
  modules: ModuleDestination[];
  currentModuleId: ModuleId | null;
  onNavigate: (path: string) => void;
  presentation?: "responsive" | "desktop" | "mobile";
  workspaceSwitcher?: ReactNode;
  workspaceSettings?: UtilityDestination | null;
  workspaceSettingsCurrent?: boolean;
  onLogout?: () => void;
}

const MODULE_ICONS: Record<ModuleId, LucideIcon> = {
  "my-work": ClipboardList,
  projects: FolderKanban,
  training: BrainCircuit,
  models: PackageOpen,
  administration: ShieldCheck,
};

export function shouldHandleSpaClick(
  event: Pick<
    ReactMouseEvent<HTMLAnchorElement>,
    "button" | "defaultPrevented" | "metaKey" | "ctrlKey" | "shiftKey" | "altKey"
  >,
): boolean {
  return (
    event.button === 0 &&
    !event.defaultPrevented &&
    !event.metaKey &&
    !event.ctrlKey &&
    !event.shiftKey &&
    !event.altKey
  );
}

export default function ModuleSwitcher({
  modules,
  currentModuleId,
  onNavigate,
  presentation = "responsive",
  workspaceSwitcher,
  workspaceSettings = null,
  workspaceSettingsCurrent = false,
  onLogout,
}: ModuleSwitcherProps): React.ReactElement | null {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRootRef = useRef<HTMLDivElement>(null);
  const menuButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (menuOpen && presentation === "desktop") {
      setMenuOpen(false);
    }
  }, [menuOpen, presentation]);

  useEffect(() => {
    if (!menuOpen || presentation === "desktop") {
      return;
    }
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const frame = window.requestAnimationFrame(() => {
      const initialLink =
        menuRootRef.current?.querySelector<HTMLAnchorElement>(
          "[data-drawer-initial='true']",
        );
      if (initialLink) {
        initialLink.focus();
        return;
      }
      const drawer = menuRootRef.current?.querySelector<HTMLElement>(
        ".module-navigation-drawer",
      );
      if (!drawer) {
        return;
      }
      (focusableElements(drawer)[0] ?? drawer).focus();
    });
    const handleDrawerKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        setMenuOpen(false);
        menuButtonRef.current?.focus();
        return;
      }
      if (event.key !== "Tab") {
        return;
      }
      const drawer = menuRootRef.current?.querySelector<HTMLElement>(
        ".module-navigation-drawer",
      );
      if (!drawer) {
        return;
      }
      const focusable = focusableElements(drawer);
      if (focusable.length === 0) {
        event.preventDefault();
        drawer.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const active = document.activeElement;
      if (event.shiftKey && (active === first || !drawer.contains(active))) {
        event.preventDefault();
        last.focus();
      } else if (
        !event.shiftKey &&
        (active === last || !drawer.contains(active))
      ) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", handleDrawerKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      document.body.style.overflow = previousOverflow;
      document.removeEventListener("keydown", handleDrawerKeyDown);
    };
  }, [menuOpen, presentation]);

  const renderLinks = (drawer = false): React.ReactElement[] =>
    modules.map((module, index) => {
      const ModuleIcon = MODULE_ICONS[module.id];
      return (
        <a
          key={module.id}
          href={module.path}
          aria-current={module.id === currentModuleId ? "page" : undefined}
          data-drawer-initial={drawer && index === 0 ? "true" : undefined}
          onClick={(event) => {
            if (!shouldHandleSpaClick(event)) {
              return;
            }
            event.preventDefault();
            setMenuOpen(false);
            onNavigate(module.path);
          }}
        >
          <ModuleIcon size={16} strokeWidth={1.75} aria-hidden="true" />
          <span>{module.label}</span>
        </a>
      );
    });

  const desktopNavigation =
    modules.length > 0 ? (
      <nav className="module-navigation module-navigation--topbar" aria-label="Primary">
        <div className="module-navigation-desktop">{renderLinks()}</div>
      </nav>
    ) : null;

  const mobileNavigation = (
    <div ref={menuRootRef} className="module-navigation module-navigation--mobile">
      <div className="module-navigation-mobile">
        <IconButton
          ref={menuButtonRef}
          label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
          tooltip={menuOpen ? "Close navigation menu" : "Open navigation menu"}
          icon={menuOpen ? <X size={20} /> : <Menu size={20} />}
          variant="ghost"
          size="sm"
          aria-expanded={menuOpen}
          aria-controls="module-navigation-drawer"
          onClick={() => setMenuOpen((current) => !current)}
        />
        {menuOpen ? (
          <>
            <button
              type="button"
              className="module-navigation-backdrop"
              aria-label="Close navigation menu"
              tabIndex={-1}
              onClick={() => {
                setMenuOpen(false);
                menuButtonRef.current?.focus();
              }}
            />
            <section
              id="module-navigation-drawer"
              className="module-navigation-drawer"
              role="dialog"
              aria-modal="true"
              aria-labelledby="module-navigation-title"
              tabIndex={-1}
            >
              <header>
                <div>
                  <strong id="module-navigation-title">Navigation</strong>
                  <span>AL-MedLit workspace</span>
                </div>
                <IconButton
                  label="Close navigation menu"
                  tooltip="Close navigation menu"
                  icon={<X size={20} />}
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setMenuOpen(false);
                    menuButtonRef.current?.focus();
                  }}
                />
              </header>
              {modules.length > 0 ? (
                <div className="module-navigation-drawer-section">
                  <h2>Go to</h2>
                  <nav aria-label="Mobile primary navigation">
                    {renderLinks(true)}
                  </nav>
                </div>
              ) : null}
              <div className="module-navigation-drawer-section" onClick={(event) => {
                if (event.target instanceof Element && event.target.closest("button")) setMenuOpen(false);
              }}>
                <h2>Switch workspace</h2>
                {workspaceSwitcher}
              </div>
              <footer>
                {workspaceSettings ? (
                  <a
                    href={workspaceSettings.path}
                    aria-current={
                      workspaceSettingsCurrent ? "page" : undefined
                    }
                    onClick={(event) => {
                      if (!shouldHandleSpaClick(event)) {
                        return;
                      }
                      event.preventDefault();
                      setMenuOpen(false);
                      onNavigate(workspaceSettings.path);
                    }}
                  >
                    {workspaceSettings.label}
                  </a>
                ) : null}
                {onLogout ? (
                  <Button
                    label="Sign out"
                    size="sm"
                    onClick={() => {
                      setMenuOpen(false);
                      onLogout();
                    }}
                  />
                ) : null}
              </footer>
            </section>
          </>
        ) : null}
      </div>
    </div>
  );

  if (presentation === "desktop") {
    return desktopNavigation;
  }
  if (presentation === "mobile") {
    return mobileNavigation;
  }
  return (
    <>
      {desktopNavigation}
      {mobileNavigation}
    </>
  );
}
