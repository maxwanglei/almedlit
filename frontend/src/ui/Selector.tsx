import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type ReactElement,
} from "react";
import { Check, ChevronDown } from "lucide-react";

export interface SelectorOption {
  value: string;
  label: string;
  disabled?: boolean;
}

export interface SelectorProps {
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: SelectorOption[];
  width?: string | number;
  placement?: "above" | "below" | "auto";
  isDisabled?: boolean;
  className?: string;
  id?: string;
}

function findEnabledIndex(
  options: SelectorOption[],
  startIndex: number,
  direction: 1 | -1,
): number {
  if (!options.length) return -1;
  let index = startIndex;
  for (let i = 0; i < options.length; i += 1) {
    index = (index + direction + options.length) % options.length;
    if (!options[index]?.disabled) return index;
  }
  return -1;
}

export function Selector({
  label,
  value,
  onChange,
  options,
  width,
  placement = "below",
  isDisabled = false,
  className,
  id,
}: SelectorProps): ReactElement {
  const generatedId = useId();
  const triggerId = id ?? generatedId;
  const labelId = `${triggerId}-label`;
  const listboxId = `${triggerId}-listbox`;

  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const listboxRef = useRef<HTMLUListElement>(null);

  const [open, setOpen] = useState(false);
  const [fallbackDisplay, setFallbackDisplay] = useState(false);
  const [activeIndex, setActiveIndex] = useState(() =>
    Math.max(0, options.findIndex((option) => option.value === value)),
  );
  const [popoverStyle, setPopoverStyle] = useState<CSSProperties>({
    position: "fixed",
    inset: "auto",
    margin: 0,
    opacity: 1,
  });

  const selectedOption = options.find((option) => option.value === value);

  const closeMenu = useCallback((restoreFocus = false): void => {
    const popover = popoverRef.current as (HTMLDivElement & {
      hidePopover?: () => void;
    }) | null;
    if (popover && typeof popover.hidePopover === "function") {
      try {
        popover.hidePopover();
      } catch {
        // Ignore browsers without active Popover state.
      }
    }
    setFallbackDisplay(false);
    setOpen(false);
    if (restoreFocus) {
      triggerRef.current?.focus();
    }
  }, []);

  const positionPopover = useCallback((): void => {
    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const estimatedHeight = Math.min(options.length * 40 + 12, 260);
    const spaceBelow = window.innerHeight - rect.bottom - 12;
    const spaceAbove = rect.top - 12;
    const openAbove =
      placement === "above" ||
      (placement !== "below" && spaceBelow < estimatedHeight && spaceAbove > spaceBelow) ||
      (placement === "below" && spaceBelow < Math.min(estimatedHeight, 120) && spaceAbove > spaceBelow);

    const maxWidth = Math.max(160, Math.min(rect.width, window.innerWidth - 16));
    const left = Math.max(8, Math.min(rect.left, window.innerWidth - maxWidth - 8));

    if (openAbove) {
      setPopoverStyle({
        position: "fixed",
        inset: "auto",
        margin: 0,
        opacity: 1,
        left,
        bottom: Math.max(8, window.innerHeight - rect.top + 6),
        width: maxWidth,
      });
    } else {
      setPopoverStyle({
        position: "fixed",
        inset: "auto",
        margin: 0,
        opacity: 1,
        left,
        top: rect.bottom + 6,
        width: maxWidth,
      });
    }
  }, [options.length, placement]);

  useLayoutEffect(() => {
    if (!open) return;
    positionPopover();
    const popover = popoverRef.current as (HTMLDivElement & {
      showPopover?: () => void;
    }) | null;
    if (popover) {
      if (typeof popover.showPopover === "function") {
        try {
          popover.showPopover();
        } catch {
          // Fall through to :popover-open check below.
        }
      }
      let nativeOpen = false;
      try {
        nativeOpen = popover.matches(":popover-open");
      } catch {
        nativeOpen = false;
      }
      setFallbackDisplay(!nativeOpen);
    }
    listboxRef.current?.focus({ preventScroll: true });
  }, [open, positionPopover]);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (event: PointerEvent): void => {
      const target = event.target as Node | null;
      if (!target) return;
      if (triggerRef.current?.contains(target)) return;
      if (popoverRef.current?.contains(target)) return;
      closeMenu(false);
    };
    const handleReposition = (): void => positionPopover();
    document.addEventListener("pointerdown", handlePointerDown);
    window.addEventListener("resize", handleReposition);
    window.addEventListener("scroll", handleReposition, true);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      window.removeEventListener("resize", handleReposition);
      window.removeEventListener("scroll", handleReposition, true);
    };
  }, [closeMenu, open, positionPopover]);

  function openMenu(): void {
    if (isDisabled || !options.length) return;
    const currentIndex = options.findIndex(
      (option) => option.value === value && !option.disabled,
    );
    setActiveIndex(currentIndex >= 0 ? currentIndex : findEnabledIndex(options, -1, 1));
    setOpen(true);
  }

  function selectIndex(index: number): void {
    const option = options[index];
    if (!option || option.disabled) return;
    onChange(option.value);
    closeMenu(true);
  }

  function handleTriggerKeyDown(event: KeyboardEvent<HTMLButtonElement>): void {
    if (isDisabled) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp" || event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (!open) {
        openMenu();
      } else {
        selectIndex(activeIndex);
      }
    } else if (event.key === "Escape" && open) {
      event.preventDefault();
      event.stopPropagation();
      closeMenu(true);
    }
  }

  function handleListboxKeyDown(event: KeyboardEvent<HTMLUListElement>): void {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActiveIndex((current) => findEnabledIndex(options, current, 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActiveIndex((current) => findEnabledIndex(options, current, -1));
    } else if (event.key === "Home") {
      event.preventDefault();
      setActiveIndex(findEnabledIndex(options, -1, 1));
    } else if (event.key === "End") {
      event.preventDefault();
      setActiveIndex(findEnabledIndex(options, 0, -1));
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      selectIndex(activeIndex);
    } else if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      closeMenu(true);
    } else if (event.key === "Tab") {
      closeMenu(false);
    }
  }

  return (
    <div
      className={["ae-field", className].filter(Boolean).join(" ")}
      style={width !== undefined ? { width } : undefined}
    >
      <span
        id={labelId}
        className="ae-field-label"
        onClick={() => {
          if (!isDisabled) triggerRef.current?.focus();
        }}
      >
        {label}
      </span>
      <button
        ref={triggerRef}
        id={triggerId}
        type="button"
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        aria-labelledby={labelId}
        disabled={isDisabled}
        className="ae-select-trigger"
        onClick={() => (open ? closeMenu(true) : openMenu())}
        onKeyDown={handleTriggerKeyDown}
      >
        <span className="ae-select-value">
          {selectedOption?.label ?? ""}
        </span>
        <span className="ae-select-chevron" aria-hidden="true">
          <ChevronDown size={16} strokeWidth={1.75} />
        </span>
      </button>
      {open ? (
        <div
          ref={popoverRef}
          popover="manual"
          className="ae-select-popover-layer"
          style={fallbackDisplay ? { ...popoverStyle, display: "block" } : popoverStyle}
        >
          <div
            role="dialog"
            aria-label={label}
            className="ae-select-popover"
          >
            <ul
              ref={listboxRef}
              id={listboxId}
              role="listbox"
              aria-labelledby={labelId}
              aria-activedescendant={
                open && activeIndex >= 0 && options[activeIndex]
                  ? `${listboxId}-option-${activeIndex}`
                  : undefined
              }
              tabIndex={-1}
              className="ae-select-list"
              onKeyDown={handleListboxKeyDown}
            >
              {options.map((option, index) => {
                const isSelected = option.value === value;
                const isHighlighted = index === activeIndex;
                return (
                  <li
                    key={option.value}
                    id={`${listboxId}-option-${index}`}
                    role="option"
                    aria-selected={isSelected}
                    aria-disabled={option.disabled || undefined}
                    data-highlighted={isHighlighted ? "true" : undefined}
                    className="ae-select-option"
                    onMouseEnter={() => {
                      if (!option.disabled) setActiveIndex(index);
                    }}
                    onClick={() => selectIndex(index)}
                  >
                    <span>{option.label}</span>
                    {isSelected ? (
                      <Check size={15} strokeWidth={2} aria-hidden="true" />
                    ) : null}
                  </li>
                );
              })}
            </ul>
          </div>
        </div>
      ) : null}
    </div>
  );
}
