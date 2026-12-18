import type { ReactElement, ReactNode } from "react";

export interface ClickableCardProps {
  label: string;
  isDisabled?: boolean;
  onClick?: () => void;
  className?: string;
  children: ReactNode;
  type?: "button" | "submit" | "reset";
}

export function ClickableCard({
  label,
  isDisabled = false,
  onClick,
  className,
  children,
  type = "button",
}: ClickableCardProps): ReactElement {
  return (
    <button
      type={type}
      aria-label={label}
      disabled={isDisabled}
      onClick={onClick}
      className={["ae-clickable-card", className].filter(Boolean).join(" ")}
    >
      {children}
    </button>
  );
}
