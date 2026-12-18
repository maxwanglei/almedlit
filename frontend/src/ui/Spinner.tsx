import type { ReactElement } from "react";

export interface SpinnerProps {
  label: string;
  size?: "sm" | "md" | "lg";
  className?: string;
}

export function Spinner({
  label,
  size = "md",
  className,
}: SpinnerProps): ReactElement {
  return (
    <span
      className={["ae-spinner", `ae-spinner--${size}`, className]
        .filter(Boolean)
        .join(" ")}
      role="status"
      aria-label={label}
    >
      <span className="ae-spinner-ring" aria-hidden="true" />
      <span aria-hidden="true">{label}</span>
    </span>
  );
}
