import type { ReactElement, ReactNode } from "react";
import { Inbox } from "lucide-react";

export interface EmptyStateProps {
  title: string;
  description: string;
  icon?: ReactNode;
  actions?: ReactNode;
  className?: string;
}

export function EmptyState({
  title,
  description,
  icon,
  actions,
  className,
}: EmptyStateProps): ReactElement {
  return (
    <div className={["ae-empty", className].filter(Boolean).join(" ")}>
      <span className="ae-card-icon ae-card-icon--soft ae-empty-icon" aria-hidden="true">
        {icon ?? <Inbox size={20} strokeWidth={1.75} />}
      </span>
      <h3 className="ae-empty-title">{title}</h3>
      <p className="ae-empty-description">{description}</p>
      {actions ? <div className="ae-empty-actions">{actions}</div> : null}
    </div>
  );
}
