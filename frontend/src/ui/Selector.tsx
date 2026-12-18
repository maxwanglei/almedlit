import { useId, type ReactElement } from "react";
import { ChevronDown } from "lucide-react";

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
  placement?: string;
  isDisabled?: boolean;
  className?: string;
  id?: string;
}

export function Selector({
  label,
  value,
  onChange,
  options,
  width,
  isDisabled = false,
  className,
  id,
}: SelectorProps): ReactElement {
  const generatedId = useId();
  const selectId = id ?? generatedId;

  return (
    <div
      className={["ae-field", className].filter(Boolean).join(" ")}
      style={width !== undefined ? { width } : undefined}
    >
      <label htmlFor={selectId} className="ae-field-label">
        {label}
      </label>
      <div className="ae-select-shell">
        <select
          id={selectId}
          value={value}
          disabled={isDisabled}
          onChange={(event) => onChange(event.target.value)}
        >
          {options.map((option) => (
            <option
              key={option.value}
              value={option.value}
              disabled={option.disabled}
            >
              {option.label}
            </option>
          ))}
        </select>
        <span className="ae-select-chevron" aria-hidden="true">
          <ChevronDown size={16} strokeWidth={1.75} />
        </span>
      </div>
    </div>
  );
}
