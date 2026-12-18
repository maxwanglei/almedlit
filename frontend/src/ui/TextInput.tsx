import {
  useId,
  type FocusEventHandler,
  type InputHTMLAttributes,
  type ReactElement,
  type ReactNode,
  type Ref,
} from "react";

export interface TextInputStatus {
  type: "error" | "warning" | "success";
  message: string;
}

export interface TextInputProps {
  label: string;
  value: string;
  onChange: (value: string) => void;
  type?: InputHTMLAttributes<HTMLInputElement>["type"];
  isRequired?: boolean;
  isDisabled?: boolean;
  htmlName?: string;
  id?: string;
  placeholder?: string;
  className?: string;
  width?: string | number;
  leadingIcon?: ReactNode;
  autoComplete?: InputHTMLAttributes<HTMLInputElement>["autoComplete"];
  autoCapitalize?: InputHTMLAttributes<HTMLInputElement>["autoCapitalize"];
  spellCheck?: InputHTMLAttributes<HTMLInputElement>["spellCheck"];
  status?: TextInputStatus;
  onBlur?: FocusEventHandler<HTMLInputElement>;
  onFocus?: FocusEventHandler<HTMLInputElement>;
  ref?: Ref<HTMLInputElement>;
}

export function TextInput({
  label,
  value,
  onChange,
  type = "text",
  isRequired = false,
  isDisabled = false,
  htmlName,
  id,
  placeholder,
  className,
  width,
  leadingIcon,
  autoComplete,
  autoCapitalize,
  spellCheck,
  status,
  onBlur,
  onFocus,
  ref,
}: TextInputProps): ReactElement {
  const generatedId = useId();
  const inputId = id ?? generatedId;
  const statusId = `${inputId}-status`;
  const isError = status?.type === "error";

  return (
    <div
      className="ae-field"
      style={width !== undefined ? { width } : undefined}
    >
      <label htmlFor={inputId} className="ae-field-label">
        <span>{label}</span>
        {isRequired ? (
          <span className="ae-field-req">· Required</span>
        ) : null}
      </label>
      <div
        className={["ae-input", className].filter(Boolean).join(" ")}
        data-invalid={isError ? "true" : undefined}
      >
        {leadingIcon ? (
          <span className="ae-input-icon" aria-hidden="true">
            {leadingIcon}
          </span>
        ) : null}
        <input
          ref={ref}
          id={inputId}
          name={htmlName}
          type={type}
          value={value}
          placeholder={placeholder}
          required={isRequired}
          disabled={isDisabled}
          autoComplete={autoComplete}
          autoCapitalize={autoCapitalize}
          spellCheck={spellCheck}
          aria-invalid={isError ? "true" : undefined}
          aria-describedby={status ? statusId : undefined}
          onChange={(event) => onChange(event.target.value)}
          onBlur={onBlur}
          onFocus={onFocus}
        />
      </div>
      {status ? (
        <p
          id={statusId}
          className={`ae-field-status ae-field-status--${status.type}`}
          role={isError ? "alert" : undefined}
        >
          {status.message}
        </p>
      ) : null}
    </div>
  );
}
