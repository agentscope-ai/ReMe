import { useId, type ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import "./style.css";

export default function SettingsCard({
  icon: Icon,
  title,
  description,
  action,
  children,
  className = "",
  headingId,
}: {
  icon: LucideIcon;
  title: string;
  description?: string;
  action?: ReactNode;
  children?: ReactNode;
  className?: string;
  headingId?: string;
}) {
  const generatedId = useId();
  const id = headingId ?? generatedId;
  return (
    <section
      className={`setting-group settings-card ${className}`}
      aria-labelledby={id}
    >
      <header className="settings-card-heading">
        <span className="settings-card-icon" aria-hidden>
          <Icon size={19} />
        </span>
        <div className="settings-card-copy">
          <h3 id={id}>{title}</h3>
          {description && <p>{description}</p>}
        </div>
        {action}
      </header>
      {children}
    </section>
  );
}
