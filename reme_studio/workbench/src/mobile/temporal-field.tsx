import { useRef, useState } from "react";
import { createPortal } from "react-dom";
import { CalendarDays, ChevronLeft, ChevronRight, Clock } from "lucide-react";
import { translator, type Language } from "../../../client/src/i18n.ts";
import SelectField from "../select-field.tsx";
import { SettingsDialog } from "../ui.tsx";
import { useMobileLayout } from "./context.ts";

const pad = (value: number) => String(value).padStart(2, "0");
const dateValue = (date: Date) =>
  `${String(date.getFullYear()).padStart(4, "0")}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;

export default function TemporalField({
  id,
  type,
  label,
  language,
  value,
  disabled,
  required,
  onChange,
}: {
  id?: string;
  type: "date" | "time";
  label: string;
  language: Language;
  value: string;
  disabled?: boolean;
  required?: boolean;
  onChange: (value: string) => void;
}) {
  const mobile = useMobileLayout();
  const t = translator(language);
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const close = () => setOpen(false);
  const select = (value: string) => {
    onChange(value);
    close();
  };
  const openPicker = () => {
    button.current?.focus({ preventScroll: true });
    setOpen(true);
  };
  if (!mobile) {
    return (
      <input
        id={id}
        type={type}
        aria-label={label}
        value={value}
        disabled={disabled}
        required={required}
        onChange={(event) => onChange(event.currentTarget.value)}
      />
    );
  }
  const calendar = type === "date";
  const Icon = calendar ? CalendarDays : Clock;
  const pickLabel = t(calendar ? "chooseDate" : "chooseTime");
  return (
    <>
      <button
        ref={button}
        id={id}
        type="button"
        className="mobile-select mobile-temporal"
        aria-label={`${label} · ${value || pickLabel}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        disabled={disabled}
        onClick={openPicker}
      >
        <span>{value || pickLabel}</span>
        <Icon size={16} aria-hidden />
      </button>
      {required && (
        <input
          hidden
          type={type}
          aria-hidden
          value={value}
          disabled={disabled}
          required
          onChange={(event) => onChange(event.currentTarget.value)}
          onInvalid={(event) => {
            // Keep native form validation and direct focus to the visible field.
            event.preventDefault();
            const field = event.currentTarget;
            if (
              field.form?.querySelector(
                "input:invalid, textarea:invalid, select:invalid",
              ) === field
            )
              openPicker();
          }}
        />
      )}
      {open &&
        !disabled &&
        createPortal(
          <SettingsDialog title={label} close={close}>
            {calendar ? (
              <Calendar
                value={value}
                language={language}
                select={select}
                close={close}
              />
            ) : (
              <TimeChoices value={value} t={t} select={select} close={close} />
            )}
          </SettingsDialog>,
          document.body,
        )}
    </>
  );
}

function Calendar({
  value,
  language,
  select,
  close,
}: {
  value: string;
  language: Language;
  select: (value: string) => void;
  close: () => void;
}) {
  const today = new Date();
  const selected = new Date(`${value}T12:00:00`);
  const [month, setMonth] = useState(() => {
    const date = Number.isFinite(selected.getTime()) ? selected : today;
    const first = new Date(date);
    first.setDate(1);
    return first;
  });
  const t = translator(language);
  const firstWeekday = language === "zh" ? 1 : 0;
  const shift = (offset: number) => {
    const result = new Date(month);
    result.setMonth(month.getMonth() + offset);
    return result;
  };
  const year = month.getFullYear();
  const weekdays = new Intl.DateTimeFormat(language, { weekday: "short" });
  const spokenDate = new Intl.DateTimeFormat(language, { dateStyle: "full" });
  const last = shift(1);
  last.setDate(0);
  return (
    <>
      <div className="mobile-calendar-heading">
        <button
          className="icon-button"
          type="button"
          aria-label={t("previousMonth")}
          disabled={year === 1 && month.getMonth() === 0}
          onClick={() => setMonth(shift(-1))}
        >
          <ChevronLeft size={20} aria-hidden />
        </button>
        <strong role="status">
          {month.toLocaleDateString(language, {
            month: "long",
            year: "numeric",
          })}
        </strong>
        <button
          className="icon-button"
          type="button"
          aria-label={t("nextMonth")}
          disabled={year === 9999 && month.getMonth() === 11}
          onClick={() => setMonth(shift(1))}
        >
          <ChevronRight size={20} aria-hidden />
        </button>
      </div>
      <div className="mobile-calendar-days">
        {Array.from({ length: 7 }, (_, index) => (
          <span key={index}>
            {weekdays.format(new Date(2024, 0, 7 + firstWeekday + index, 12))}
          </span>
        ))}
        {Array.from({ length: last.getDate() }, (_, index) => {
          const day = new Date(month);
          day.setDate(index + 1);
          const date = dateValue(day);
          return (
            <button
              type="button"
              key={index}
              style={
                index === 0
                  ? {
                      gridColumnStart:
                        ((month.getDay() - firstWeekday + 7) % 7) + 1,
                    }
                  : undefined
              }
              aria-label={spokenDate.format(day)}
              aria-current={date === dateValue(today) ? "date" : undefined}
              aria-pressed={date === value}
              onClick={() => select(date)}
            >
              {index + 1}
            </button>
          );
        })}
      </div>
      <footer>
        {value && (
          <button className="subtle" type="button" onClick={() => select("")}>
            {t("clearDate")}
          </button>
        )}
        <button className="secondary" type="button" onClick={close}>
          {t("cancel")}
        </button>
        <button
          className="primary"
          type="button"
          onClick={() => select(dateValue(today))}
        >
          {t("today")}
        </button>
      </footer>
    </>
  );
}

const timeOptions = (size: number) =>
  Array.from({ length: size }, (_, index) => ({
    value: pad(index),
    label: pad(index),
  }));
const hours = timeOptions(24);
const minutes = timeOptions(60);

function TimeChoices({
  value,
  t,
  select,
  close,
}: {
  value: string;
  t: ReturnType<typeof translator>;
  select: (value: string) => void;
  close: () => void;
}) {
  const [initialHour, initialMinute] = (value || "00:00").split(":");
  const [hour, setHour] = useState(initialHour);
  const [minute, setMinute] = useState(initialMinute);
  return (
    <>
      <div className="mobile-clock-fields">
        <label>
          {t("timeHour")}
          <SelectField
            label={t("timeHour")}
            value={hour}
            options={hours}
            onChange={setHour}
          />
        </label>
        <label>
          {t("timeMinute")}
          <SelectField
            label={t("timeMinute")}
            value={minute}
            options={minutes}
            onChange={setMinute}
          />
        </label>
      </div>
      <footer>
        <button className="secondary" type="button" onClick={close}>
          {t("cancel")}
        </button>
        <button
          className="primary"
          type="button"
          onClick={() => select(`${hour}:${minute}`)}
        >
          {t("notebookSave")}
        </button>
      </footer>
    </>
  );
}
