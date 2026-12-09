import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown, Folder, FolderPlus, Search } from "lucide-react";
import { translator, type Language } from "../../../client/src/i18n.ts";
import {
  DEFAULT_PROJECT,
  normalizeProject,
  projectLabel,
  projectValue,
  projectNameError,
  type NotebookKind,
  type NotebookProjects,
} from "../../../client/src/notebook.ts";
import { menuBounds } from "../context-menu-layout.ts";
import { useBackLayer } from "../mobile/back-layers.tsx";
import { useMobileLayout } from "../mobile/context.ts";

type Projects = NotebookProjects["items"];

export default function ProjectField({
  value,
  projects,
  loading,
  error,
  retry,
  disabled,
  language,
  kind,
  onChange,
}: {
  value: string;
  projects: Projects;
  loading: boolean;
  error?: string;
  retry: () => void;
  disabled: boolean;
  language: Language;
  kind: NotebookKind;
  onChange: (value: string) => void;
}) {
  const t = translator(language);
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  useLayoutEffect(() => {
    if (disabled) setOpen(false);
  }, [disabled]);
  const close = (restoreFocus = false) => {
    setOpen(false);
    if (restoreFocus) trigger.current?.focus({ preventScroll: true });
  };
  return (
    <div className="notebook-project-field">
      <label htmlFor={id}>{t("notebookProject")}</label>
      <button
        id={id}
        ref={trigger}
        type="button"
        className="notebook-project-trigger"
        aria-label={`${t("notebookProject")} · ${projectLabel(value, language)}`}
        aria-haspopup="dialog"
        aria-expanded={open && !disabled}
        disabled={disabled}
        onClick={() => setOpen(!open)}
        onKeyDown={(event) => {
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            setOpen(true);
          }
        }}
      >
        <span className="notebook-project-icon">
          <Folder size={17} aria-hidden />
        </span>
        <span className="notebook-project-value">
          {projectLabel(value, language)}
        </span>
        <ChevronDown size={16} aria-hidden />
      </button>
      <p className="notebook-project-hint">{t("notebookProjectHint")}</p>
      {open &&
        !disabled &&
        trigger.current &&
        createPortal(
          <ProjectPopover
            anchor={trigger.current}
            value={normalizeProject(value)}
            projects={projects}
            loading={loading}
            error={error}
            retry={retry}
            language={language}
            kind={kind}
            close={close}
            select={(name) => {
              onChange(name);
              close(true);
            }}
          />,
          document.body,
        )}
    </div>
  );
}

function ProjectPopover({
  anchor,
  value,
  projects,
  loading,
  error,
  retry,
  language,
  kind,
  close,
  select,
}: {
  anchor: HTMLButtonElement;
  value: string;
  projects: Projects;
  loading: boolean;
  error?: string;
  retry: () => void;
  language: Language;
  kind: NotebookKind;
  close: (restoreFocus?: boolean) => void;
  select: (name: string) => void;
}) {
  const t = translator(language);
  const id = useId();
  const root = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const mobile = Boolean(useMobileLayout());
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  useBackLayer(true, "menu", () => close(true));
  const names = new Map(
    projects.map((item) => [normalizeProject(item.project), item]),
  );
  for (const project of [DEFAULT_PROJECT, value])
    if (!names.has(project))
      names.set(project, { project, todo_count: 0, idea_count: 0 });
  const needle = query.trim().toLowerCase().normalize("NFC");
  const candidate = normalizeProject(projectValue(query, language));
  const nameError = query.trim() ? projectNameError(candidate) : null;
  const matches = [...names.values()]
    .filter(
      (item) =>
        item.project === candidate ||
        `${item.project}\n${projectLabel(item.project, language)}`
          .toLowerCase()
          .includes(needle),
    )
    .sort((a, b) => {
      const rank = (name: string) =>
        needle
          ? name === candidate
            ? 0
            : name.toLowerCase() === needle
              ? 1
              : 2
          : name === value
            ? 0
            : name === DEFAULT_PROJECT
              ? 1
              : 2;
      return (
        rank(a.project) - rank(b.project) ||
        a.project.localeCompare(b.project, language)
      );
    });
  const choices = matches.map((item) => {
    const error = projectNameError(item.project);
    return { ...item, create: false, disabled: Boolean(error), error };
  });
  if (query.trim() && !names.has(candidate) && !loading && !error && !nameError)
    choices.push({
      project: candidate,
      todo_count: 0,
      idea_count: 0,
      create: true,
      disabled: false,
      error: null,
    });
  const selectable = choices.flatMap((item, index) =>
    item.disabled ? [] : [index],
  );
  const index = selectable.includes(active) ? active : (selectable[0] ?? -1);
  const choiceKey = choices.map((item) => item.project).join("\n");
  useLayoutEffect(() => {
    const element = root.current!;
    element.showPopover();
    input.current?.focus({ preventScroll: true });
    return () => element.hidePopover();
  }, []);
  useLayoutEffect(() => {
    const element = root.current!;
    const position = () => {
      const view = window.visualViewport;
      const style = getComputedStyle(document.documentElement);
      const safe = (side: string) =>
        parseFloat(style.getPropertyValue(`--mobile-safe-${side}`)) || 0;
      const bounds = menuBounds(
        {
          left: view?.offsetLeft ?? 0,
          top: view?.offsetTop ?? 0,
          width: view?.width ?? innerWidth,
          height: view?.height ?? innerHeight,
        },
        { width: innerWidth, height: innerHeight },
        {
          top: safe("top"),
          right: safe("right"),
          bottom: safe("bottom"),
          left: safe("left"),
        },
      );
      const field = anchor.getBoundingClientRect();
      element.style.width = `${Math.min(bounds.width, Math.max(field.width, 300))}px`;
      const below = bounds.top + bounds.height - field.bottom - 6;
      const above = field.top - bounds.top - 6;
      const onTop = below < 260 && above > below;
      element.style.maxHeight = `${Math.max(0, Math.min(380, bounds.height, Math.max(below, above)))}px`;
      const height = element.getBoundingClientRect().height;
      element.style.left = `${Math.max(bounds.left, Math.min(field.left, bounds.left + bounds.width - element.offsetWidth))}px`;
      element.style.top = `${Math.max(bounds.top, Math.min(onTop ? field.top - height - 6 : field.bottom + 6, bounds.top + bounds.height - height))}px`;
    };
    position();
    const observer = new ResizeObserver(position);
    observer.observe(element);
    observer.observe(anchor);
    window.addEventListener("resize", position);
    document.addEventListener("scroll", position, true);
    window.visualViewport?.addEventListener("resize", position);
    window.visualViewport?.addEventListener("scroll", position);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", position);
      document.removeEventListener("scroll", position, true);
      window.visualViewport?.removeEventListener("resize", position);
      window.visualViewport?.removeEventListener("scroll", position);
    };
  }, [anchor]);
  useEffect(() => {
    const outside = (event: Event) => {
      if (
        !root.current?.contains(event.target as Node) &&
        !anchor.contains(event.target as Node)
      )
        close();
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
    };
  }, [anchor, close]);
  useEffect(() => {
    root.current
      ?.querySelector(`#${CSS.escape(`${id}-${index}`)}`)
      ?.scrollIntoView({ block: "nearest" });
  }, [id, index, choiceKey]);
  return (
    <div
      ref={root}
      className={`notebook-project-picker notebook-project-picker-${kind}`}
      data-mobile={mobile || undefined}
      popover="manual"
      role="dialog"
      aria-label={t("notebookChooseProject")}
      onKeyDown={(event) => {
        if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229)
          return;
        if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          close(true);
        } else if (
          (event.key === "ArrowDown" || event.key === "ArrowUp") &&
          selectable.length
        ) {
          event.preventDefault();
          setActive(
            selectable[
              (selectable.indexOf(index) +
                (event.key === "ArrowDown" ? 1 : -1) +
                selectable.length) %
                selectable.length
            ],
          );
        } else if (event.key === "Enter" && event.target === input.current) {
          event.preventDefault();
          if (choices[index]) select(choices[index].project);
        }
      }}
    >
      <div className="notebook-project-search">
        <Search size={16} aria-hidden />
        <input
          ref={input}
          type="text"
          role="combobox"
          aria-label={t("notebookSearchProjects")}
          aria-expanded="true"
          aria-controls={id}
          aria-autocomplete="list"
          aria-activedescendant={index >= 0 ? `${id}-${index}` : undefined}
          aria-invalid={Boolean(nameError)}
          aria-describedby={nameError ? `${id}-error` : undefined}
          placeholder={t("notebookSearchProjects")}
          value={query}
          maxLength={100000}
          onChange={(event) => {
            setQuery(event.target.value);
            setActive(0);
          }}
        />
      </div>
      <div
        className="notebook-project-options"
        id={id}
        role="listbox"
        aria-label={t("notebookProjects")}
        aria-busy={loading}
      >
        {choices.map((item, i) => (
          <button
            type="button"
            role="option"
            id={`${id}-${i}`}
            key={`${item.create}:${item.project}`}
            aria-selected={item.project === value}
            data-active={i === index}
            className={
              item.create
                ? "notebook-project-option create"
                : "notebook-project-option"
            }
            tabIndex={-1}
            disabled={item.disabled}
            onPointerMove={(event) => {
              if (event.pointerType === "mouse") setActive(i);
            }}
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => select(item.project)}
          >
            <span className="notebook-project-icon">
              {item.create ? (
                <FolderPlus size={17} aria-hidden />
              ) : (
                <Folder size={17} aria-hidden />
              )}
            </span>
            <span className="notebook-project-option-copy">
              <span>
                {item.create
                  ? t("notebookCreateProject", { name: item.project })
                  : projectLabel(item.project, language)}
              </span>
              {!item.create && (
                <small>
                  {item.error
                    ? t(item.error)
                    : t("notebookProjectCounts", {
                        todos: item.todo_count,
                        ideas: item.idea_count,
                      })}
                </small>
              )}
            </span>
            {item.project === value && <Check size={16} aria-hidden />}
          </button>
        ))}
      </div>
      {nameError && (
        <p
          id={`${id}-error`}
          className="notebook-project-status notebook-project-name-error"
          role="alert"
        >
          {t(nameError)}
        </p>
      )}
      {loading && (
        <p className="notebook-project-status" role="status">
          {t("notebookProjectLoading")}
        </p>
      )}
      {error && (
        <div className="notebook-project-status" role="alert">
          <span>{error}</span>
          <button type="button" className="text-action" onClick={retry}>
            {t("retry")}
          </button>
        </div>
      )}
    </div>
  );
}
