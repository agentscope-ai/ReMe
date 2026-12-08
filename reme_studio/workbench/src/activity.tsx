import { memo, useState } from "react";
import {
  ArrowUpRight,
  BookOpen,
  ChevronRight,
  Folder,
  Image,
  LoaderCircle,
  Pencil,
  Search,
  Terminal,
  Wrench,
} from "lucide-react";
import { translator } from "../../client/src/i18n.ts";
import type { Language, TranslationKey } from "../../client/src/i18n.ts";
import type {
  SummaryItem,
  ToolAction,
  ToolItem,
} from "../../client/src/protocol.ts";
import { resolveWorkspaceFile } from "../../client/src/links.ts";
import MarkdownText from "./markdown.tsx";

export type ProcessItem = ToolItem | SummaryItem;

type FileNavigation = {
  workspace?: string;
  onOpenFile?: (path: string) => void;
};

function isFileAction(action: ToolAction): boolean {
  return ["read", "edit", "image"].includes(action.kind);
}

function fileLabel(path: string): string {
  const parts = path.split(/[\\/]/);
  const filename = parts.pop();
  const parent = parts.pop();
  if (filename === "SKILL.md" && parent && parent !== "." && parent !== "..")
    return `${parent}/${filename}`;
  return filename || path;
}

const kinds = {
  read: {
    icon: BookOpen,
    past: "activityFiles",
    running: "activityReadingFiles",
    detail: "actionRead",
    active: "actionReadRunning",
  },
  list: {
    icon: Folder,
    past: "activityListFiles",
    running: "activityListingFiles",
    detail: "actionList",
    active: "actionListRunning",
  },
  search: {
    icon: Search,
    past: "activitySearch",
    running: "activitySearching",
    detail: "actionSearch",
    active: "actionSearchRunning",
  },
  command: {
    icon: Terminal,
    past: "activityCommands",
    running: "activityRunningCommands",
    detail: "actionCommand",
    active: "actionCommandRunning",
  },
  edit: {
    icon: Pencil,
    past: "activityWriteFiles",
    running: "activityWritingFiles",
    detail: "actionEdit",
    active: "actionEditRunning",
  },
  webSearch: {
    icon: Search,
    past: "activityWebSearch",
    running: "activitySearchingWeb",
    detail: "actionWebSearch",
    active: "actionWebSearchRunning",
  },
  browse: {
    icon: BookOpen,
    past: "activityPages",
    running: "activityReadingPages",
    detail: "actionBrowse",
    active: "actionBrowseRunning",
  },
  image: {
    icon: Image,
    past: "activityImages",
    running: "activityViewingImages",
    detail: "actionImage",
    active: "actionImageRunning",
  },
  tool: {
    icon: Wrench,
    past: "activityTools",
    running: "activityCallingTools",
    detail: "actionTool",
    active: "actionToolRunning",
  },
} as const satisfies Record<
  ToolAction["kind"],
  {
    icon: unknown;
    past: TranslationKey;
    running: TranslationKey;
    detail: TranslationKey;
    active: TranslationKey;
  }
>;

const ToolOutput = memo(function ToolOutput({
  text,
  language,
}: {
  text: string;
  language: Language;
}) {
  const [full, setFull] = useState(false);
  const truncated = !full && text.length > 24000;
  return (
    <>
      <pre>
        {truncated ? `${text.slice(0, 8000)}\n…\n${text.slice(-16000)}` : text}
      </pre>
      {truncated && (
        <button className="tool-show-output" onClick={() => setFull(true)}>
          {translator(language)("showFullOutput")}
        </button>
      )}
    </>
  );
});

function ActionLabel({
  action,
  language,
  status,
  onLink,
  onRecord,
}: {
  action: ToolAction;
  language: Language;
  status: ToolItem["status"];
  onLink: (url: string) => void;
  onRecord: () => void;
}) {
  const t = translator(language);
  const { kind, target, query } = action;
  const style = kinds[kind];
  const fileAction = isFileAction(action);
  const displayTarget = target && fileAction ? fileLabel(target) : target;
  const link = target && (fileAction || kind === "browse");
  const recorded =
    fileAction || (kind === "browse" && !/^https?:\/\//i.test(target ?? ""));
  if (kind === "search" && target && query) {
    const [before, after] = t(
      status === "running" ? "actionSearchInRunning" : "actionSearchIn",
      { query },
    ).split("{target}");
    return (
      <span className="action-label">
        {status === "completed" && t("actionCompletedPrefix")}
        {before}
        <span title={target}>{displayTarget}</span>
        {after}
      </span>
    );
  }
  return (
    <span className="action-label">
      {status === "completed" ? t("actionCompletedPrefix") : ""}
      {t(status === "running" ? style.active : style.detail)}
      {target && (
        <>
          {" "}
          {link ? (
            <button
              className="action-target"
              title={
                recorded ? t("viewExecutionRecord", { path: target }) : target
              }
              onClick={(event) => {
                if (recorded) {
                  event.preventDefault();
                  onRecord();
                } else onLink(target);
              }}
            >
              {displayTarget}
            </button>
          ) : (
            <span className="action-target" title={target}>
              {displayTarget}
            </span>
          )}
        </>
      )}
      {kind === "list" && target && t("actionListSuffix")}
      {query && <> {t("actionQuery", { query })}</>}
    </span>
  );
}

const ExecutionDetails = memo(function ExecutionDetails({
  items,
  language,
  onLink,
  workspace,
  onOpenFile,
}: {
  items: ProcessItem[];
  language: Language;
  onLink: (url: string) => void;
} & FileNavigation) {
  const t = translator(language);
  return (
    <div className="activity-details">
      {items.map((item) =>
        item.type === "tool" ? (
          <ToolDetail
            key={item.id}
            tool={item}
            language={language}
            onLink={onLink}
            workspace={workspace}
            onOpenFile={onOpenFile}
          />
        ) : (
          <details key={item.id} className="reasoning-details">
            <summary>
              {t("activityReasoning")}
              <ChevronRight size={13} className="activity-chevron" />
            </summary>
            <MarkdownText
              text={item.text}
              completed={item.status !== "running"}
              onLink={onLink}
            />
          </details>
        ),
      )}
    </div>
  );
});

const ToolDetail = memo(function ToolDetail({
  tool,
  language,
  onLink,
  workspace,
  onOpenFile,
}: {
  tool: ToolItem;
  language: Language;
  onLink: (url: string) => void;
} & FileNavigation) {
  const [expanded, setExpanded] = useState(false);
  const t = translator(language);
  const files = [
    ...new Set(
      tool.actions.filter(isFileAction).map((action) => action.target),
    ),
  ].filter((path): path is string =>
    Boolean(path && resolveWorkspaceFile(path, workspace)),
  );
  return (
    <details
      className="tool-detail"
      data-status={tool.status}
      open={expanded}
      onToggle={(event) => setExpanded(event.currentTarget.open)}
    >
      <summary>
        {tool.actions.map((action, index) => {
          const Icon = kinds[action.kind].icon;
          return (
            <span className="tool-action" key={index}>
              <Icon size={15} />
              <ActionLabel
                action={action}
                language={language}
                status={tool.status}
                onLink={onLink}
                onRecord={() => setExpanded(true)}
              />
            </span>
          );
        })}
      </summary>
      {expanded && (
        <div>
          <header>
            <span>{t("executionDetails")}</span>
            <span>{t(tool.status)}</span>
          </header>
          {onOpenFile && files.length > 0 && (
            <div className="tool-file-links">
              {files.map((path) => (
                <button
                  key={path}
                  title={path}
                  onClick={() => onOpenFile(path)}
                >
                  <ArrowUpRight size={14} />
                  {t("openCurrentFile")} · {fileLabel(path)}
                </button>
              ))}
            </div>
          )}
          {tool.input && (
            <section aria-label={t("toolInput")}>
              <h4>{t("toolInput")}</h4>
              <ToolOutput text={tool.input} language={language} />
            </section>
          )}
          {tool.output && (
            <section aria-label={t("toolOutput")}>
              <h4>
                {t(
                  tool.actions.some(isFileAction)
                    ? "recordedOutput"
                    : "toolOutput",
                )}
              </h4>
              <ToolOutput text={tool.output} language={language} />
            </section>
          )}
        </div>
      )}
      {["failed", "interrupted", "waiting", "unknown"].includes(
        tool.status,
      ) && <span className="tool-outcome">{t(tool.status)}</span>}
    </details>
  );
});

export const Activity = memo(function Activity({
  items,
  language,
  onLink,
  workspace,
  onOpenFile,
}: {
  items: ProcessItem[];
  language: Language;
  onLink: (url: string) => void;
} & FileNavigation) {
  const [expanded, setExpanded] = useState(false);
  const t = translator(language);
  const tools = items.filter((item): item is ToolItem => item.type === "tool");
  const running = items.some((item) => item.status === "running");
  const groups = new Map<ToolAction["kind"], boolean>();
  for (const tool of tools)
    for (const action of tool.actions) {
      const kind =
        action.kind === "list" || action.kind === "search"
          ? action.target?.startsWith("http")
            ? "browse"
            : "read"
          : action.kind;
      groups.set(kind, Boolean(groups.get(kind)) || tool.status === "running");
    }
  if (!items.length) return null;
  const Icon = running
    ? LoaderCircle
    : kinds[groups.keys().next().value ?? "tool"].icon;
  const label = groups.size
    ? [...groups]
        .map(([kind, running]) => t(kinds[kind][running ? "running" : "past"]))
        .join(t("activitySeparator"))
    : t(running ? "thinking" : "activityReasoning");
  return (
    <details
      className="activity-group"
      onToggle={(event) => setExpanded(event.currentTarget.open)}
    >
      <summary>
        <Icon size={15} className={running ? "activity-spinner" : ""} />
        <span>{label}</span>
        <ChevronRight size={13} className="activity-chevron" />
      </summary>
      {expanded && (
        <ExecutionDetails
          items={items}
          language={language}
          onLink={onLink}
          workspace={workspace}
          onOpenFile={onOpenFile}
        />
      )}
    </details>
  );
});
