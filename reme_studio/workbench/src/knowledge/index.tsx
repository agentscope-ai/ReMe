import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  BookOpen,
  CalendarDays,
  FolderTree,
  Tags,
  X,
  ChevronRight,
  ChevronDown,
  FileText,
  Folder,
  ArrowLeft,
  ArrowRight,
} from "lucide-react";
import type {
  FileSearchHit,
  StudioState,
  TagFiles,
} from "../../../client/src/protocol.ts";
import { errorText, translator, UiError } from "../../../client/src/i18n.ts";
import {
  resolveWorkspaceLink,
  shortWikiName,
} from "../../../client/src/links.ts";
import { useHost } from "../host.ts";
import { useWorkspace } from "../resources.ts";
import { buildTree, type FileTree } from "./model.ts";
import DocumentPreview from "./DocumentPreview.tsx";
import DocumentEditor from "./DocumentEditor.tsx";
import { workspaceUri } from "../../../client/src/workspace.ts";
import SearchField from "../search-field.tsx";
import { useNavigationBlocker, useNavigationState } from "../navigation.tsx";
import { useDesktopNavigation } from "../desktop-navigation.tsx";
import {
  TimelineHeading,
  TimelineList,
  TimelinePane,
  timelineDay,
} from "../timeline.tsx";

export const sources = [
  ["workspace", FolderTree, "workspaceTab"],
  ["daily", CalendarDays, "dailyTab"],
  ["digest", BookOpen, "digestTab"],
  ["tags", Tags, "memoryTagsTab"],
] as const;

type KnowledgeSource = (typeof sources)[number][0];
const DAILY_PAGE_SIZE = 40;

function Tree({
  nodes,
  selected,
  onOpen,
  depth = 0,
}: {
  nodes: FileTree[];
  selected: string;
  onOpen: (path: string) => void;
  depth?: number;
}) {
  return (
    <>
      {nodes.map((node) => (
        <TreeNode
          key={node.path}
          node={node}
          depth={depth}
          selected={selected}
          onOpen={onOpen}
        />
      ))}
    </>
  );
}
function TreeNode({
  node,
  depth,
  selected,
  onOpen,
}: {
  node: FileTree;
  depth: number;
  selected: string;
  onOpen: (path: string) => void;
}) {
  const [expanded, setExpanded] = useState(depth === 0);
  useEffect(() => {
    if (selected.startsWith(node.path + "/")) setExpanded(true);
  }, [selected, node.path]);
  return (
    <>
      <button
        className={`file-tree-row ${selected === node.path ? "selected" : ""}`}
        style={{
          paddingInlineStart: `calc(var(--sidebar-row-inset) + ${depth * 15}px)`,
        }}
        title={node.path}
        aria-expanded={node.children ? expanded : undefined}
        onClick={() =>
          node.children ? setExpanded(!expanded) : onOpen(node.path)
        }
      >
        {node.children ? (
          <>
            <ChevronRight
              className="tree-chevron"
              size={12}
              style={{ rotate: expanded ? "90deg" : undefined }}
            />
            <Folder size={15} />
          </>
        ) : (
          <>
            <span className="tree-spacer" />
            <FileText size={15} />
          </>
        )}
        <span>{node.name}</span>
      </button>
      {node.children && expanded && (
        <Tree
          nodes={node.children}
          selected={selected}
          onOpen={onOpen}
          depth={depth + 1}
        />
      )}
    </>
  );
}

export function SearchFileResult({
  hit,
  name,
  selected,
  onOpen,
  partialLabel,
}: {
  hit: FileSearchHit;
  name: string;
  selected: boolean;
  onOpen: () => void;
  partialLabel: string;
}) {
  return (
    <div className="knowledge-search-hit">
      <button
        type="button"
        className={`file-tree-row ${selected ? "selected" : ""}`}
        title={hit.path}
        onClick={onOpen}
      >
        <FileText size={15} />
        <span>{name}</span>
      </button>
      {hit.passages.map((passage) => {
        const matched = new Set(passage.matched_lines);
        return (
          <pre key={passage.start_line}>
            {passage.content
              .replace(/\n$/, "")
              .split("\n")
              .map((text, i) => {
                const line = passage.start_line + i;
                return (
                  <span key={line}>
                    <small>{line}</small>
                    {matched.has(line) ? <mark>{text}</mark> : text}
                    {"\n"}
                  </span>
                );
              })}
          </pre>
        );
      })}
      {hit.truncated && <small>{partialLabel}</small>}
    </div>
  );
}

export default function KnowledgeWorkspace({
  state,
  render,
  stack = false,
  onNavigate,
}: {
  state: StudioState;
  stack?: boolean;
  render: (view: KnowledgeView) => ReactNode;
  onNavigate?: () => void;
}) {
  const desktopNavigate = useDesktopNavigation();
  const request = useWorkspace();
  const { action } = useHost();
  const t = translator(state.settings.language);
  const active = state.activePage === "knowledge";
  const config = state.clientInfo;
  const connected = state.connection === "connected";
  const [source, setSource] = useNavigationState<KnowledgeSource>(
    "knowledge",
    "source",
    "workspace",
  );
  const [paths, setPaths] = useState<string[]>([]);
  const [searchHits, setSearchHits] = useState<FileSearchHit[]>([]);
  const [limited, setLimited] = useState(false);
  const [selected, setSelected] = useNavigationState(
    "knowledge",
    "selected",
    "",
  );
  const [document, setDocument] = useState<{
    content: string;
    image?: string;
    mtime?: string;
    version?: string;
    truncated?: boolean;
  }>();
  const [draft, setDraft] = useState("");
  const [query, setQuery] = useNavigationState("knowledge", "query", "");
  const [tags, setTags] = useState<[string, number][]>([]);
  const [tagsPage, setTagsPage] = useState(1);
  const [moreTags, setMoreTags] = useState(false);
  const [tagsLoading, setTagsLoading] = useState(true);
  const [selectedTags, setSelectedTags] = useNavigationState<string[]>(
    "knowledge",
    "tags",
    [],
  );
  const [tagError, setTagError] = useState<unknown>(null);
  const [page, setPage] = useNavigationState("knowledge", "page", 1);
  const [pages, setPages] = useState(1);
  const [dailyPage, setDailyPage] = useNavigationState(
    "knowledge",
    "dailyPage",
    1,
  );
  const [refresh, setRefresh] = useState(0);
  const [fileRevision, setFileRevision] = useState(0);
  const [tagRevision, setTagRevision] = useState(0);
  const refreshSelection = () => {
    if (selected && !editorOpen) setFileRevision((n) => n + 1);
    setRefresh((n) => n + 1);
    setTagsPage(1);
    setTagRevision((n) => n + 1);
  };
  const [showHidden, setShowHidden] = useNavigationState(
    "knowledge",
    "showHidden",
    false,
  );
  const includeHidden = source === "workspace" && showHidden;
  const [loading, setLoading] = useState(false);
  const [fileLoading, setFileLoading] = useState(false);
  const [requestError, setError] = useState<unknown>(null);
  const [fileError, setFileError] = useState<unknown>(null);
  const [linkError, setLinkError] = useState<unknown>(null);
  const [editorOpen, setEditorOpen] = useState(false);
  useNavigationBlocker("knowledge", Boolean(stack && active && editorOpen));
  useEffect(() => setDraft(query), [query]);
  const [navigationBlocked, setNavigationBlocked] = useState(false);
  const editButton = useRef<HTMLButtonElement>(null);
  const restoreEditFocus = useRef(false);
  const openedTarget = useRef<number>(undefined);
  const loadedPath = useRef("");
  const documentScroll = useRef<HTMLDivElement>(null);
  const root =
    (source === "daily"
      ? config?.daily_dir
      : source === "digest"
        ? config?.digest_dir
        : ""
    )
      ?.replace(/\\/g, "/")
      .replace(/^\/+|\/+$/g, "") ?? "";
  const supportsTags = Boolean(config?.jobs.includes("list_tags"));
  const browsingTags = source === "tags";
  const activeTags = browsingTags ? selectedTags : undefined;
  const showFiles = !browsingTags || Boolean(query || activeTags?.length);
  const listJob = query || activeTags?.length ? "search" : "list_workspace";
  const available = Boolean(config?.jobs.includes(listJob));
  const displayPath = (path: string) =>
    path.startsWith("remefs://")
      ? decodeURIComponent(path.slice("remefs://".length))
      : path;
  const pathKeys = useMemo(
    () => new Map(paths.map((path) => [displayPath(path), path])),
    [paths],
  );
  const displayPaths = useMemo(() => [...pathKeys.keys()], [pathKeys]);
  const selectedPath = displayPath(selected);
  const fileSystemSource = selected.startsWith("remefs://");
  const isImage = /\.(png|jpe?g|webp|gif|bmp)$/i.test(selected);
  const fileJob = fileSystemSource
    ? isImage
      ? "view_image"
      : "read"
    : isImage
      ? "read_image"
      : "load_file";
  const canRead = Boolean(config?.jobs.includes(fileJob));
  const error =
    config && showFiles && !available
      ? new UiError("missingJob", { job: listJob })
      : requestError;
  const daily = source === "daily";
  const showTimeline = !query && (daily || (browsingTags && showFiles));
  const timelineItems = useMemo(() => {
    if (!showTimeline) return [];
    const items = displayPaths.map((path) => {
      const relative =
        root && path.startsWith(root + "/")
          ? path.slice(root.length + 1)
          : path;
      const title = relative.split("/").at(-1) || relative;
      return {
        id: path,
        title,
        date: daily
          ? timelineDay(/^(\d{4}-\d{2}-\d{2})(?:\.md$|\/)/i.exec(relative)?.[1])
          : undefined,
        preview: relative === title ? undefined : relative,
        leading: (
          <span className="timeline-card-leading">
            <FileText size={15} aria-hidden />
          </span>
        ),
      };
    });
    if (daily) items.sort((a, b) => (b.date ?? "").localeCompare(a.date ?? ""));
    return items;
  }, [showTimeline, displayPaths, root, daily]);
  const dailyPages = Math.max(
    1,
    Math.ceil(timelineItems.length / DAILY_PAGE_SIZE),
  );
  const timelinePage = daily ? Math.min(dailyPage, dailyPages) : page;
  useEffect(() => {
    const target = state.documentTarget;
    if (!target) {
      openedTarget.current = undefined;
      return;
    }
    if (editorOpen || openedTarget.current === target.request) return;
    openedTarget.current = target.request;
    setSource("workspace");
    setQuery("");
    setDraft("");
    setSelectedTags([]);
    setPage(1);
    setSelected(target.path);
    setFileRevision((value) => value + 1);
  }, [state.documentTarget, editorOpen]);
  useEffect(() => {
    if (!editorOpen && restoreEditFocus.current) {
      restoreEditFocus.current = false;
      editButton.current?.focus({ preventScroll: true });
    }
  }, [editorOpen]);
  useEffect(() => {
    if (!active || !connected || !browsingTags || !supportsTags) return;
    let live = true;
    setTagsLoading(true);
    void request<{ items: [string, number][]; total_pages: number }>({
      type: "tags",
      page: tagsPage,
    })
      .then(({ answer }) => {
        if (!live) return;
        setTags((previous) => [
          ...new Map([...(tagsPage === 1 ? [] : previous), ...answer.items]),
        ]);
        setMoreTags(tagsPage < answer.total_pages);
        setTagError(null);
      })
      .catch((error) => {
        if (live) setTagError(error);
      })
      .finally(() => {
        if (live) setTagsLoading(false);
      });
    return () => {
      live = false;
    };
  }, [active, connected, browsingTags, supportsTags, tagsPage, tagRevision]);
  useEffect(() => {
    if (!active || !showFiles || !available || state.connection !== "connected")
      return;
    let live = true;
    setLoading(true);
    setError(null);
    const load = async () => {
      let next: string[];
      let hits: FileSearchHit[] = [];
      if (query) {
        const result = await request<string>({
          type: "search",
          query,
          tags: activeTags ?? [],
          path: root,
        });
        hits = (result.metadata.results as FileSearchHit[] | undefined) ?? [];
        next = hits.map((hit) => hit.path);
        if (live) {
          setLimited(false);
          setPages(1);
        }
      } else if (activeTags?.length) {
        const result = await request<TagFiles>({
          type: "tagFiles",
          tags: activeTags,
          path: root,
          page,
        });
        next = result.answer.items.map((item) => workspaceUri(item.path));
        if (live) {
          setPages(Math.max(1, result.answer.total_pages));
          setLimited(false);
        }
      } else {
        const result = await request<{ items: string[]; truncated: boolean }>({
          type: "list",
          path: root,
          includeHidden,
        });
        next = result.answer.items;
        if (live) {
          setLimited(result.answer.truncated);
          setPages(1);
        }
      }
      if (live) {
        setPaths(next);
        setSearchHits(hits);
      }
    };
    void load()
      .catch((error) => {
        if (live) {
          setError(error);
          setPaths([]);
        }
      })
      .finally(() => {
        if (live) setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [
    active,
    source,
    showFiles,
    includeHidden,
    available,
    state.connection,
    root,
    activeTags,
    query,
    page,
    refresh,
  ]);
  useEffect(() => {
    if (
      !active ||
      !config ||
      loading ||
      (browsingTags && supportsTags && tagsLoading)
    )
      return;
    const foreground = () => {
      if (window.document.hidden) return;
      setRefresh((n) => n + 1);
      setFileRevision((n) => n + 1);
      setTagsPage(1);
      setTagRevision((n) => n + 1);
    };
    window.document.addEventListener("visibilitychange", foreground);
    const timer = window.setInterval(() => {
      if (!window.document.hidden) setRefresh((n) => n + 1);
    }, 30_000);
    return () => {
      clearInterval(timer);
      window.document.removeEventListener("visibilitychange", foreground);
    };
  }, [active, config, loading, browsingTags, supportsTags, tagsLoading]);
  useEffect(() => {
    if (!active || !connected || !selected || editorOpen) return;
    if (!canRead) {
      setFileError(new UiError("missingJob", { job: fileJob }));
      setDocument(undefined);
      setFileLoading(false);
      return;
    }
    let live = true;
    if (loadedPath.current !== selected) {
      setFileLoading(true);
      if (documentScroll.current) documentScroll.current.scrollTop = 0;
    }
    setFileError(null);
    const image = isImage;
    void request<string>({ type: image ? "image" : "load", path: selected })
      .then((result) => {
        if (
          image &&
          (!/^image\/(png|jpeg|webp|gif|bmp)$/.test(
            String(result.metadata.mime),
          ) ||
            result.metadata.oversized)
        )
          throw new UiError("invalidWorkspaceRequest");
        if (live) {
          loadedPath.current = selected;
          setDocument({
            content: image ? "" : result.answer,
            version:
              typeof result.metadata.version === "string"
                ? result.metadata.version
                : undefined,
            truncated: result.metadata.truncated === true,
            image: image
              ? `data:${result.metadata.mime};base64,${result.answer}`
              : undefined,
            mtime:
              typeof result.metadata.mtime === "string"
                ? result.metadata.mtime
                : undefined,
          });
        }
      })
      .catch((error) => {
        if (live) {
          setFileError(error);
          setDocument(undefined);
        }
      })
      .finally(() => {
        if (live) setFileLoading(false);
      });
    return () => {
      live = false;
    };
  }, [
    active,
    connected,
    selected,
    fileRevision,
    editorOpen,
    canRead,
    fileJob,
    isImage,
  ]);
  const revision = document?.version ?? document?.mtime;
  const canEdit = Boolean(
    revision &&
    !document?.truncated &&
    config?.jobs.includes(fileSystemSource ? "write" : "save_file") &&
    /\.(mdx?|txt|csv|jsonl?|ya?ml)$/i.test(selected),
  );
  const tree = useMemo(
    () => buildTree(displayPaths, root, includeHidden),
    [displayPaths, root, includeHidden],
  );
  const showSource = (next: KnowledgeSource) => {
    if (stack || next === "daily" || source === "daily" || next === "tags")
      setSelected("");
    setDailyPage(1);
    setSource(next);
    setPage(1);
    setPages(1);
    setLimited(false);
    setPaths([]);
  };
  const leaveDocument = (next: () => void) => {
    if (desktopNavigate) desktopNavigate(next);
    else if (editorOpen) setNavigationBlocked(true);
    else next();
  };
  const selectSource = (next: KnowledgeSource) => {
    if (next !== source) leaveDocument(() => showSource(next));
  };
  const chooseTag = (tag: string) => {
    leaveDocument(() => {
      setSelected("");
      if (!browsingTags) {
        showSource("tags");
        setSelectedTags([tag]);
        setDraft("");
        setQuery("");
        return;
      }
      setPage(1);
      setSelectedTags((previous) =>
        previous.includes(tag)
          ? previous.filter((value) => value !== tag)
          : [...previous, tag],
      );
    });
  };
  const linkRequest = useRef(0);
  useEffect(() => {
    setLinkError(null);
    return () => {
      linkRequest.current++;
    };
  }, [selected, active, editorOpen]);
  const openLink = (url: string) => {
    const id = ++linkRequest.current;
    setLinkError(null);
    const failed = (error: unknown) => {
      if (id === linkRequest.current) setLinkError(error);
    };
    if (fileSystemSource && !/^https?:\/\//i.test(url)) {
      const path = resolveWorkspaceLink(url, selectedPath);
      if (!path) return;
      const target = shortWikiName(url);
      if (
        target &&
        config?.jobs.includes("resolve_wikilink") &&
        [config.daily_dir, config.digest_dir].some(
          (dir) => dir && selectedPath.startsWith(dir + "/"),
        )
      ) {
        void request<{ path: string | null; ambiguous: boolean }>({
          type: "resolveWikiLink",
          source: selected,
          target,
        })
          .then(({ answer }) => {
            if (id !== linkRequest.current) return;
            const resolved = answer.path;
            if (answer.ambiguous) throw new UiError("ambiguousWikiLink");
            if (!resolved?.startsWith("remefs://"))
              throw new UiError("invalidWorkspaceRequest");
            leaveDocument(() => setSelected(resolved));
          })
          .catch(failed);
      } else {
        leaveDocument(() => setSelected(workspaceUri(path)));
      }
      return;
    }
    void action({ type: "link.open", url, sourcePath: selectedPath }).catch(
      failed,
    );
  };
  const selectDocument = (path: string) => {
    const key = pathKeys.get(path) ?? path;
    if (key !== selected) leaveDocument(() => setSelected(key));
  };
  const preview = selected && (
    <div className="document-pane">
      {linkError !== null && (
        <div className="navigator-error" role="alert">
          {errorText(linkError, state.settings.language)}
          <button className="subtle" onClick={() => setLinkError(null)}>
            {t("closeNotice")}
          </button>
        </div>
      )}
      <div className="document-scroll" ref={documentScroll}>
        {fileError !== null ? (
          <div className="document-error" role="alert">
            {errorText(fileError, state.settings.language)}
            <button
              className="secondary"
              onClick={() => setFileRevision((n) => n + 1)}
            >
              {t("retry")}
            </button>
          </div>
        ) : fileLoading || loadedPath.current !== selected ? (
          <div className="document-loading">{t("documentLoading")}</div>
        ) : (
          document &&
          (document.image ? (
            <img
              className="knowledge-image"
              src={document.image}
              alt={selected}
            />
          ) : editorOpen && revision ? (
            <DocumentEditor
              path={selectedPath}
              content={document.content}
              mtime={document.mtime}
              language={state.settings.language}
              page="knowledge"
              active={active}
              navigationBlocked={navigationBlocked}
              save={async (content) => {
                const { metadata } = await request({
                  type: "save",
                  path: selected,
                  content,
                  ...(fileSystemSource
                    ? { expectedVersion: revision }
                    : { expectedMtime: revision }),
                });
                setDocument({
                  content,
                  version:
                    typeof metadata.version === "string"
                      ? metadata.version
                      : undefined,
                  mtime:
                    typeof metadata.mtime === "string"
                      ? metadata.mtime
                      : undefined,
                });
                setRefresh((n) => n + 1);
              }}
              onClose={() => {
                restoreEditFocus.current = true;
                setEditorOpen(false);
                setNavigationBlocked(false);
              }}
            />
          ) : (
            <DocumentPreview
              key={selected}
              path={selectedPath}
              content={document.content}
              mtime={document.mtime}
              tagKey={config?.tag_key ?? "memory_tags"}
              onTag={supportsTags ? chooseTag : undefined}
              onLink={openLink}
              onCopy={(text) => action({ type: "clipboard.copy", text })}
              onEdit={canEdit ? () => setEditorOpen(true) : undefined}
              editRef={editButton}
              language={state.settings.language}
            />
          ))
        )}
      </div>
    </div>
  );

  return render({
    source,
    selectSource,
    selected,
    closeDocument: () => selectDocument(""),
    editorOpen,
    showTimeline,
    loading:
      (showFiles && loading) || (browsingTags && supportsTags && tagsLoading),
    refresh: refreshSelection,
    search: (
      <div className="sidebar-controls">
        <SearchField
          label={t("searchKnowledge")}
          language={state.settings.language}
          value={draft}
          onSearch={(query) => {
            setQuery(query);
            setPage(1);
            setDailyPage(1);
          }}
          onChange={(value) => {
            setDraft(value);
            if (query && !value.trim()) {
              setQuery("");
              setPage(1);
              setDailyPage(1);
            }
          }}
        />
      </div>
    ),
    tags: browsingTags && (
      <section
        className="knowledge-tags"
        data-show-files={showFiles}
        aria-label={t("memoryTags")}
      >
        <div className="tags-heading">
          <p>{t("tagsGlobalHint")}</p>
          {showFiles && (
            <button
              aria-label={t("clearFilters")}
              onClick={() => {
                setSelectedTags([]);
                setDraft("");
                setQuery("");
                setPage(1);
                setPaths([]);
              }}
            >
              <X size={13} />
            </button>
          )}
        </div>
        <div
          className="knowledge-tags-content"
          aria-busy={tagsLoading && supportsTags}
        >
          {(!supportsTags && config) || tagError !== null ? (
            <p className="navigator-note" role="status">
              {t("tagsUnavailable")}
            </p>
          ) : tagsLoading && tags.length === 0 ? (
            <div className="tree-skeleton">
              <i />
              <i />
              <i />
            </div>
          ) : tags.length === 0 ? (
            <p className="navigator-note">{t("noMemoryTags")}</p>
          ) : (
            <div className="tag-cloud">
              {tags.map(([tag, count]) => (
                <button
                  key={tag}
                  aria-pressed={selectedTags.includes(tag)}
                  className={selectedTags.includes(tag) ? "selected" : ""}
                  onClick={() => chooseTag(tag)}
                >
                  <span>{tag}</span>
                  <small className="count-badge">{count}</small>
                </button>
              ))}
            </div>
          )}
          {moreTags && supportsTags && tagError === null && (
            <button
              className="text-action more-tags"
              disabled={tagsLoading}
              onClick={() => setTagsPage(tagsPage + 1)}
            >
              {t("moreTags")}
              <ChevronDown size={13} />
            </button>
          )}
        </div>
      </section>
    ),
    tree: showFiles && (
      <div className="knowledge-navigator">
        <div className="list-section-label">
          <span className="knowledge-file-count">
            {t("files")}
            {(!loading || paths.length > 0) && (
              <span className="count-badge">{paths.length}</span>
            )}
          </span>
          {source === "workspace" && !query && (
            <label className="hidden-files-option">
              <input
                type="checkbox"
                checked={showHidden}
                onChange={(event) => setShowHidden(event.currentTarget.checked)}
              />
              {t("showHiddenFiles")}
            </label>
          )}
        </div>
        {error !== null && (
          <div className="navigator-error" role="alert">
            {errorText(error, state.settings.language)}
            <button
              className="text-action"
              onClick={() => setRefresh((n) => n + 1)}
            >
              {t("retry")}
            </button>
          </div>
        )}
        {!error &&
          !loading &&
          (query ? searchHits.length : tree.length) === 0 && (
            <p className="navigator-empty">
              {t(activeTags?.length || query ? "noMatches" : "noFiles")}
            </p>
          )}
        {loading && (
          <div className="tree-skeleton">
            <i />
            <i />
            <i />
          </div>
        )}
        {query ? (
          !loading &&
          !error &&
          searchHits.map((hit) => (
            <SearchFileResult
              key={hit.path}
              hit={hit}
              name={displayPath(hit.path)}
              selected={selected === hit.path}
              partialLabel={t("partialSearchEvidence")}
              onOpen={() => {
                selectDocument(hit.path);
                onNavigate?.();
              }}
            />
          ))
        ) : (
          <Tree
            nodes={tree}
            selected={selectedPath}
            onOpen={(path) => {
              selectDocument(path);
              onNavigate?.();
            }}
          />
        )}
        {limited && <p className="navigator-note">{t("limitedFiles")}</p>}
        {pages > 1 && (
          <div className="pagination">
            <button
              aria-label={t("previousPage")}
              disabled={page <= 1}
              onClick={() => setPage(page - 1)}
            >
              <ArrowLeft size={14} />
            </button>
            <span>{t("pageLabel", { page, total: pages })}</span>
            <button
              aria-label={t("nextPage")}
              disabled={page >= pages}
              onClick={() => setPage(page + 1)}
            >
              <ArrowRight size={14} />
            </button>
          </div>
        )}
      </div>
    ),
    content: (
      <div className="knowledge-content">
        {showTimeline ? (
          <TimelinePane
            name={daily ? "daily-timeline" : "tag-timeline"}
            language={state.settings.language}
            listKey={JSON.stringify([source, query, timelinePage, activeTags])}
            detailKey={selected}
            onClose={stack && editorOpen ? undefined : () => selectDocument("")}
            heading={
              <TimelineHeading
                title={t(daily ? "dailyTab" : "memoryTagsTab")}
                icon={daily ? <CalendarDays size={22} /> : <Tags size={22} />}
                controls={
                  daily && (
                    <span className="timeline-order">
                      {t("timelineNewest")}
                    </span>
                  )
                }
              />
            }
            list={
              error !== null ? (
                <p className="timeline-empty navigator-error" role="alert">
                  {errorText(error, state.settings.language)}{" "}
                  <button
                    type="button"
                    className="text-action"
                    onClick={() => setRefresh((n) => n + 1)}
                  >
                    {t("retry")}
                  </button>
                </p>
              ) : timelineItems.length ? (
                <>
                  <TimelineList
                    key={JSON.stringify([
                      source,
                      query,
                      timelinePage,
                      activeTags,
                    ])}
                    language={state.settings.language}
                    selected={selectedPath}
                    disabled={editorOpen}
                    holdNew={daily && timelinePage === 1}
                    undatedTogether={!daily}
                    onSelect={selectDocument}
                    items={
                      daily
                        ? timelineItems.slice(
                            (timelinePage - 1) * DAILY_PAGE_SIZE,
                            timelinePage * DAILY_PAGE_SIZE,
                          )
                        : timelineItems
                    }
                  />
                  {daily && dailyPages > 1 && (
                    <nav
                      className="timeline-pagination"
                      aria-label={t("navigation")}
                    >
                      <button
                        className="icon-button"
                        aria-label={t("previousPage")}
                        disabled={editorOpen || timelinePage <= 1}
                        onClick={() => {
                          selectDocument("");
                          setDailyPage(timelinePage - 1);
                        }}
                      >
                        <ArrowLeft size={14} aria-hidden />
                      </button>
                      <span>
                        {t("pageLabel", {
                          page: timelinePage,
                          total: dailyPages,
                        })}
                      </span>
                      <button
                        className="icon-button"
                        aria-label={t("nextPage")}
                        disabled={editorOpen || timelinePage >= dailyPages}
                        onClick={() => {
                          selectDocument("");
                          setDailyPage(timelinePage + 1);
                        }}
                      >
                        <ArrowRight size={14} aria-hidden />
                      </button>
                    </nav>
                  )}
                </>
              ) : (
                <p className="timeline-empty">
                  {t(
                    loading
                      ? "documentLoading"
                      : query
                        ? "noMatches"
                        : "noFiles",
                  )}
                </p>
              )
            }
          >
            {preview}
          </TimelinePane>
        ) : selected ? (
          preview
        ) : (
          <div className="knowledge-empty">
            <div className="knowledge-illustration">
              <BookOpen size={44} strokeWidth={1} />
              <span />
              <span />
            </div>
            <h2>{t("selectDocument")}</h2>
            <p>{t("selectDocumentHint")}</p>
          </div>
        )}
      </div>
    ),
  });
}

interface KnowledgeView {
  source: KnowledgeSource;
  selectSource: (source: KnowledgeSource) => void;
  selected: string;
  closeDocument: () => void;
  editorOpen: boolean;
  showTimeline: boolean;
  loading: boolean;
  refresh: () => void;
  search: ReactNode;
  tags: ReactNode;
  tree: ReactNode;
  content: ReactNode;
}
