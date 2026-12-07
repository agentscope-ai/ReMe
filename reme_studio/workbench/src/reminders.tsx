import { useEffect, useState } from "react";
import type { DisplayMessage, StudioState } from "../../client/src/protocol.ts";
import { errorText, translator } from "../../client/src/i18n.ts";
import { readRemyReminder } from "../../client/src/messages.ts";
import { useHost } from "./host.ts";
import ResourcePane, {
  ResourceMessage,
  resourceSummary,
} from "./resource-pane.tsx";
import { TimelineBadge } from "./timeline.tsx";
import { watchReadReceipt } from "./read-receipt.ts";
import { useNavigationState } from "./navigation.tsx";
import { useResource } from "./resources.ts";

export default function Reminders({
  state,
  page = "remy",
}: {
  state: StudioState;
  page?: "remy" | "tasks";
}) {
  const { action } = useHost();
  const request = useResource();
  const t = translator(state.settings.language);
  const [selected, setSelected] = useNavigationState(page, "reminder", "");
  const [error, setError] = useState<unknown>(null);
  const live = state.reminders.find((item) => item.id === selected);
  const focus = state.focusTarget;
  const archiveSession =
    focus?.kind === "reminders" && focus.id === selected
      ? focus.sessionId
      : undefined;
  const archiveKey =
    !live && selected && state.activePage === "remy" && state.clientInfo
      ? JSON.stringify([
          state.settings.endpoint,
          state.clientInfo.workspace_dir,
          selected,
          archiveSession,
        ])
      : "";
  const [archive, setArchive] = useState<{
    key: string;
    message: DisplayMessage | null;
  }>();
  const message =
    live ?? (archive?.key === archiveKey ? archive.message : null);
  useEffect(() => {
    if (!archiveKey) return;
    let active = true;
    void request<unknown>({ type: "reminder", agentName: "Remy", id: selected })
      .then((answer) => {
        if (active)
          setArchive({
            key: archiveKey,
            message: readRemyReminder(answer, selected, archiveSession),
          });
      })
      .catch(() => {
        if (active) setArchive({ key: archiveKey, message: null });
      });
    return () => {
      active = false;
    };
  }, [archiveKey, archiveSession, selected]);
  const read = state.readMessageIds.includes(selected);
  useEffect(() => {
    if (
      !message?.originSessionId ||
      read ||
      !state.chatVisible ||
      !state.chatFocused ||
      state.activePage !== page
    )
      return;
    const sessionId = message.originSessionId;
    const receipt = watchReadReceipt(async () => {
      await action({ type: "messages.read", sessionId, ids: [message.id] });
      return true;
    }, setError);
    return receipt.close;
  }, [
    message?.id,
    message?.originSessionId,
    read,
    state.chatVisible,
    state.chatFocused,
    state.activePage,
    page,
  ]);
  return (
    <>
      {error != null && (
        <p className="action-error" role="alert">
          {errorText(error, state.settings.language)}
        </p>
      )}
      <ResourcePane
        state={state}
        selected={selected}
        onSelect={setSelected}
        view="reminders"
        loading={Boolean(archiveKey && archive?.key !== archiveKey)}
        rows={state.reminders.toReversed().map((item) => {
          const unread = !state.readMessageIds.includes(item.id);
          return {
            id: item.id,
            title: resourceSummary(item.content, "Remy"),
            date: item.createdAt,
            unread,
            metadata: (
              <>
                <span>Remy</span>
                <TimelineBadge tone={unread ? "accent" : undefined}>
                  {t(unread ? "inboxUserUnread" : "inboxUserRead")}
                </TimelineBadge>
              </>
            ),
            target: { kind: "message", id: item.id },
          };
        })}
      >
        {message && (
          <ResourceMessage
            state={state}
            key={message.id}
            message={message}
            sender="Remy"
            metadata={
              live && (
                <TimelineBadge tone={read ? undefined : "accent"}>
                  {t(read ? "inboxUserRead" : "inboxUserUnread")}
                </TimelineBadge>
              )
            }
            target={{ kind: "message", id: message.id }}
          />
        )}
      </ResourcePane>
    </>
  );
}
