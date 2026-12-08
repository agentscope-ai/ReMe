import { Notification } from "electron";
import type {
  SystemNotice,
  SystemNotificationHost,
} from "../../../client/src/notifications.ts";

export class SystemNotifications implements SystemNotificationHost {
  private readonly supported = Notification.isSupported();
  private readonly active = new Map<string, (dismiss: boolean) => void>();

  constructor(private readonly open: (notice: SystemNotice) => void) {}

  status(): ReturnType<SystemNotificationHost["status"]> {
    return this.supported ? "available" : "unavailable";
  }

  show(notice: SystemNotice, done: (submitted: boolean) => void): void {
    const expiresAt = notice.expiresAt ?? Date.now() + 24 * 60 * 60_000;
    if (!this.supported || Date.now() >= expiresAt) {
      done(false);
      return;
    }
    if (this.active.has(notice.id)) {
      done(true);
      return;
    }

    let notification: Notification;
    try {
      notification = new Notification({
        title: notice.title,
        body: notice.body,
        silent: true,
      });
    } catch {
      done(false);
      return;
    }

    const finish = (submitted: boolean) => {
      if (!acceptance) return;
      clearTimeout(acceptance);
      acceptance = undefined;
      done(submitted);
    };
    // A suppressed banner can still be accepted by the OS.
    let acceptance: ReturnType<typeof setTimeout> | undefined = setTimeout(
      () => finish(true),
      2000,
    );
    const expiry = setTimeout(
      () => this.remove(notice.id, true),
      Math.max(0, expiresAt - Date.now()),
    );
    this.active.set(notice.id, (dismiss) => {
      finish(true);
      clearTimeout(expiry);
      notification.removeAllListeners();
      if (dismiss) notification.close();
    });
    notification.once("show", () => finish(true));
    notification.once("click", () => {
      this.remove(notice.id, true);
      this.open(notice);
    });
    notification.on("close", ({ reason }) => {
      // On Windows the banner can disappear while the item remains clickable in Action Center.
      if (reason !== "timedOut" && reason !== "applicationHidden")
        this.remove(notice.id, false);
    });
    notification.once("failed", () => {
      finish(false);
      this.remove(notice.id, false);
    });
    try {
      notification.show();
    } catch {
      finish(false);
      this.remove(notice.id, false);
    }
  }

  close(): void {
    for (const id of this.active.keys()) this.remove(id, true);
  }

  private remove(id: string, dismiss: boolean): void {
    const entry = this.active.get(id);
    if (!entry) return;
    this.active.delete(id);
    entry(dismiss);
  }
}
