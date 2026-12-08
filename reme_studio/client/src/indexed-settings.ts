import type { SettingsBackend } from "./settings-profile.ts";

// A single IndexedDB transaction compares and replaces the settings across tabs.
export class IndexedSettings implements SettingsBackend {
  private async access<T>(
    mode: IDBTransactionMode,
    operation: (store: IDBObjectStore, text: string | null) => T,
  ): Promise<T> {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open("reme-studio");
      request.onupgradeneeded = () =>
        request.result.createObjectStore("settings");
      request.onerror = () => reject(request.error);
      request.onsuccess = () => resolve(request.result);
    });
    try {
      return await new Promise<T>((resolve, reject) => {
        const transaction = db.transaction("settings", mode);
        const store = transaction.objectStore("settings");
        let result: T;
        const request = store.get("document");
        request.onsuccess = () => {
          result = operation(store, request.result ?? null);
        };
        transaction.oncomplete = () => resolve(result);
        transaction.onabort = () =>
          reject(
            transaction.error ?? new Error("Settings transaction aborted"),
          );
      });
    } finally {
      db.close();
    }
  }

  read() {
    return this.access("readonly", (_, text) => text);
  }
  replace(previous: string | null, next: string) {
    return this.access("readwrite", (store, text) => {
      if (text !== previous) return false;
      store.put(next, "document");
      return true;
    });
  }

  // Browser credentials belong to this site and browser profile, like the connection itself.
  async seal(_endpoint: string, _field: string, value: string) {
    return value;
  }
  async open(_endpoint: string, _field: string, value: string) {
    return value;
  }
}
