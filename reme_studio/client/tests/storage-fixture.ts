import type { TestContext } from "node:test";
import { IndexedSettings } from "../src/indexed-settings.ts";

export class MemorySettings extends IndexedSettings {
  text: string | null = null;
  async read() {
    return this.text;
  }
  async replace(previous: string | null, next: string) {
    if (this.text !== previous) return false;
    this.text = next;
    return true;
  }
}

export function useLocalStorage(t: TestContext): Map<string, string> {
  const original = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const storage = new Map<string, string>();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) => storage.get(key) ?? null,
      removeItem: (key: string) => storage.delete(key),
      setItem: (key: string, value: string) => storage.set(key, value),
    },
  });
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "localStorage", original);
    else Reflect.deleteProperty(globalThis, "localStorage");
  });
  return storage;
}
