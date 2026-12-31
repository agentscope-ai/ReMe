import { onScopeDispose, ref, watch } from "vue";

// The same button may stay mounted across pages, tabs or examples.
export function useCopy(source) {
  const status = ref();
  let attempt = 0;
  let timer;

  function reset() {
    attempt++;
    clearTimeout(timer);
    status.value = undefined;
  }
  watch(source, reset, { flush: "sync" });
  onScopeDispose(reset);

  async function copy() {
    const value = source();
    if (!value) return;
    reset();
    const current = attempt;
    let result;
    try {
      await navigator.clipboard.writeText(value);
      result = "copied";
    } catch {
      result = "copyFailed";
    }
    if (current !== attempt) return;
    status.value = result;
    timer = setTimeout(reset, 1800);
  }

  return { copy, status, reset };
}
