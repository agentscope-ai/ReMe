/** Native pages, setup and top-layer popovers share the same press response. */
export function installPressFeedback() {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let animation: Animation | undefined;
  let forwarded: HTMLElement | null = null;
  let clearForwarded: number | undefined;

  function press(event: Event) {
    if (reduced.matches || !(event.target instanceof Element)) return;
    const target = event.target.closest<HTMLElement>(
      'button, a[href], input, textarea, select, summary, label, [role="button"], [role="tab"], [role="switch"], [role="option"], [role^="menuitem"]',
    );
    const control =
      target instanceof HTMLLabelElement ? target.control : target;
    if (
      !control ||
      control.closest(':disabled, [inert], [aria-disabled="true"]')
    )
      return;
    // The visible radio tile or checkbox row owns feedback for its native input.
    const choice = control.matches(
      'input[type="radio"], input[type="checkbox"]',
    );
    const surface = (choice && control.closest("label")) || control;
    const field = !choice && control.matches("input, textarea, select");
    animation?.cancel();
    const pulse = surface.animate(
      field
        ? [{ boxShadow: "inset 0 0 0 2px var(--mobile-press-ring)" }, {}]
        : [{ scale: ".975", opacity: 0.75 }, {}],
      { duration: 180, easing: "ease-out" },
    );
    animation = pulse;
    pulse.onfinish = () => {
      if (animation === pulse) animation = undefined;
    };
  }

  function pointer(event: PointerEvent) {
    if (event.isPrimary && event.button === 0) press(event);
  }
  function activate(event: MouseEvent) {
    if (!event.isTrusted || !(event.target instanceof Element)) return;
    if (event.target === forwarded) return;
    const label = event.target.closest("label");
    if (label?.control && event.target !== label.control) {
      // The label's default action dispatches another click directly to the input.
      forwarded = label.control;
      window.clearTimeout(clearForwarded);
      clearForwarded = window.setTimeout(() => (forwarded = null), 0);
    }
    // Keyboard and accessibility activation may have no preceding pointer event.
    if (event.detail === 0) press(event);
  }
  const cancel = () => animation?.cancel();
  document.addEventListener("pointerdown", pointer, {
    capture: true,
    passive: true,
  });
  document.addEventListener("pointercancel", cancel, true);
  document.addEventListener("click", activate, true);
  return () => {
    document.removeEventListener("pointerdown", pointer, true);
    document.removeEventListener("pointercancel", cancel, true);
    document.removeEventListener("click", activate, true);
    window.clearTimeout(clearForwarded);
    cancel();
  };
}
