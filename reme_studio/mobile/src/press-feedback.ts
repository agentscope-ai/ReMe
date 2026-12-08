/** Native pages, setup and top-layer popovers share the same press response. */
export function installPressFeedback() {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let touch: { id: number; x: number; y: number; animation: Animation } | null =
    null;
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
    const row = surface.matches(
      'a, summary, label, [role^="menuitem"], [role="option"], .mobile-setting-link, .timeline-card-open, .file-tree-row',
    );
    return surface.animate(
      field
        ? [{}, { boxShadow: "inset 0 0 0 2px var(--mobile-press-ring)" }]
        : [{}, row ? { opacity: 0.72 } : { scale: "0.965", opacity: 0.84 }],
      { duration: 100, easing: "ease-out", fill: "both" },
    );
  }

  function release(animation: Animation, activated: boolean) {
    if (activated)
      animation.currentTime = Math.max(36, Number(animation.currentTime));
    animation.playbackRate = -0.7;
    animation.onfinish = () => animation.cancel();
    animation.play();
  }

  function pointerDown(event: PointerEvent) {
    if (!event.isPrimary || event.button !== 0) return;
    touch?.animation.cancel();
    const animation = press(event);
    touch = animation
      ? { id: event.pointerId, x: event.clientX, y: event.clientY, animation }
      : null;
  }
  function endPointer(event: PointerEvent) {
    if (event.pointerId !== touch?.id) return;
    release(touch.animation, event.type === "pointerup");
    touch = null;
  }
  function pointerMove(event: PointerEvent) {
    if (
      event.pointerId === touch?.id &&
      Math.hypot(event.clientX - touch.x, event.clientY - touch.y) > 10
    )
      endPointer(event);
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
    if (event.detail === 0) {
      const animation = press(event);
      if (animation) release(animation, true);
    }
  }
  const cancel = () => {
    touch?.animation.cancel();
    touch = null;
  };
  const capture = { capture: true, passive: true };
  document.addEventListener("pointerdown", pointerDown, capture);
  document.addEventListener("pointermove", pointerMove, capture);
  document.addEventListener("pointerup", endPointer, capture);
  document.addEventListener("pointercancel", endPointer, capture);
  document.addEventListener("click", activate, true);
  window.addEventListener("blur", cancel);
  reduced.addEventListener("change", cancel);
  return () => {
    document.removeEventListener("pointerdown", pointerDown, true);
    document.removeEventListener("pointermove", pointerMove, true);
    document.removeEventListener("pointerup", endPointer, true);
    document.removeEventListener("pointercancel", endPointer, true);
    document.removeEventListener("click", activate, true);
    window.removeEventListener("blur", cancel);
    reduced.removeEventListener("change", cancel);
    window.clearTimeout(clearForwarded);
    cancel();
  };
}
