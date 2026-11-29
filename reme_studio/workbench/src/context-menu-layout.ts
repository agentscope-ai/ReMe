type Insets = { top: number; right: number; bottom: number; left: number };

/** Intersect the visible viewport with the unobscured native window. */
export function menuBounds(
  view: { left: number; top: number; width: number; height: number },
  layout: { width: number; height: number },
  safe: Insets,
) {
  const left = Math.max(view.left, safe.left) + 8;
  const top = Math.max(view.top, safe.top) + 8;
  return {
    left,
    top,
    width: Math.max(
      0,
      Math.min(view.left + view.width, layout.width - safe.right) - 8 - left,
    ),
    height: Math.max(
      0,
      Math.min(view.top + view.height, layout.height - safe.bottom) - 8 - top,
    ),
  };
}
