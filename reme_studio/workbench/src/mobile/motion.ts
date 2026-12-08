import { useLayoutEffect, useRef, type RefObject } from "react";
import type { StudioPage } from "../../../client/src/protocol.ts";
import { useNavigation } from "../navigation.tsx";

/** Slide existing panels so navigation never owns their drafts or requests. */
export function useMobilePageMotion(
  target: RefObject<HTMLElement | null>,
  page: StudioPage,
  enabled: boolean,
  direction: -1 | 1,
) {
  const motionDirection = useRef(direction);
  motionDirection.current = direction;
  const previous = useRef(page);
  const wasEnabled = useRef(enabled);
  useLayoutEffect(() => {
    const before = previous.current;
    const animate = wasEnabled.current && enabled;
    previous.current = page;
    wasEnabled.current = enabled;
    if (
      !animate ||
      before === page ||
      matchMedia("(prefers-reduced-motion: reduce)").matches
    )
      return;
    const outgoing = target.current?.querySelector<HTMLElement>(
      `[data-workspace-page="${before}"]`,
    );
    const incoming = target.current?.querySelector<HTMLElement>(
      `[data-workspace-page="${page}"]`,
    );
    if (!outgoing || !incoming?.getClientRects().length) return;
    const direction = motionDirection.current;
    outgoing.dataset.transitioning = "true";
    const timing = {
      duration: 240,
      easing: "cubic-bezier(.22,.75,.22,1)",
    };
    const animations = [
      outgoing.animate(
        [
          { transform: "translateX(0)" },
          { transform: `translateX(${-direction * 100}%)` },
        ],
        timing,
      ),
      incoming.animate(
        [
          { transform: `translateX(${direction * 100}%)` },
          { transform: "translateX(0)" },
        ],
        timing,
      ),
    ];
    let disposed = false;
    const finish = () => {
      if (!disposed) delete outgoing.dataset.transitioning;
    };
    void Promise.all(animations.map((animation) => animation.finished)).then(
      finish,
      finish,
    );
    return () => {
      animations.forEach((animation) => animation.cancel());
      finish();
      disposed = true;
    };
  }, [enabled, page, target]);
}

/** Animate a changed destination without remounting its editor, requests or scroll state. */
export function useMobileContentMotion(
  target: RefObject<HTMLElement | null>,
  destination: string,
  enabled: boolean,
) {
  const direction = useNavigation()?.direction ?? 1;
  const motionDirection = useRef(direction);
  motionDirection.current = direction;
  const previous = useRef(destination);
  useLayoutEffect(() => {
    if (previous.current === destination) return;
    previous.current = destination;
    const element = target.current;
    if (
      !enabled ||
      !element?.getClientRects().length ||
      matchMedia("(prefers-reduced-motion: reduce)").matches
    )
      return;
    const animation = element.animate(
      [
        { opacity: 0.65, translate: `${motionDirection.current * 8}px 0` },
        { opacity: 1, translate: "0 0" },
      ],
      { duration: 180, easing: "cubic-bezier(.22,.75,.22,1)" },
    );
    return () => animation.cancel();
  }, [destination, enabled, target]);
}
