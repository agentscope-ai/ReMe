import { useRef, type ReactNode } from "react";
import MobileTitlebar from "./titlebar.tsx";
import { useMobileContentMotion } from "./motion.ts";

export default function MobilePage({
  title,
  home,
  actions,
  navigation,
  contentKey,
  directory = false,
  children,
}: {
  title: string;
  home?: boolean;
  actions?: ReactNode;
  navigation?: ReactNode;
  contentKey?: string;
  directory?: boolean;
  children: ReactNode;
}) {
  const main = useRef<HTMLDivElement>(null);
  useMobileContentMotion(main, contentKey ?? title, true);
  return (
    <div
      className="mobile-page"
      data-mobile-view={directory ? "navigation" : "content"}
    >
      <MobileTitlebar title={title} home={home}>
        {actions}
      </MobileTitlebar>
      {navigation && (
        <div className="mobile-local-navigation">{navigation}</div>
      )}
      <div
        className={directory ? "mobile-page-directory" : "mobile-page-body"}
        ref={main}
      >
        {children}
      </div>
    </div>
  );
}
