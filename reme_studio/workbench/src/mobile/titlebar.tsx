import { ChevronLeft, Menu } from "lucide-react";
import { errorText, translator } from "../../../client/src/i18n.ts";
import { useNavigation } from "../navigation.tsx";
import { useMobileBack } from "./back-layers.tsx";
import type { ReactNode } from "react";
import { useMobileLayout } from "./context.ts";

export default function MobileTitlebar({
  title,
  children,
  home = false,
}: {
  title: string;
  home?: boolean;
  children?: ReactNode;
}) {
  const menu = useMobileLayout()!;
  const t = translator(menu.language);
  const navigation = useNavigation();
  const back = useMobileBack();
  return (
    <header className="mobile-titlebar">
      {home ? (
        <button
          type="button"
          className="titlebar-button mobile-menu-toggle"
          aria-label={t("showSidebar")}
          aria-controls="mobile-navigation"
          aria-expanded={menu.open}
          aria-haspopup="dialog"
          onClick={() => menu.setOpen(true)}
        >
          <Menu size={23} aria-hidden />
        </button>
      ) : (
        <button
          type="button"
          className="titlebar-button"
          aria-label={t("goBack")}
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => back?.back()}
        >
          <ChevronLeft size={23} aria-hidden />
        </button>
      )}
      <div className="mobile-titlebar-title">
        <h1>{title}</h1>
      </div>
      <div className="mobile-titlebar-actions">{children}</div>
      {navigation?.error != null && (
        <p className="titlebar-error action-error" role="alert">
          {errorText(navigation.error, menu.language)}
        </p>
      )}
    </header>
  );
}
