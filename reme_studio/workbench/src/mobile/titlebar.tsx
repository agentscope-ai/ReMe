import { ChevronLeft, Menu } from "lucide-react";
import { useState } from "react";
import { errorText, translator } from "../../../client/src/i18n.ts";
import { useNavigation, useNavigationState } from "../navigation.tsx";
import { useHost } from "../host.ts";
import type { TitlebarProps } from "../workspace-titlebar.tsx";

export default function MobileTitlebar({
  path,
  settings,
  mobileNavigation,
  children,
  status,
  onBack,
  home = false,
  mobileTitle,
}: TitlebarProps) {
  const t = translator(settings.language);
  const navigation = useNavigation();
  const { action } = useHost();
  const [error, setError] = useState<unknown>(null);
  const [, setSection] = useNavigationState("remy", "section", "chat");
  const root = path[0];
  return (
    <header className="workspace-titlebar mobile-titlebar">
      {home ? (
        <button
          type="button"
          className="titlebar-button mobile-menu-toggle"
          aria-label={t("showSidebar")}
          aria-controls="mobile-navigation"
          aria-expanded={mobileNavigation?.open ?? false}
          aria-haspopup="dialog"
          onClick={() => mobileNavigation?.setOpen(true)}
        >
          <Menu size={23} aria-hidden />
        </button>
      ) : (
        <button
          type="button"
          className="titlebar-button"
          aria-label={t("goBack")}
          data-mobile-back
          disabled={navigation?.blocked}
          onClick={() => {
            const back = () => {
              if (onBack) onBack();
              else {
                setSection("chat");
                void action({ type: "page.select", page: "remy" }).catch(
                  setError,
                );
              }
            };
            if (navigation) navigation.returnTo(back);
            else back();
          }}
        >
          <ChevronLeft size={23} aria-hidden />
        </button>
      )}
      <div className="mobile-titlebar-title">
        <h1>{mobileTitle ?? root?.label}</h1>
      </div>
      {status}
      <div className="mobile-titlebar-actions">{children}</div>
      {(navigation?.error ?? error) != null && (
        <p className="titlebar-error action-error" role="alert">
          {errorText(navigation?.error ?? error, settings.language)}
        </p>
      )}
    </header>
  );
}
