import { ChevronLeft, Menu } from "lucide-react";
import { errorText, translator } from "../../../client/src/i18n.ts";
import { useNavigation } from "../navigation.tsx";
import { useMobileBack } from "./back-layers.tsx";
import type { TitlebarProps } from "../workspace-titlebar.tsx";

export default function MobileTitlebar({
  path,
  settings,
  mobileNavigation,
  children,
  status,
  home = false,
  mobileTitle,
}: TitlebarProps) {
  const t = translator(settings.language);
  const navigation = useNavigation();
  const back = useMobileBack();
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
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => back?.back()}
        >
          <ChevronLeft size={23} aria-hidden />
        </button>
      )}
      <div className="mobile-titlebar-title">
        <h1>{mobileTitle ?? root?.label}</h1>
      </div>
      {status}
      <div className="mobile-titlebar-actions">{children}</div>
      {navigation?.error != null && (
        <p className="titlebar-error action-error" role="alert">
          {errorText(navigation.error, settings.language)}
        </p>
      )}
    </header>
  );
}
