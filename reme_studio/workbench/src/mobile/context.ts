import { createContext, useContext } from "react";
import type { Language } from "../../../client/src/i18n.ts";

export const MobileLayout = createContext<{
  language: Language;
  open: boolean;
  setOpen: (open: boolean) => void;
} | null>(null);

export function useMobileLayout() {
  return useContext(MobileLayout);
}
