import RemyWorkspace, { type RemyProps } from "../agent-workspace.tsx";
import MobileChat from "./chat.tsx";
import MobilePage from "./page.tsx";

export default function MobileRemy(props: RemyProps) {
  return (
    <RemyWorkspace
      {...props}
      Chat={MobileChat}
      render={({ section, title, actions, content }) => (
        <MobilePage
          title={title}
          home={section === "chat"}
          actions={section === "chat" ? undefined : actions}
        >
          {content}
        </MobilePage>
      )}
    />
  );
}
