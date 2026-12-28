import { defineAsyncComponent, h } from "vue";
import DefaultTheme from "vitepress/theme";
import CopyMarkdownButton from "./CopyMarkdownButton.vue";
import DiagramViewer from "./DiagramViewer.vue";
import HomePage from "./HomePage.vue";
import LanguageSwitch from "./LanguageSwitch.vue";
import SourceLink from "./SourceLink.vue";
import TrafficPage from "./TrafficPage.vue";
import "./custom.css";

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component("AgentExplorer", defineAsyncComponent(() => import("./AgentExplorer.vue")));
    app.component("HomePage", HomePage);
    app.component("TrafficPage", TrafficPage);
  },
  Layout() {
    return h(DefaultTheme.Layout, null, {
      "nav-bar-content-after": () => h(LanguageSwitch),
      "doc-before": () => h(CopyMarkdownButton),
      "doc-after": () => [h(SourceLink), h(DiagramViewer)],
    });
  },
};
