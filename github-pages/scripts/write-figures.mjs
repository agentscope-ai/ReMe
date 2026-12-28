import { writeFile } from "node:fs/promises";
import { figures } from "./figures.mjs";

for (const [name, svg] of figures) {
  await writeFile(new URL(`../../docs/figure/${name}`, import.meta.url), svg);
}
