<script setup lang="ts">
import { nextTick, onMounted, ref } from "vue"
import { onContentUpdated } from "vitepress"
import { useI18n } from "./useI18n"

const { text } = useI18n()
const dialog = ref<HTMLDialogElement>()
const image = ref({ src: "", alt: "" })
const viewport = ref<HTMLDivElement>()
const zoom = ref(false)

async function toggleZoom(event?: MouseEvent) {
  const panel = viewport.value
  if (!panel) return
  const box = panel.getBoundingClientRect()
  const x = event?.detail ? (event.clientX - box.left) / box.width : 0.5
  const y = event?.detail ? (event.clientY - box.top) / box.height : 0.5
  zoom.value = !zoom.value
  await nextTick()
  panel.scrollLeft = zoom.value ? x * panel.scrollWidth - panel.clientWidth / 2 : 0
  panel.scrollTop = zoom.value ? y * panel.scrollHeight - panel.clientHeight / 2 : 0
}

async function openDiagram(source: HTMLImageElement) {
  image.value = { src: source.currentSrc || source.src, alt: source.alt }
  zoom.value = false
  await nextTick()
  dialog.value?.showModal()
  viewport.value?.scrollTo(0, 0)
}

function enhance() {
  const images = document.querySelectorAll<HTMLImageElement>(".vp-doc img[data-diagram]")
  for (const img of images) {
    if (img.closest("a,button")) continue
    const button = document.createElement("button")
    button.className = "diagram"
    button.type = "button"
    button.title = text.value.diagram.enlarge
    button.setAttribute("aria-label", button.title + " · " + img.alt)
    button.onclick = () => openDiagram(img)
    img.replaceWith(button)
    button.append(img)
  }
}
onMounted(enhance)
onContentUpdated(enhance)
</script>

<template>
  <dialog ref="dialog" :aria-label="image.alt" @click.self="dialog?.close()">
    <div class="bar">
      <button @click="toggleZoom()">{{ zoom ? text.diagram.fit : text.diagram.zoom }}</button>
      <button autofocus @click="dialog?.close()">{{ text.diagram.close }} ×</button>
    </div>
    <div ref="viewport" class="viewport">
      <button v-if="image.src" type="button" class="canvas" :class="{ zoom }"
              :aria-label="zoom ? text.diagram.fit : text.diagram.zoom" @click="toggleZoom">
        <img :src="image.src" :alt="image.alt">
      </button>
    </div>
    <p>{{ image.alt }}</p>
  </dialog>
</template>

<style scoped>
dialog { position: fixed; inset: 0; width: min(95vw, 1540px); max-height: 94dvh; border-radius: 22px; margin: auto; background: var(--vp-c-bg); color: var(--vp-c-text-1); padding: 16px; border: 1px solid var(--vp-c-divider); }
dialog::backdrop { background: #060918aa; backdrop-filter: blur(6px); }
.bar { display: flex; justify-content: flex-end; gap: 12px; }
.bar button { font-size: 15px; padding: 7px 15px; border-radius: 24px; background: var(--vp-c-bg-soft); }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); }
.viewport { overflow: auto; max-height: 66dvh; margin: 16px 0; }
img { display: block; width: 100%; max-height: 65dvh; object-fit: contain; color-scheme: light; }
:global(.dark dialog .viewport img) { color-scheme: dark; }
.canvas { display: block; width: 100%; cursor: zoom-in; }
.canvas.zoom { width: max(150%, 1050px); cursor: zoom-out; }
.canvas.zoom img { max-height: none; }
.canvas:focus-visible { outline-offset: -3px; }
p { text-align: center; color: var(--vp-c-text-2); font-size: 14px; }
</style>
