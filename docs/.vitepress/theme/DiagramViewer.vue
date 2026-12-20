<script setup lang="ts">
import { computed, nextTick, onMounted, ref } from "vue"
import { onContentUpdated, useData } from "vitepress"

const { lang } = useData()
const zh = computed(() => lang.value.startsWith("zh"))
const dialog = ref<HTMLDialogElement>()
const image = ref({ src: "", alt: "" })
const zoom = ref(false)

async function openDiagram(source: HTMLImageElement) {
  image.value = { src: source.currentSrc || source.src, alt: source.alt }
  zoom.value = window.innerWidth < 760
  await nextTick()
  dialog.value?.showModal()
}

function enhance() {
  const images = document.querySelectorAll<HTMLImageElement>(".vp-doc img[data-diagram]")
  for (const img of images) {
    if (img.closest("a,button")) continue
    const button = document.createElement("button")
    button.className = "diagram"
    button.type = "button"
    button.title = zh.value ? "放大查看" : "Enlarge diagram"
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
      <button @click="zoom = !zoom">{{ zoom ? (zh ? "适应窗口" : "Fit") : (zh ? "放大" : "Zoom in") }}</button>
      <button autofocus @click="dialog?.close()">{{ zh ? "关闭" : "Close" }} ×</button>
    </div>
    <div class="viewport">
      <img v-if="image.src" :class="{ zoom }" :src="image.src" :alt="image.alt">
    </div>
    <p>{{ image.alt }}</p>
  </dialog>
</template>

<style scoped>
dialog { position: fixed; inset: 0; width: min(95vw, 1540px); max-height: 94dvh; border-radius: 22px; margin: auto; background: var(--vp-c-bg); color: var(--vp-c-text-1); padding: 16px; border: 1px solid var(--vp-c-divider); }
dialog::backdrop { background: #060918aa; backdrop-filter: blur(6px); }
.bar { display: flex; justify-content: flex-end; gap: 12px; }
button { font-size: 15px; padding: 7px 15px; border-radius: 24px; background: var(--vp-c-bg-soft); }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); }
.viewport { overflow: auto; max-height: 66dvh; margin: 16px 0; }
img { display: block; width: 100%; max-height: 65dvh; object-fit: contain; }
img.zoom { width: max(135%, 1050px); max-height: none; max-width: none; }
p { text-align: center; color: var(--vp-c-text-2); font-size: 14px; }
</style>
