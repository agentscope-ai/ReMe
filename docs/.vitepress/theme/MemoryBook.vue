<template>
  <svg class="book" viewBox="-50 -40 860 680" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="book-cover" x2="1" y2=".6">
        <stop stop-color="#1ee7dd"/><stop offset=".32" stop-color="#008bda"/>
        <stop offset=".68" stop-color="#215bf0"/><stop offset="1" stop-color="#5c36ca"/>
      </linearGradient>
      <linearGradient id="book-paper" x2="1" y2=".5">
        <stop stop-color="#ebffff"/><stop offset=".23" stop-color="#9cfbfc"/>
        <stop offset=".6" stop-color="#56c6ff"/><stop offset=".9" stop-color="#4483f4"/>
        <stop offset="1" stop-color="#2253c8"/>
      </linearGradient>
      <linearGradient id="book-light" x2=".22" y2="1">
        <stop stop-color="#fff" stop-opacity=".95"/><stop offset=".46" stop-color="#fff" stop-opacity=".35"/>
        <stop offset="1" stop-color="#fff" stop-opacity="0"/>
      </linearGradient>
      <linearGradient id="book-ink" x2=".9" y2="1">
        <stop stop-color="#49fbe5"/><stop offset=".3" stop-color="#05bcce"/>
        <stop offset=".68" stop-color="#1375ef"/><stop offset="1" stop-color="#4d37d1"/>
      </linearGradient>
      <radialGradient id="book-beam">
        <stop stop-color="white"/><stop offset="1" stop-color="#7af5ff" stop-opacity="0"/>
      </radialGradient>
      <pattern id="book-dots" width="24" height="24" patternUnits="userSpaceOnUse">
        <circle cx="12" cy="12" r="1.1" fill="#419de9" opacity=".29"/>
      </pattern>
      <path id="book-page" d="M380 334C325 265 255 322 188 254Q182 249 179 258L141 355Q138 363 146 369C215 420 304 365 380 433Z"/>
      <path id="book-flare" d="M0-21C2-3 3-2 21 0 3 2 2 3 0 21-2 3-3 2-21 0-3-2-2-3 0-21" fill="white"/>
      <path id="book-r" d="M18 49V15h14.5C41 15 46 19.5 46 27s-5 12-13.5 12H27L46 49" stroke-width="5.6" stroke-linecap="round" stroke-linejoin="round"/>
    </defs>

    <ellipse cx="380" cy="290" rx="357" ry="271" fill="url(#book-dots)"/>
    <g stroke="#498cdb" stroke-opacity=".18">
      <ellipse cx="380" cy="308" rx="320" ry="181" transform="rotate(-12 380 308)"/>
      <ellipse cx="380" cy="308" rx="320" ry="181" transform="rotate(12 380 308)"/>
    </g>
    <g class="routes" v-for="side in [0, 1]" :key="side" :transform="side ? 'translate(760) scale(-1 1)' : undefined">
      <g v-for="(d, i) in routes" :key="i" :style="{ color: side ? '#7761ed' : '#039cce' }">
        <path :d="d" stroke="currentColor" stroke-opacity=".32" stroke-width="1.8"/>
        <path :d="d" pathLength="100" class="signal" :style="{ animationDelay: -(i * 1.4 + side) + 's' }"
              stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-dasharray="8 100"/>
      </g>
    </g>

    <path class="extensions" d="M160 -50V12Q160 42 190 42H270Q318 42 318 104V148M600 -50V12Q600 42 570 42H490Q442 42 442 104V148M160 650V560Q160 520 200 520H224Q270 520 270 450V387M600 650V560Q600 520 560 520H536Q490 520 490 450V387" stroke="#409bdf" stroke-opacity=".32" stroke-width="1.8"/>
    <ellipse cx="380" cy="424" rx="199" ry="24" fill="#2458e0" opacity=".28" class="shadow"/>
    <path d="M380 366 165 293 117 382Q109 395 128 404C204 443 310 400 367 458Q380 470 393 458C450 400 556 443 632 404Q651 395 643 382L595 293Z"
          fill="url(#book-cover)" stroke="#b6eaff" stroke-width="3"/>
    <g v-for="side in [0, 1]" :key="side" :transform="side ? 'translate(760) scale(-1 1)' : undefined">
      <g :class="{ violet: side }">
        <use href="#book-page" transform="translate(-17 17) scale(1.045 1)" fill="#1948bd" stroke="#8dfcff" stroke-width="3"/>
        <use v-for="n in [3, 2, 1]" :key="n" href="#book-page"
             :transform="`translate(380 ${n * 4.4}) scale(${1 + n * .01} 1) translate(-380 0)`"
             fill="url(#book-cover)" stroke="#9cefff" stroke-opacity=".84" stroke-width="1.8"/>
        <use href="#book-page" fill="url(#book-paper)" stroke="white" stroke-width="2"/>
        <use href="#book-page" fill="url(#book-light)"/>
        <path d="M380 331C333 270 278 301 221 255L171 351C242 403 320 348 380 433Z" fill="url(#book-light)" stroke="#fff" stroke-opacity=".8" stroke-width="1.5"/>
        <g stroke="white" stroke-linecap="round" opacity=".62">
          <path v-for="n in 5" :key="n" d="M226 300q27 15 65 16t55 13" :transform="`translate(${-5 * n} ${10 * n})`" stroke-width="2.2"/>
        </g>
      </g>
    </g>
    <path d="M380 346V433" stroke="#c8fcff" stroke-width="3"/>
    <ellipse cx="380" cy="319" rx="118" ry="69" fill="url(#book-beam)"/>
    <g class="mark">
      <g transform="rotate(-8 380 210)">
        <rect x="299" y="127" width="168" height="168" rx="46" fill="url(#book-cover)" stroke="#9feaff" stroke-width="2"/>
        <rect x="293" y="119" width="168" height="168" rx="46" fill="url(#book-ink)" stroke="#cbfbff" stroke-width="3"/>
        <rect x="299" y="125" width="156" height="156" rx="41" stroke="url(#book-light)" stroke-width="1.5"/>
        <path d="M295 226V165Q295 121 340 121H415Q450 121 458 157C433 186 362 168 295 226Z" fill="url(#book-light)" opacity=".23"/>
        <use href="#book-r" transform="translate(299 127) scale(2.5)" stroke="#0056b9" opacity=".48"/>
        <use href="#book-r" transform="translate(297 123) scale(2.5)" stroke="white"/>
      </g>
    </g>
    <use href="#book-flare" class="spark" transform="translate(292 172)"/>
    <use href="#book-flare" class="spark" transform="translate(566 355) scale(.8)" style="animation-delay:-2s"/>
    <use href="#book-flare" class="spark" transform="translate(212 396) scale(.55)" style="animation-delay:-1s"/>
  </svg>
</template>

<script setup lang="ts">
const routes = [
  "M254 21 H300 Q347 21 347 68 V168",
  "M194 137 H237 Q277 137 277 177 V312",
  "M190 252 H203 Q232 252 232 281 V320",
  "M252 545 H283 Q333 545 333 495 V403",
]
</script>

<style scoped>
.book { display: block; width: 100%; overflow: visible; }
.extensions { display: none; }
@media (max-width: 520px) {
  .extensions { display: block; }
  .routes { display: none; }
}
.violet { filter: hue-rotate(30deg); }
.shadow { filter: blur(22px); }
.signal { animation: sweep 5s linear infinite; }
.mark { filter: drop-shadow(0 16px 14px #064bcc4d); animation: float 6s ease-in-out infinite; }
.spark { animation: shine 3.5s ease-in-out infinite; }
.paused .book * { animation-play-state: paused; }
@keyframes sweep { to { stroke-dashoffset: -108; } }
@keyframes float { 50% { transform: translateY(-9px); } }
@keyframes shine { 0%,100% { opacity: .1; } 50% { opacity: 1; } }
@media (prefers-reduced-motion: reduce) {
  .book * { animation: none; }
}
</style>
