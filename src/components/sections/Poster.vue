<script setup>
import { onBeforeUnmount, onMounted, ref } from 'vue'
import SectionHead from '../SectionHead.vue'

const poster = import.meta.env.BASE_URL + 'poster.webp'

const visible = ref(false)
const zoomed = ref(false)

const open = () => {
  visible.value = true
  zoomed.value = false
  document.body.style.overflow = 'hidden'
}

const close = () => {
  visible.value = false
  zoomed.value = false
  document.body.style.overflow = ''
}

const onKeydown = (event) => {
  if (event.key === 'Escape' && visible.value) close()
}

onMounted(() => window.addEventListener('keydown', onKeydown))
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeydown)
  document.body.style.overflow = ''
})
</script>

<template>
  <section id="poster" class="sec">
    <SectionHead
      index="01"
      kicker="Poster"
      title="The paper at a glance"
      lede="The full argument, method and results on a single sheet."
    />

    <figure class="fig poster">
      <button class="poster__open" type="button" aria-label="Open the poster fullscreen" @click="open">
        <img :src="poster" alt="DePT: Decoupled Prompt Tuning — CVPR 2024 poster" width="2000" height="1212" loading="lazy" decoding="async" />
        <span class="poster__hint">
          <svg viewBox="0 0 16 16" aria-hidden="true">
            <path d="M6 2H2v4M10 2h4v4M6 14H2v-4M10 14h4v-4" fill="none" stroke="currentColor"
              stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" />
          </svg>
          View fullscreen
        </span>
      </button>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 01</span>
        <span class="fig__text">Click to open the poster; click the image again to inspect it at full size.</span>
      </figcaption>
    </figure>

    <Teleport to="body">
      <Transition name="lightbox">
        <div v-if="visible" class="lightbox" @click.self="close">
          <button class="lightbox__close" type="button" aria-label="Close poster" @click="close">
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="M3 3l10 10M13 3 3 13" fill="none" stroke="currentColor" stroke-width="1.5"
                stroke-linecap="round" />
            </svg>
          </button>
          <div class="lightbox__body">
            <img
              :src="poster"
              alt="DePT: Decoupled Prompt Tuning — CVPR 2024 poster"
              :class="{ 'is-zoomed': zoomed }"
              @click="zoomed = !zoomed"
            />
          </div>
        </div>
      </Transition>
    </Teleport>
  </section>
</template>

<style scoped>
.poster {
  margin-top: 1.2rem;
}

.poster__open {
  position: relative;
  display: block;
  width: 100%;
  padding: 0;
  border: 0;
  border-radius: 0;
  background: var(--paper);
  overflow: hidden;
  cursor: zoom-in;
}

.poster__open img {
  width: 100%;
  display: block;
  transition: transform var(--dur-3) var(--ease);
}

.poster__open:hover img {
  transform: scale(1.008);
}

.poster__hint {
  position: absolute;
  right: 0.8rem;
  bottom: 0.8rem;
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.4rem 0.7rem;
  border: 1px solid var(--line);
  border-radius: var(--r-sm);
  background: rgba(255, 255, 255, 0.92);
  -webkit-backdrop-filter: blur(6px);
  backdrop-filter: blur(6px);
  color: var(--ink-soft);
  font-family: var(--ff-sans);
  font-size: 0.72rem;
  font-weight: 500;
  opacity: 0;
  transform: translateY(4px);
  transition: opacity var(--dur-2) var(--ease), transform var(--dur-2) var(--ease);
}

.poster__hint svg {
  width: 12px;
  height: 12px;
}

.poster__open:hover .poster__hint,
.poster__open:focus-visible .poster__hint {
  opacity: 1;
  transform: translateY(0);
}

/* Lightbox */
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 400;
  display: flex;
  background: rgba(10, 16, 24, 0.92);
  -webkit-backdrop-filter: blur(8px);
  backdrop-filter: blur(8px);
}

.lightbox__body {
  width: 100%;
  height: 100%;
  padding: 3.6rem 1.5rem 1.5rem;
  overflow: auto;
  display: flex;
}

.lightbox__body img {
  margin: auto;
  width: min(94vw, 1560px);
  border-radius: 0;
  box-shadow: 0 30px 90px rgba(0, 0, 0, 0.45);
  cursor: zoom-in;
}

.lightbox__body img.is-zoomed {
  width: 190vw;
  max-width: none;
  cursor: zoom-out;
}

.lightbox__close {
  position: fixed;
  top: 1rem;
  right: 1.2rem;
  z-index: 401;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border: 1px solid rgba(255, 255, 255, 0.24);
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.1);
  color: #fff;
  cursor: pointer;
  transition: background var(--dur-2) var(--ease), transform var(--dur-2) var(--ease);
}

.lightbox__close:hover {
  background: rgba(255, 255, 255, 0.22);
  transform: rotate(90deg);
}

.lightbox__close svg {
  width: 15px;
  height: 15px;
}

.lightbox-enter-active,
.lightbox-leave-active {
  transition: opacity var(--dur-3) var(--ease);
}

.lightbox-enter-from,
.lightbox-leave-to {
  opacity: 0;
}

@media (max-width: 640px) {
  .poster__hint {
    opacity: 1;
    transform: none;
  }

  .lightbox__body {
    padding: 3.2rem 0.6rem 1rem;
  }
}
</style>
